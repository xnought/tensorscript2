import { initWebGPU } from "../src/runtime/device.js";
import { createTrainer } from "../src/flight/model.js";
import {
  advance,
  collect,
  course,
  evaluate,
  difficulty,
  HORIZON,
  SPACING,
  raceGap,
  type Method,
  type Run,
  GROUP_SIZE,
  GROUPS,
  start,
  stateId,
} from "../src/flight/game.js";
import { createScene, type Flyer } from "./flight-art.js";
import { chart, mapCell, policyMap, rows, weights } from "./flight-plots.js";
import { highlightWGSL } from "./wgsl.js";
import { dismissBootScreen, setBootProgress, setBootStep, showBootScreen } from "./boot.js";

const el = (id: string) => document.getElementById(id)!;
const button = (id: string) => el(id) as HTMLButtonElement;
const select = (id: string) => el(id) as HTMLSelectElement;
const text = (id: string, value: string) => {
  if (el(id).textContent !== value) el(id).textContent = value;
};
const num = (n: number) => String(n).padStart(2, "0");
type Update = Awaited<ReturnType<ReturnType<typeof createTrainer>["train"]>>;
type Snapshot = { batch: Update["batch"]; update: number };
function leader(runs: Run[]) {
  return runs.reduce(
    (best, r, i) => (r.frames.at(-1)!.hitAt > runs[best]!.frames.at(-1)!.hitAt ? i : best),
    0,
  );
}
const { draw, mini } = createScene(el("game") as HTMLCanvasElement);
let closed = false;
function fatal(reason: unknown) {
  if (closed) return;
  closed = true;
  console.error(reason);
  document.body.dataset.error = "true";
  showBootScreen();
  const active = document.querySelector(".boot-step.active");
  setBootStep(active ? +active.id.slice(-1) : 3, "error", "FAIL");
  text("boot-msg", String(reason));
}

async function boot() {
  const ctx = await initWebGPU({ compactLargeBuffers: true });
  ctx.device.onuncapturederror = (e) => fatal(e.error.message);
  void ctx.device.lost.then((i) => {
    if (i.reason !== "destroyed") fatal(i.message);
  });
  setBootProgress(20, "INITIALIZING 5.27M PARAMETERS");
  setBootStep(0, "done", ctx.hasTimestampQuery ? "GPU + TS" : "GPU");
  setBootStep(1, "active", "INIT");
  let small = false,
    method: Method = "dapo",
    level = 0,
    streak = 0;
  let all = true,
    grid = true,
    boxes = false;
  let progressive = true;
  const tiles: CanvasRenderingContext2D[] = [],
    views: CanvasRenderingContext2D[] = [];
  const make = () => createTrainer(ctx, small ? 64 : 512, small ? 128 : 5120, 42, method);
  let trainer = make();
  let gap = 84,
    ticks = HORIZON;
  let firstHead = await trainer.readHead();
  setBootStep(1, "done", "READY");
  setBootStep(2, "active", "JIT");
  setBootProgress(45, "COMPILING ACTION POLICY");
  let initial = await trainer.predict(),
    current = initial;
  setBootStep(2, "done", "READY");
  setBootStep(3, "active", "RUN");
  setBootProgress(75, "COMPILING GRADIENTS AND ADAM");
  let latest: Snapshot, shown: Snapshot;
  let iteration = 0,
    tokens = 0,
    times: number[] | undefined;
  let running = true,
    busy = false,
    racing = false,
    ghosts = true,
    nextUpdate = 0;
  const rewards: number[] = [];
  // Store only policy probabilities, course settings and batch number. The seeded course
  // and every flight can be reconstructed without retaining old GPU weights.
  const history = new Map<number, { table: Float32Array; gap: number; ticks: number }>();
  let kernels: ReturnType<typeof trainer.kernels> = [];
  const seedFor = (batch: number) => batch * 3425621;
  let pinned = false,
    pendingRace = false,
    pendingFlap = false,
    probeTime = 3;
  let group = 0,
    focus = 0,
    replayAt = 0,
    hover: number | null = null,
    lastId = -1;
  const kernel = select("kernel");
  const inspect = () => {
    const i = kernel.selectedIndex;
    if (i < 0) return;
    const k = kernels[i]!;
    text(
      "kernel-info",
      `GRID ${k.workgroups.join(" × ")} · ${times ? (times[i]! * 1000).toFixed(1) + " µs" : "NO TIMESTAMPS"}`,
    );
    el("wgsl").innerHTML = highlightWGSL(k.wgsl);
  };
  kernel.onchange = inspect;
  function controls() {
    button("pause").disabled = racing;
    button("step").disabled = racing || busy;
    button("reset").disabled = racing;
    select("method").disabled = select("course").disabled = select("model").disabled = racing;
    for (const id of ["ghosts", "replay", "group", "pin", "speed", "all", "single", "grid", "list"])
      (el(id) as HTMLButtonElement).disabled = racing;
    text("pause", running ? "Ⅱ PAUSE" : "▶ TRAIN");
    text("status", racing ? "RACING" : running ? "TRAINING" : "PAUSED");
    text("play", racing ? "EXIT RACE" : "PLAY VS AI");
    el("stage").hidden = all && !racing;
    el("fleet").hidden = !all || racing;
    el("ghosts").hidden = all || racing;
    button("all").setAttribute("aria-pressed", String(all));
    button("single").setAttribute("aria-pressed", String(!all));
    el("cohort").classList.toggle("grid", grid && !racing);
    button("grid").setAttribute("aria-pressed", String(grid && !racing));
    button("list").setAttribute("aria-pressed", String(!grid || racing));
  }
  function replay(snapshot = shown, index = group, chosen?: number) {
    shown = snapshot;
    const groups = shown.batch.groups;
    group = Math.min(index, (all ? GROUPS : groups.length) - 1);
    select("group").replaceChildren(
      ...groups.map((g, i) => new Option("GROUP " + num(i + 1) + (g.useful ? "" : " · TIE"), String(i))),
    );
    views.forEach((v, i) => {
      const b = v.canvas.parentElement!;
      b.setAttribute("aria-pressed", String(i === group));
      b.querySelector("span")!.innerHTML =
        `<span>${groups[i]!.useful ? "AVG" : "TIED"}</span><span>${groups[i]!.reward.toFixed(2)}</span>`;
    });
    for (const t of tiles) t.canvas.classList.remove("out");
    el("finish").hidden = true;
    select("group").selectedIndex = group;
    const g = shown.batch.groups[group]!;
    focus = chosen ?? leader(g.runs);
    rows(g.runs, focus);
    text(
      "hint",
      g.runs.every((r) => r.advantage === 0) ? "ALL TIED · NO GRADIENT" : "SELECT A PUP TO FOLLOW",
    );
    text("gmean", "AVG " + g.reward.toFixed(2));
    text(
      "round",
      `BATCH ${num(shown.update)} · ${shown.batch.gap} PX · ${shown.batch.ticks / SPACING} GATES`,
    );
    text("caption", `PUP ${num(focus + 1)} · ${chosen === undefined ? "BEST IN GROUP" : "SELECTED"}`);
    replayAt = performance.now();
  }
  function thumbnail(id: string, index: number, action: () => void) {
    const b = document.createElement("button");
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = id === "tiles" ? 128 : 240;
    const ctx = canvas.getContext("2d")!;
    ctx.scale(canvas.width / 320, canvas.height / 320);
    ctx.imageSmoothingEnabled = false;
    const label = document.createElement("small");
    label.textContent = num(index + 1);
    b.append(canvas, label, document.createElement("span"));
    b.onclick = action;
    el(id).appendChild(b);
    return ctx;
  }
  for (let i = 0; i < GROUPS; i++) {
    views.push(
      thumbnail("fleet", i, () => {
        pin(true);
        replay(shown, i);
      }),
    );
  }
  button("all").onclick = () => {
    all = true;
    controls();
    replay(shown, group % GROUPS);
  };
  button("single").onclick = () => {
    all = false;
    controls();
    replay(shown, group, focus);
  };
  button("grid").onclick = () => {
    grid = true;
    controls();
    replay(shown, group, focus);
  };
  button("list").onclick = () => {
    grid = false;
    controls();
  };
  button("boxes").onclick = () => {
    boxes = !boxes;
    button("boxes").setAttribute("aria-pressed", String(boxes));
    for (const t of tiles) t.canvas.classList.remove("out");
  };
  let replaySpeed = Number(select("speed").value);
  select("speed").onchange = () => {
    const time = performance.now(),
      next = Number(select("speed").value);
    replayAt = time - ((time - replayAt) * replaySpeed) / next;
    replaySpeed = next;
  };
  function pin(value: boolean) {
    pinned = value;
    text("pin", pinned ? "UNPIN" : "PIN");
    button("pin").setAttribute("aria-pressed", String(pinned));
  }
  button("pin").onclick = () => {
    pin(!pinned);
    if (!pinned) replay(latest, group);
  };
  select("group").onchange = () => {
    pin(true);
    if (select("group").selectedIndex >= GROUPS) {
      all = false;
      controls();
    }
    replay(shown, select("group").selectedIndex);
  };
  for (let i = 0; i < GROUP_SIZE; i++) {
    const b = document.createElement("button");
    b.className = "line";
    b.onclick = () => {
      if (!racing) {
        pin(true);
        all = false;
        controls();
        replay(shown, group, i);
      }
    };
    tiles.push(thumbnail("tiles", i, () => b.click()));
    el("runs").appendChild(b);
  }
  button("replay").onclick = () => replay(shown, group, focus);
  button("ghosts").onclick = () => {
    ghosts = !ghosts;
    button("ghosts").setAttribute("aria-pressed", String(ghosts));
  };
  el("chart").onclick = (event) => {
    if (racing || !history.size) return;
    const box = el("chart").getBoundingClientRect();
    const x = ((event.clientX - box.left - 12) / (box.width - 24)) * 720;
    const batch =
      Math.max(
        1,
        Math.min(rewards.length, 1 + Math.round(((x - 50) / 655) * Math.max(19, rewards.length - 1))),
      ) +
      iteration -
      rewards.length;
    const table = history.get(batch);
    if (!table) return;
    pin(true);
    replay(
      { batch: collect(table.table, seedFor(batch), table.gap, method, table.ticks), update: batch },
      group,
    );
  };
  el("map").onpointerenter = () => {
    probeTime = lastId >= 0 ? lastId % 8 : 3;
  };
  el("map").onpointermove = (e) => {
    hover = mapCell(e);
  };
  el("map").onpointerleave = () => {
    hover = null;
  };
  function probe(id: number) {
    const key = hover === null ? id : hover * 8 + probeTime;
    if (key !== lastId) {
      policyMap(initial, current, key);
      lastId = key;
    }
  }

  let pendingReset = false;
  async function update() {
    if (closed || busy || racing) return;
    busy = true;
    controls();
    try {
      if (pendingReset) {
        pendingReset = false;
        pin(false);
        gap = +select("course").value;
        progressive = gap === 0;
        method = select("method").value as Method;
        text("algorithm", method.toUpperCase());
        level = streak = 0;
        ticks = HORIZON;
        trainer.dispose();
        small = select("model").value === "tiny";
        text("size", small ? "19.7K" : "5.27M");
        ctx.bufferPool.drainPool();
        ctx.bufferPool.resetCounters();
        trainer = make();
        firstHead = await trainer.readHead();
        initial = await trainer.predict();
        current = initial;
        iteration = 0;
        tokens = 0;

        rewards.length = 0;
        history.clear();
      }
      const index = iteration + 1;
      if (progressive) ({ gap, ticks } = difficulty(level));
      const startTime = performance.now();
      const r = await trainer.train(
        current,
        seedFor(index),
        gap,
        small ? 0.002 : 0.000045,
        index % 10 === 1,
        ticks,
      );
      const ms = performance.now() - startTime;
      history.set(index, { table: current, gap, ticks });
      history.delete(index - 100);
      if (closed) return;
      current = r.next;
      const score = evaluate(current, gap);
      latest = { batch: r.batch, update: index };
      tokens += r.batch.tokens;
      iteration = index;
      rewards.push(r.batch.mean);
      if (rewards.length > 100) rewards.shift();
      if (index === 1 || (!running && !pinned)) replay(latest, index === 1 ? 0 : group);
      if (progressive && level < 9) {
        // Separate placement courses keep the displayed evaluation held out.
        streak = evaluate(current, gap, 3400187).mean >= Math.max(10, 30 - level * 8) ? streak + 1 : 0;
        if (streak >= 3) {
          level++;
          streak = 0;
        }
      }
      chart(rewards);
      weights(await trainer.readHead(), firstHead);
      text("iteration", "BATCH " + num(index));
      text("entropy", r.batch.entropy.toFixed(2) + " BITS / ACTION");
      text("eval", score.mean.toFixed(1) + " / 100 GATES");
      lastId = -1;
      const peak = ctx.bufferPool.getStats().peakActiveBytes / 2 ** 20;
      el("perf").innerHTML =
        `<span>GAP <b>${gap} PX</b></span><span>USEFUL <b>${r.batch.useful} / 8</b></span><span>TIED <b>${r.batch.groups.length - r.batch.useful}</b></span><span>REFILLED <b>${r.batch.replaced}</b></span><span>ACTIONS <b>${tokens.toLocaleString("en-US")}</b></span><span>GRADIENT STATES <b>${r.used} / 1,512</b></span><span>UPDATE <b>${r.used ? ms.toFixed(1) + " MS" : "ALL TIED"}</b></span><span>PEAK BUFFERS <b>${peak.toFixed(1)} MiB</b></span>`;
      if (index % 10 === 1 && r.used) {
        const selected = kernel.selectedIndex;
        kernels = trainer.kernels();
        kernel.replaceChildren(...kernels.map((k, i) => new Option(num(i + 1) + "  " + k.label)));
        if (index !== 1 && selected >= 0 && selected < kernels.length) kernel.selectedIndex = selected;
        times = r.times;
        text(
          "timing",
          times
            ? `GRADIENT PASS · ${times.reduce((s, a) => s + a, 0).toFixed(2)} MS · UPDATE ${index}`
            : "GRADIENT PASS",
        );
        inspect();
      }
      text(
        "metrics",
        JSON.stringify({
          iteration,
          gap,
          ticks,
          method,
          useful: r.batch.useful,
          tried: r.batch.groups.length,
          tokens,
          ms,
          peak,
          used: r.used,
          mean: r.batch.mean,
          entropy: r.batch.entropy,
          eval: score.mean,
          best: score.best,
          buffers: ctx.bufferPool.getStats().activeBuffers,
          parameters: trainer.parameters,
        }),
      );
      nextUpdate = startTime + 500 / (+select("pace").value || Infinity);
    } catch (error) {
      running = false;
      throw error;
    } finally {
      busy = false;
      controls();
      if (closed) trainer.dispose();
      else if (pendingReset) void update().catch(fatal);
      else if (pendingRace && latest) {
        pendingRace = false;
        toggleRace();
        if (pendingFlap) flap();
        pendingFlap = false;
      } else if (running && select("pace").value === "0" && !document.hidden && document.body.dataset.ready) {
        // A WebGPU readback already yields to the browser. MAX training
        // does not have to wait for a display frame between updates.
        void update().catch(fatal);
      }
    }
  }
  button("pause").onclick = () => {
    running = !running;

    if (!running && !pinned) replay(latest, group);
    nextUpdate = 0;
    controls();
  };
  button("step").onclick = () => {
    running = false;

    void update().catch(fatal);
  };
  const reset = () => {
    pendingReset = true;
    running = true;
    void update().catch(fatal);
  };
  select("method").onchange =
    select("model").onchange =
    select("course").onchange =
    button("reset").onclick =
      reset;
  select("pace").onchange = () => {
    nextUpdate = 0;
  };
  let raceSeed = 6712,
    gates = course(raceSeed),
    players = [[start()], [start()]],
    racePolicy = current;
  let queued = false,
    started = 0,
    finished = 0,
    resume = false;
  const overlay = el("overlay");
  function prepare() {
    gates = course(++raceSeed);
    el("finish").hidden = true;
    players = [[start()], [start()]];
    queued = false;
    started = finished = 0;
    overlay.hidden = false;
    text("round", "VS BATCH " + iteration);
    text("message", "READY?");
    text("prompt", "SPACE OR TAP TO FLAP");
    text("caption", "YOU · GOLD TRAIL");
    text("alive", "AI · WHITE TRAIL");
  }
  function toggleRace() {
    if (busy) {
      pendingRace = true;
      return;
    }
    racing = !racing;
    if (racing) {
      resume = running;
      running = false;
      racePolicy = current;
      prepare();
      el("stage").hidden = false;
      el("stage").focus({ preventScroll: true });
    } else {
      running = resume;
      overlay.hidden = true;
      if (pinned) replay(shown, group, focus);
      else replay(latest, group);
    }
    for (const b of el("runs").querySelectorAll("button")) b.disabled = racing;
    controls();
  }
  function flap() {
    if (!latest) return;
    if (busy) {
      pendingRace = pendingFlap = true;
      return;
    }
    if (!racing) toggleRace();
    if (finished) {
      if (performance.now() - finished < 350) return;
      prepare();
    }
    if (!started) {
      started = performance.now();
      overlay.hidden = true;
    }
    queued = true;
  }
  button("play").onclick = toggleRace;
  el("stage").onpointerdown = (event) => {
    if (event.button !== 0) return;
    event.preventDefault();
    flap();
  };
  window.addEventListener("keydown", (event) => {
    if (event.code === "Escape" && racing) toggleRace();
    if (event.code !== "Space" && !(event.code === "Enter" && event.target === el("stage"))) return;
    if (!racing && (event.target as HTMLElement).closest("button,select,summary")) return;
    event.preventDefault();
    if (!event.repeat) flap();
  });

  function preview(now: number) {
    const batch = shown.batch;
    const elapsed = ((now - replayAt) * replaySpeed) / 100;
    let end = 0,
      active = 0,
      finishedCount = 0;
    for (let j = 0; j < (all ? GROUPS : 1); j++) {
      const index = all ? j : group;
      const { runs, gates } = batch.groups[index]!;
      const lead = all ? leader(runs) : focus;
      const selected = runs[lead]!;
      const last = selected.frames.at(-1)!;
      const duration = Math.min(last.hitAt, last.tick);
      end = Math.max(end, duration);
      const tick = Math.min(duration, Math.max(0, elapsed)),
        at = Math.floor(tick);
      const flyers = runs.map((r, i) => {
        const stop = r.frames.at(-1)!.hitAt;
        const t = Math.min(tick, stop),
          k = Math.floor(t);
        const a = r.frames[k]!;
        const b = r.frames[k + 1] ?? a;
        return {
          y: a.y + (b.y - a.y) * (t - k),
          v: b.v,
          live: tick < stop,
          trail: all ? [] : r.frames.slice(Math.max(0, at - 8), at + 1),
          color: i === lead ? "#ffe465" : "#fff",
        };
      });
      const alive = flyers.filter((f) => f.live).length;
      const done = tick >= duration;
      if (done && !last.dead) finishedCount += alive;
      if (!done || last.dead) active += alive;
      if (all) {
        const view = views[j]!,
          parent = view.canvas.parentElement!;
        const label = parent.querySelector("small")!;
        const value = num(j + 1) + " · " + (done ? (last.dead ? "OUT" : alive + " FINISHED") : alive + "/16");
        if (label.textContent !== value) label.textContent = value;
        parent.classList.toggle("done", done && !last.dead);
        parent.classList.toggle("out", done && last.dead);
      }
      if (all || (grid && index === group))
        mini(
          gates,
          batch.gap,
          tick,
          flyers,
          lead,
          now * 0.019,
          boxes,
          all ? views[j] : undefined,
          grid && index === group ? tiles : undefined,
        );
      if (index === group) {
        probe(selected.ids[Math.min(at, selected.moves.length - 1)]!);
        if (!all) {
          draw(gates, batch.gap, tick, flyers, lead, selected.frames[at]!.score, now * 0.019, boxes, ghosts);
          el("finish").hidden = !done;
          if (done) text("finish", last.dead ? "COLLISION" : "FINISH · " + last.score + " GATES CLEARED");
        }
      }
    }
    if (all)
      text(
        "caption",
        "GROUP " +
          num(group + 1) +
          " · " +
          batch.useful +
          " USEFUL · " +
          (batch.groups.length - batch.useful) +
          " TIED",
      );
    text(
      "alive",
      finishedCount
        ? finishedCount + " FINISHED"
        : active + " / " + (all ? GROUPS * GROUP_SIZE : GROUP_SIZE) + " FLYING",
    );
    if (elapsed >= end + Math.max(2 * replaySpeed, Math.min(9, 5 * replaySpeed))) {
      if (pinned || !running) replayAt = now;
      else replay(latest, group % GROUPS);
    }
  }
  function race(now: number) {
    const elapsed = started ? Math.max(0, (finished || now) - started) / 100 : 0;
    const at = Math.floor(elapsed);
    for (const [i, states] of players.entries()) {
      let s = states.at(-1)!;
      while (started && !s.dead && s.tick <= at) {
        if (s.score + 5 >= gates.length) gates.push(...course(++raceSeed));
        const use = i ? racePolicy[stateId(s, gates)]! > 0.5 : queued;
        if (!i) queued = false;
        s = { ...s };
        advance(s, gates, use, raceGap(gap, s.score));
        states.push(s);
      }
    }
    const hit = players[0]!.at(-1)!.hitAt;
    const aiHit = players[1]!.at(-1)!.hitAt;
    const time = Math.min(elapsed, hit);
    const frame = Math.floor(time);
    const flyers: Flyer[] = players.map((states, i) => {
      const a = states[Math.min(frame, states.length - 1)]!,
        b = states[frame + 1] ?? a;
      return {
        y: a.y + (b.y - a.y) * (time - frame),
        v: b.v,
        live: time < states.at(-1)!.hitAt,
        trail: states.slice(Math.max(0, frame - 8), frame + 1),
        color: i ? "#fff" : "#ffda55",
      };
    });
    const you = players[0]![frame]!;
    const ai = players[1]![Math.min(frame, players[1]!.length - 1)]!;
    draw(gates, gap, time, flyers, 0, you.score, now * 0.019, boxes, true, true);
    probe(stateId(ai.dead ? players[1]![ai.tick - 1]! : ai, gates));
    if (!finished && started) {
      text("caption", "YOU " + you.score + "  ·  SPACE / TAP");
      text("alive", "AI " + ai.score + (time >= aiHit ? " · OUT" : ""));
      if (time >= hit) {
        finished = now;
        overlay.hidden = false;
        text("message", hit === aiHit ? "DRAW" : aiHit < hit ? "YOU WIN" : "AI WINS");
        text("prompt", `YOU ${you.score} · AI ${ai.score} · TAP TO RETRY`);
      }
    }
  }
  function loop(now: number) {
    if (closed) return;
    try {
      if (racing) race(now);
      else preview(now);
      if (running && !busy && now >= nextUpdate) void update().catch(fatal);
      requestAnimationFrame(loop);
    } catch (e) {
      fatal(e);
    }
  }
  window.addEventListener("pagehide", (e) => {
    if (e.persisted) return;
    closed = true;
    if (!busy) trainer.dispose();
    ctx.destroy();
  });
  await update();
  setBootStep(3, "done", "READY");
  setBootProgress(100, "FLIGHT READY");
  document.querySelector("main")!.inert = false;
  document.body.dataset.ready = "true";
  dismissBootScreen();
  requestAnimationFrame(loop);
}
void boot().catch(fatal);
