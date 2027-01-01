import { createIntro } from "./flight-intro.js";
import {
  type Champion,
  certify,
  loadChampion,
  saveChampion,
  soloFlight,
  STANDARD,
} from "../src/flight/champion.js";
import { initWebGPU } from "../src/runtime/device.js";
import { createTrainer } from "../src/flight/model.js";
import {
  advance,
  replayGroup,
  course,
  evaluate,
  difficulty,
  HORIZON,
  SPACING,
  raceGap,
  type Method,
  type Run,
  GROUP_SIZE,
  start,
  stateId,
} from "../src/flight/game.js";
import { WALL_GROUPS as GROUPS } from "../src/flight/parallel.js";
import { createSampler } from "./flight-sampler.js";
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
type Snapshot = { batch: Update["batch"]; update: number; policy: Float32Array };
function trajectories(snapshot: Snapshot, index: number) {
  const { groups, gap, ticks } = snapshot.batch;
  return replayGroup(groups[index]!, snapshot.policy, gap, ticks);
}
function leader(runs: Run[]) {
  return runs.reduce(
    (best, r, i) => (r.frames.at(-1)!.hitAt > runs[best]!.frames.at(-1)!.hitAt ? i : best),
    0,
  );
}
const { draw, mini, wall } = createScene(el("game") as HTMLCanvasElement);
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
  let best = loadChampion(),
    solved = false;
  let contender: Champion | undefined,
    bestMean = -1;
  let watching: Champion | undefined;
  let solo: ReturnType<typeof soloFlight> | undefined;
  let lastSolo = 0,
    soloSpeed = 2,
    soloPaused = false;
  const tiles: CanvasRenderingContext2D[] = [],
    views: CanvasRenderingContext2D[] = [];
  const sampler = createSampler();
  const make = () => createTrainer(ctx, small ? 64 : 512, small ? 128 : 5120, 42, method, sampler.sample);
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
  setBootProgress(75, "SAMPLING UNTRAINED GROUPS");
  let latest: Snapshot, shown: Snapshot;
  let shownRuns: Run[] = [];
  const lanes: { snapshot: Snapshot; runs: Run[]; lead: number; start: number; duration: number }[] = [];
  let totalFlights = 0,
    measuredAt = 0,
    flights = 0,
    batches = 0,
    lastHead = 0;
  const resetRate = () => {
    flights = batches = measuredAt = 0;
    text("rate", "");
  };
  let iteration = 0,
    tokens = 0,
    times: number[] | undefined;
  let running = true,
    busy = false,
    racing = false,
    ghosts = true,
    nextUpdate = 0;
  const rewards: number[] = [];
  // Keep seeds and frozen policies, never the full history of animation frames.
  const history = new Map<number, Snapshot>();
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
    document.body.classList.toggle("watching", !!solo);
    if (solo) {
      el("stage").hidden = false;
      el("fleet").hidden = true;
      el("layout").classList.remove("wall");
      el("layout").classList.add("solo");
      for (const id of ["ghosts", "replay", "rate", "single"]) el(id).hidden = true;
      el("speed").hidden = false;
      button("all").setAttribute("aria-pressed", "false");
      text("watch", "EXIT SOLO");
      text("status", (running ? "TRAINING" : "PAUSED") + " · BATCH " + iteration);
      text("pause", soloPaused ? "▶ PLAY FLIGHT" : "Ⅱ PAUSE FLIGHT");
      button("step").disabled = button("reset").disabled = button("play").disabled = true;
      select("method").disabled =
        select("course").disabled =
        select("model").disabled =
        select("pace").disabled =
          true;
      return;
    }
    el("layout").classList.remove("solo");
    text("watch", "WATCH BEST");
    button("watch").disabled = !(best || contender) || racing;
    button("watch").title = best
      ? "Watch verified batch " + best.batch + " at " + best.gap + " px"
      : "Watch the strongest policy so far on Standard";
    el("single").hidden = false;
    select("pace").disabled = button("play").disabled = false;
    button("pause").disabled = racing;
    button("step").disabled = racing || busy;
    button("reset").disabled = racing;
    select("method").disabled = select("course").disabled = select("model").disabled = racing;
    for (const id of ["ghosts", "replay", "group", "pin", "speed", "all", "single", "grid", "list"])
      (el(id) as HTMLButtonElement).disabled = racing;
    text("pause", running ? "Ⅱ PAUSE" : "▶ TRAIN");
    text("status", racing ? "RACING" : running ? "TRAINING" : "PAUSED");
    text("play", racing ? "EXIT RACE" : "PLAY VS AI");
    el("layout").classList.toggle("wall", all && !racing);
    el("stage").hidden = all && !racing;
    el("rate").hidden = racing || !all;
    if (!running && !racing && all)
      text("rate", totalFlights.toLocaleString("en-US") + " FLIGHTS · BATCH " + iteration);
    el("speed").hidden = all || racing;
    el("replay").hidden = all || racing;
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
    if (all) {
      lanes.length = 0;
      text("round", "64 GROUPS × 16 PUPS");
      text("caption", "PTS = GATES CLEARED · R = MEAN REWARD");
      return;
    }
    group = Math.min(index, groups.length - 1);
    select("group").replaceChildren(
      ...groups.map((g, i) => new Option("GROUP " + num(i + 1) + (g.useful ? "" : " · TIE"), String(i))),
    );
    for (const t of tiles) t.canvas.classList.remove("out");
    el("finish").hidden = true;
    select("group").selectedIndex = group;
    const g = shown.batch.groups[group]!;
    shownRuns = trajectories(shown, group);
    focus = chosen ?? leader(shownRuns);
    rows(shownRuns, focus);
    text("hint", !g.useful ? "ALL TIED · NO GRADIENT" : "SELECT A PUP TO FOLLOW");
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
    canvas.width = id === "tiles" ? 128 : 240;
    canvas.height = 128;
    const ctx = canvas.getContext("2d")!;
    if (id === "tiles") ctx.scale(canvas.width / 320, canvas.height / 320);
    ctx.imageSmoothingEnabled = false;
    const label = document.createElement("small");
    label.textContent = num(index + 1);
    const points = document.createElement("b");
    points.className = "points";
    points.textContent = "0 PTS";
    b.append(canvas, label, points, document.createElement("span"));
    b.onclick = action;
    el(id).appendChild(b);
    return ctx;
  }
  for (let i = 0; i < GROUPS; i++) {
    views.push(
      thumbnail("fleet", i, () => {
        pin(true);
        all = false;
        controls();
        replay(lanes[i]?.snapshot ?? latest, i);
      }),
    );
  }
  const intro = createIntro(el("fleet"), views);
  function showPoints(ctx: CanvasRenderingContext2D, score: number) {
    const node = ctx.canvas.parentElement!.querySelector(".points")!;
    const value = score + " PTS";
    if (node.textContent !== value) node.textContent = value;
  }
  function startSolo() {
    watching = (best ?? contender)!;
    solo = soloFlight(watching, Math.floor(Math.random() * 2 ** 32));
    lastSolo = 0;
    text("round", watching.model + " · BATCH " + watching.batch + " · " + watching.gap + " PX");
    text(
      "caption",
      watching.transitions
        ? "VERIFIED · " + watching.transitions.toLocaleString("en-US") + " TRANSITIONS"
        : "BEST SO FAR · STANDARD",
    );
  }
  function leaveSolo() {
    solo = undefined;
    watching = undefined;
    select("speed").value = String(replaySpeed);
    controls();
    if (all) replay(latest);
    else replay(shown, group, focus);
  }
  button("watch").onclick = () => {
    if (solo) {
      leaveSolo();
      return;
    }
    if (!(best || contender) || racing) return;
    startSolo();
    soloPaused = false;
    el("finish").hidden = true;
    select("speed").value = String(soloSpeed);

    controls();
  };
  function watch(now: number) {
    const delta =
      lastSolo && !soloPaused ? (Math.min(100, Math.max(0, now - lastSolo)) * soloSpeed) / 100 : 0;
    lastSolo = now;
    const frame = solo!(delta);
    if (frame.crashed) {
      startSolo();
      return;
    }
    draw(frame.gates, watching!.gap, frame.clock, [frame.pup], 0, frame.score, now * 0.019, boxes, false);
    text(
      "alive",
      frame.score +
        (frame.score === 1 ? " GATE · " : " GATES · ") +
        (watching!.policy[frame.id]! > 0.5 ? "FLAP" : "GLIDE"),
    );
  }
  button("all").onclick = () => {
    if (solo) leaveSolo();
    all = true;
    pin(false);
    controls();
    replay(latest);
  };
  button("single").onclick = () => {
    if (!all) return;
    all = false;
    controls();
    replay(lanes[0]?.snapshot ?? latest, 0);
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
    if (solo) {
      soloSpeed = Number(select("speed").value);
      return;
    }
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
    if (solo || racing || !history.size) return;
    const box = el("chart").getBoundingClientRect();
    const x = ((event.clientX - box.left - 12) / (box.width - 24)) * 720;
    const batch =
      Math.max(
        1,
        Math.min(rewards.length, 1 + Math.round(((x - 50) / 655) * Math.max(19, rewards.length - 1))),
      ) +
      iteration -
      rewards.length;
    const snapshot = history.get(batch);
    if (!snapshot) return;
    pin(true);
    all = false;
    controls();
    replay(snapshot, group);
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
        solved = false;
        contender = undefined;
        bestMean = -1;
        pin(false);
        lanes.length = 0;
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
        tokens = totalFlights = 0;
        resetRate();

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
      latest = { batch: r.batch, update: index, policy: current };
      history.set(index, latest);
      history.delete(index - 100);
      if (closed) return;
      current = r.next;
      const score = evaluate(current, gap);
      if (!measuredAt) measuredAt = startTime;
      batches++;
      flights += r.batch.groups.length * GROUP_SIZE;
      totalFlights += r.batch.groups.length * GROUP_SIZE;
      const seconds = (performance.now() - measuredAt) / 1000;
      if (seconds >= 0.5) {
        text(
          "rate",
          Math.round(flights / seconds).toLocaleString("en-US") +
            " FLIGHTS/S · " +
            (batches / seconds).toFixed(1) +
            " BATCHES/S",
        );
        measuredAt = performance.now();
        batches = flights = 0;
      }
      tokens += r.batch.tokens;
      iteration = index;
      rewards.push(r.batch.mean);
      if (rewards.length > 100) rewards.shift();
      // Rank early candidates on fixed placement courses. Once a verified
      // checkpoint exists, keep it independently of the current training gap.
      if (!best) {
        const mean = evaluate(current, STANDARD, 3400187).mean;
        if (mean >= bestMean) {
          bestMean = mean;
          contender = {
            policy: current,
            batch: index,
            gap: STANDARD,
            model: small ? "19.7K" : "5.27M",
            transitions: 0,
          };
        }
      }
      if (r.used && (!solved || index % 20 === 0)) {
        const target = solved ? best!.gap - 2 : STANDARD;
        if (target >= 48) {
          let candidate = certify(current, index, small ? "19.7K" : "5.27M", target);
          if (candidate) {
            while (candidate.gap > 48) {
              const stronger = certify(current, index, candidate.model, candidate.gap - 2);
              if (!stronger) break;
              candidate = stronger;
            }
            if (!best || candidate.gap <= best.gap) {
              best = candidate;
              saveChampion(best);
            }
            solved = true;
          }
        }
      }
      if (!solo && !pinned && ((index === 1 && (!all || shown.update > 0)) || !running))
        replay(latest, index === 1 ? 0 : group);
      if (progressive && level < 9 && (solved || level < 2)) {
        // Separate placement courses keep the displayed evaluation held out.
        streak = evaluate(current, gap, 3400187).mean >= Math.max(10, 30 - level * 8) ? streak + 1 : 0;
        if (streak >= 3) {
          level++;
          streak = 0;
        }
      }
      chart(rewards);
      if (index === 1 || !running || performance.now() - lastHead >= 100) {
        weights(await trainer.readHead(), firstHead);
        lastHead = performance.now();
      }
      text("iteration", "BATCH " + num(index));
      text("entropy", r.batch.entropy.toFixed(2) + " BITS / ACTION");
      text("eval", score.mean.toFixed(1) + " / 100 GATES");
      lastId = -1;
      const peak = ctx.bufferPool.getStats().peakActiveBytes / 2 ** 20;
      el("perf").innerHTML =
        `<span>GAP <b>${gap} PX</b></span><span>USEFUL <b>${r.batch.useful} / ${GROUPS}</b></span><span>TIED <b>${r.batch.groups.length - r.batch.useful}</b></span><span>REFILLED <b>${r.batch.replaced}</b></span><span>ACTIONS <b>${tokens.toLocaleString("en-US")}</b></span><span>GRADIENT STATES <b>${r.used} / 1,512</b></span><span>UPDATE <b>${r.used ? ms.toFixed(1) + " MS" : "ALL TIED"}</b></span><span>PEAK BUFFERS <b>${peak.toFixed(1)} MiB</b></span>`;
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
          groups: GROUPS,
          flights: totalFlights,
          solved,
          verifiedGap: best?.gap,
          transitions: best?.transitions,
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
    if (solo) {
      soloPaused = !soloPaused;
      controls();
      return;
    }
    running = !running;
    resetRate();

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
    resetRate();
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
    resetRate();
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
    if (solo) {
      button("pause").click();
      return;
    }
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
    if (event.code === "Escape" && solo) {
      leaveSolo();
      return;
    }
    if (event.code === "Escape" && racing) toggleRace();
    if (event.code !== "Space" && !(event.code === "Enter" && event.target === el("stage"))) return;
    if (!racing && (event.target as HTMLElement).closest("button,select,summary")) return;
    event.preventDefault();
    if (!event.repeat) flap();
  });

  // Each tile follows a sampled course to its end, then jumps directly to
  // the newest batch. After the opening, playback never blocks training.
  function newLane(snapshot: Snapshot, i: number, start: number) {
    const g = snapshot.batch.groups[i]!;
    const runs = trajectories(snapshot, i),
      lead = leader(runs);
    const last = runs[lead]!.frames.at(-1)!;
    const duration = Math.min(1150, Math.max(350, Math.min(last.hitAt, last.tick) * 9));
    const tile = views[i]!.canvas.parentElement!;
    tile.lastElementChild!.textContent = "R " + (g.reward > 0 ? "+" : "") + g.reward.toFixed(2);
    tile.classList.toggle("out", g.reward < 0);
    tile.classList.toggle("done", g.reward > 0);
    tile.title = "Batch " + snapshot.update + " · Group " + (i + 1) + " · Mean reward " + g.reward.toFixed(2);
    return { snapshot, runs, lead, start, duration };
  }
  let waitingForIntro = false;
  function fleet(now: number) {
    let active = 0;
    const opening = intro.frame(now);
    waitingForIntro = !!opening?.beforeTraining;
    const time = intro.time(now);
    if (!waitingForIntro && iteration === 0 && running) {
      text("round", "64 GROUPS × 16 PUPS");
      text("rate", "");
      text("caption", "PTS = GATES CLEARED · R = MEAN REWARD");
    }
    for (let i = 0; i < GROUPS; i++) {
      const ctx = views[i]!;
      let lane = lanes[i];
      const featured = opening?.index === i;
      const hold = featured && opening.hold;
      if (!lane || (!hold && time - lane.start >= lane.duration)) {
        lane = lanes[i] = newLane(running ? latest : shown, i, time);
      }
      const { snapshot, runs, lead } = lane;
      const last = runs[lead]!.frames.at(-1)!;
      const t =
        hold && opening.failed
          ? last.hitAt
          : Math.min(last.hitAt, last.tick) * Math.max(0, (time - lane.start) / lane.duration);
      const run = runs[lead]!,
        at = Math.floor(t),
        a = run.frames[at]!;
      showPoints(ctx, a.score);
      if (featured) {
        const flyers = interpolateGroup(runs, lead, t, false);
        draw(
          snapshot.batch.groups[i]!.gates,
          snapshot.batch.gap,
          t,
          flyers,
          lead,
          a.score,
          now * 0.019,
          boxes,
          true,
        );
        ctx.drawImage(el("game") as HTMLCanvasElement, 0, 0, ctx.canvas.width, ctx.canvas.height);
        const alive = flyers.filter((f) => f.live).length;
        active += alive;
        if (opening.beforeTraining) {
          text("status", "UNTRAINED");
          text("round", "GROUP " + num(i + 1) + " · BATCH 00");
          text("rate", a.score + " PTS · R " + snapshot.batch.groups[i]!.reward.toFixed(2));
          text("caption", opening.failed ? "BEFORE TRAINING · GROUP OUT" : "BEFORE TRAINING");
          text("alive", alive + " / 16 FLYING");
        }
        probe(run.ids[Math.min(at, run.ids.length - 1)]!);
        continue;
      }
      active += wall(
        ctx,
        snapshot.batch.groups[i]!.gates,
        snapshot.batch.gap,
        t,
        runs,
        lead,
        now * 0.019,
        boxes,
      );
      if (i === 0) probe(runs[lead]!.ids[Math.floor(t)]!);
    }
    if (!waitingForIntro) text("alive", active.toLocaleString("en-US") + " / 1,024 FLYING");
  }
  function interpolateGroup(runs: Run[], lead: number, tick: number, updatePoints: boolean) {
    return runs.map((r, i) => {
      const stop = r.frames.at(-1)!.hitAt;
      const t = Math.min(tick, stop),
        k = Math.floor(t);
      const a = r.frames[k]!,
        b = r.frames[k + 1] ?? a;
      if (updatePoints) showPoints(tiles[i]!, a.score);
      return {
        y: a.y + (b.y - a.y) * (t - k),
        v: b.v,
        live: tick < stop,
        trail: r.frames.slice(Math.max(0, k - 8), k + 1),
        color: i === lead ? "#ffe465" : "#fff",
      };
    });
  }
  function preview(now: number) {
    const batch = shown.batch;
    const { gates } = batch.groups[group]!;
    const selected = shownRuns[focus]!;
    const last = selected.frames.at(-1)!;
    const duration = Math.min(last.hitAt, last.tick);
    const elapsed = ((now - replayAt) * replaySpeed) / 100;
    const tick = Math.min(duration, Math.max(0, elapsed)),
      at = Math.floor(tick);
    const flyers = interpolateGroup(shownRuns, focus, tick, grid);
    const alive = flyers.filter((f) => f.live).length;
    const done = tick >= duration;
    if (grid) mini(gates, batch.gap, tick, flyers, now * 0.019, boxes, tiles);
    probe(selected.ids[Math.min(at, selected.moves.length - 1)]!);
    draw(gates, batch.gap, tick, flyers, focus, selected.frames[at]!.score, now * 0.019, boxes, ghosts);
    el("finish").hidden = !done;
    if (done) text("finish", last.dead ? "COLLISION" : "FINISH · " + last.score + " GATES CLEARED");
    text("alive", done && !last.dead ? alive + " FINISHED" : alive + " / " + GROUP_SIZE + " FLYING");
    if (elapsed >= duration + Math.max(2 * replaySpeed, Math.min(9, 5 * replaySpeed))) {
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
      if (solo) watch(now);
      else if (racing) race(now);
      else if (all) fleet(now);
      else preview(now);
      if (running && !busy && (!all || solo || !waitingForIntro) && now >= nextUpdate)
        void update().catch(fatal);
      requestAnimationFrame(loop);
    } catch (e) {
      fatal(e);
    }
  }
  window.addEventListener("pagehide", (e) => {
    if (e.persisted) return;
    closed = true;
    if (!busy) trainer.dispose();
    sampler.dispose();
    ctx.destroy();
  });
  // Batch zero is an evaluation of the untouched initial policy. None of
  // these samples enter Adam. The first optimizer step starts on zoom-out.
  const baseline = await sampler.sample(initial, seedFor(0), gap, method, ticks);
  if (closed) return;
  latest = shown = { batch: baseline, update: 0, policy: initial };
  contender = { policy: initial, batch: 0, gap: STANDARD, model: "5.27M", transitions: 0 };
  controls();
  replay(latest);
  weights(firstHead, firstHead);
  text("iteration", "BATCH 00");
  text("mean", baseline.mean.toFixed(2));
  text("entropy", baseline.entropy.toFixed(2) + " BITS / ACTION");
  text("eval", evaluate(initial, gap).mean.toFixed(1) + " / 100 GATES");
  text(
    "metrics",
    JSON.stringify({ iteration: 0, groups: GROUPS, parameters: trainer.parameters, solved: false }),
  );
  setBootStep(3, "done", "READY");
  setBootProgress(100, "FLIGHT READY");
  document.querySelector("main")!.inert = false;
  views.forEach((_, i) => lanes.push(newLane(latest, i, performance.now())));
  intro.begin(lanes);
  document.body.dataset.ready = "true";
  dismissBootScreen();
  requestAnimationFrame(loop);
}
void boot().catch(fatal);
