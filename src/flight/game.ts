// Physics is in logical pixels at ten policy decisions per second.
// The same integrator drives training, playback, evaluation and human play.
export const HEIGHT = 320,
  STEP = 14,
  SPACING = 16,
  GATE = 42,
  RADIUS = 10;
export const GROUP_SIZE = 16,
  GROUPS = 8,
  HORIZON = 80;
export type Method = "grpo" | "dapo";
export const MAX_GROUPS = GROUPS * 4;
export const STATES = 21 * 9 * 8;

export function random(seed: number) {
  let s = seed >>> 0;
  const next = () => {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    return s / 4294967296;
  };
  return Object.assign(next, { state: () => s });
}

export const MIN_CENTER = 90,
  MAX_CENTER = 230;
export function course(seed: number, count = 110) {
  const rand = random(seed);
  rand();
  return Array.from({ length: count }, () => MIN_CENTER + Math.floor(rand() * (MAX_CENTER - MIN_CENTER + 1)));
}

export const start = () => ({ y: HEIGHT / 2, v: 3, tick: 0, score: 0, dead: false, hitAt: Infinity });
export const raceGap = (gap: number, gate: number) => Math.max(48, gap - 4 * Math.floor(gate / 5));
export function difficulty(level: number) {
  return { gap: Math.max(48, 84 - 4 * level), ticks: SPACING * Math.min(20, 5 + level * 3) };
}
export type Flight = ReturnType<typeof start>;
export const remaining = (s: Flight) => (s.score + 1) * SPACING - s.tick;
// Horizontal distance from flyer center to the leading edge.
export const distance = (s: Flight) => remaining(s) * STEP - GATE - RADIUS;

export function stateId(s: Flight, gates: number[]) {
  const offset = Math.max(-10, Math.min(10, Math.round((s.y - gates[s.score]!) / 12)));
  const speed = (s.v + 15) / 6;
  return ((offset + 10) * 9 + speed) * 8 + Math.floor((remaining(s) - 1) / 2);
}

export function advance(s: Flight, gates: number[], flap: boolean, gap: number) {
  const velocity = flap ? -21 : s.v;
  const next = s.y + velocity + 3;
  const center = gates[s.score]!;
  const x = distance(s);
  const wall = gap / 2 - RADIUS;
  // Test the swept segment on entry as well as the endpoint.
  const enter = Math.max(0, (x - RADIUS) / STEP);
  const entry = s.y + (next - s.y) * enter;
  s.dead =
    next < RADIUS ||
    next > HEIGHT - RADIUS ||
    (x <= STEP + RADIUS && Math.max(Math.abs(entry - center), Math.abs(next - center)) > wall);
  if (s.dead) {
    // Stop the replay at first contact, even if the pup would have moved
    // back inside the gate by the end of this decision.
    const dy = next - s.y;
    let hit = next < RADIUS ? (RADIUS - s.y) / dy : next > HEIGHT - RADIUS ? (HEIGHT - RADIUS - s.y) / dy : 1;
    if (enter <= 1) {
      if (Math.abs(entry - center) > wall) hit = Math.min(hit, enter);
      else if (Math.abs(next - center) > wall)
        hit = Math.min(hit, (center + Math.sign(dy) * wall - s.y) / dy);
    }
    s.hitAt = s.tick + hit;
  }
  s.y = next;
  s.v = Math.min(33, velocity + 6);
  s.tick++;
  if (s.dead) return -1;
  const passed = remaining(s) === 0;
  if (passed) s.score++;
  return (passed ? 1 : 0) + 0.01;
}

export interface Run {
  ids: number[];
  moves: boolean[];
  frames: Flight[];
  reward: number;
  advantage: number;
}

export function rollout(
  policy: Float32Array,
  gates: number[],
  gap: number,
  sample?: () => number,
  ticks = HORIZON,
  record = true,
) {
  const s = start();
  const run: Run = { ids: [], moves: [], frames: record ? [{ ...s }] : [], reward: 0, advantage: 0 };
  while (!s.dead && s.tick < ticks) {
    const id = stateId(s, gates);
    const flap = policy[id]! > (sample ? sample() : 0.5);
    run.ids.push(id);
    run.moves.push(flap);
    run.reward += advance(s, gates, flap, gap);
    if (record) run.frames.push({ ...s });
  }
  return run;
}

export function normalizeGroup(runs: Run[]) {
  const mean = runs.reduce((a, r) => a + r.reward, 0) / runs.length;
  const sd = Math.sqrt(runs.reduce((a, r) => a + (r.reward - mean) ** 2, 0) / runs.length);
  for (const r of runs) r.advantage = sd < 1e-6 ? 0 : (r.reward - mean) / sd;
  return mean;
}

export interface Group {
  gates: number[];
  seed: number;
  runs: Run[];
  reward: number;
  useful: boolean;
}

// Workers return just the course and the exact RNG position before each
// group. Materialize the original trajectories only when displayed.
export function replayGroup(group: Group, policy: Float32Array, gap: number, ticks: number) {
  const rng = random(group.seed);
  const runs = Array.from({ length: GROUP_SIZE }, () => rollout(policy, group.gates, gap, rng, ticks));
  normalizeGroup(runs);
  return runs;
}

export function collect(
  policy: Float32Array,
  seed: number,
  gap: number,
  method: Method = "dapo",
  ticks = HORIZON,
  target = GROUPS,
  record = true,
) {
  const rng = random(seed);
  const maps = random(seed ^ 0x9e3779b9);
  const groups: Group[] = [];
  let replaced = 0,
    tokens = 0,
    trainingTokens = 0,
    mean = 0,
    entropy = 0,
    useful = 0;
  // Always measure the initial courses, before filtering. Use the same
  // frozen policy for replacements, bounded even when the policy is perfect.
  const limit = method === "dapo" ? 4 * target : target;
  while (useful < target && groups.length < limit) {
    const gates = course(Math.imul(maps() * 2 ** 32, 0x85ebca6b), ticks / SPACING);
    const position = rng.state();
    const runs = Array.from({ length: GROUP_SIZE }, () => rollout(policy, gates, gap, rng, ticks, record));
    const reward = normalizeGroup(runs);
    const varied = runs.some((r) => r.advantage !== 0);
    if (groups.length < target) mean += reward / target;
    groups.push({ gates, seed: position, runs, reward, useful: varied });
    if (varied) {
      useful++;
      if (groups.length > target) replaced++;
    }
    for (const r of runs) {
      if (varied) trainingTokens += r.ids.length;
      tokens += r.ids.length;
      for (const id of r.ids) {
        const p = policy[id]!;
        if (p > 0 && p < 1) entropy -= p * Math.log2(p) + (1 - p) * Math.log2(1 - p);
      }
    }
  }

  // Accumulate identical terms before training. Keep signs separate for the
  // two clipping branches. DAPO averages over actions, GRPO over flights.
  const mass = Array.from({ length: 4 }, () => new Float32Array(STATES));
  for (const g of groups) {
    if (!g.useful) continue;
    for (const r of g.runs) {
      const a = r.advantage / (method === "dapo" ? trainingTokens : target * GROUP_SIZE * r.ids.length);
      for (let t = 0; t < r.ids.length; t++) {
        const id = r.ids[t]!;
        const row = mass[(r.moves[t] ? 0 : 2) + (a < 0 ? 1 : 0)]!;
        row[id] = row[id]! + a;
      }
    }
  }
  if (!record) for (const g of groups) g.runs = [];
  // Training groups come first for simultaneous replays. Keep
  // the rejected courses accessible in the inspector, including all ties.
  if (method === "dapo") groups.sort((a, b) => Number(b.useful) - Number(a.useful));
  return {
    groups,
    gap,
    ticks,
    replaced,
    mass,
    tokens,
    useful,
    trainingTokens,
    mean,
    entropy: entropy / tokens,
  };
}

// Greedy, fixed hold-out courses. Neither rewards nor moves feed training.
export function evaluate(policy: Float32Array, gap: number, seed = 98031) {
  const scores = Array.from({ length: 16 }, (_, i) => {
    const gates = course(seed + i * 12487);
    const s = start();
    while (!s.dead && s.score < 100) advance(s, gates, policy[stateId(s, gates)]! > 0.5, gap);
    return s.score;
  });
  return { mean: scores.reduce((a, b) => a + b, 0) / scores.length, best: Math.max(...scores) };
}
