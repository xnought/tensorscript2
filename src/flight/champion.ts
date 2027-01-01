import { advance, start, stateId, SPACING, MIN_CENTER, MAX_CENTER, course, STATES } from "./game.js";

// At a gate boundary the action depends only on (y, v) and the next gate.
// Explore every legal next center from every reachable boundary state. If
// this set closes without a crash, the greedy policy can fly indefinitely
// under these exact physics at this gap (and at any wider gap).
export function verifyCourse(policy: Float32Array, gap: number) {
  const queue = [start()];
  // Position is integral, and velocity ranges from −15 to 33.
  const keyOf = (s: ReturnType<typeof start>) => s.y * 64 + s.v;
  const seen = new Set<number>([keyOf(queue[0]!)]);
  const gate = [0];
  let transitions = 0;
  for (const origin of queue) {
    for (let y = MIN_CENTER; y <= MAX_CENTER; y++) {
      gate[0] = y;
      const s = { ...origin };
      for (let i = 0; i < SPACING; i++) {
        advance(s, gate, policy[stateId(s, gate)]! > 0.5, gap);
        if (s.dead) return { safe: false, transitions };
      }
      transitions++;
      const key = keyOf(s);
      if (!seen.has(key)) {
        seen.add(key);
        s.tick = s.score = 0;
        queue.push(s);
      }
    }
  }
  return { safe: true, transitions };
}

export const STANDARD = 84;
export interface Champion {
  policy: Float32Array;
  batch: number;
  gap: number;
  transitions: number;
  model: string;
}

// A deterministic policy uses only 1,512 prompt probabilities. The frozen
// table is sufficient to run the exact trained agent independently of Adam.
export function certify(
  policy: Float32Array,
  batch: number,
  model: string,
  gap = STANDARD,
): Champion | undefined {
  if (policy.length !== STATES || !policy.every((p) => p >= 0 && p <= 1)) return;
  const proof = verifyCourse(policy, gap);
  if (!proof.safe) return;
  return { policy, batch, model, gap, transitions: proof.transitions };
}

export function soloFlight(best: Champion, seed: number) {
  let gates = course(seed, 260);
  const trail = [start()];
  let crashed = false;
  let clock = 0,
    offset = 0;
  return (delta: number) => {
    clock += delta;
    // Keep just a short trail and a rolling course window, even at 32x.
    if (clock >= 257 * SPACING) {
      clock -= 256 * SPACING;
      offset += 256;
      gates = gates.slice(256).concat(course(++seed, 256));
      for (const f of trail) {
        f.tick -= 256 * SPACING;
        f.score -= 256;
      }
    }
    let s = trail.at(-1)!;
    while (s.tick <= Math.floor(clock)) {
      const next = { ...s };
      advance(next, gates, best.policy[stateId(s, gates)]! > 0.5, best.gap);
      if (next.dead) {
        if (best.transitions) throw Error("Verified flight left the reachable states");
        crashed = true;
      }
      trail.push(next);
      if (trail.length > 10) trail.shift();
      s = next;
    }
    const a = trail.at(-2)!;
    return {
      crashed,
      gates,
      clock,
      score: offset + a.score,
      id: stateId(a, gates),
      pup: {
        y: a.y + (s.y - a.y) * (clock - a.tick),
        v: s.v,
        live: true,
        color: "#ffe465",
        trail: trail.slice(0, -1),
      },
    };
  };
}
const key = "sky-pup:best:v1";
export function loadChampion() {
  try {
    const data = JSON.parse(localStorage.getItem(key) ?? "null");
    if (!data || !Number.isInteger(data.gap) || data.gap > STANDARD || data.gap < 48) return;
    return certify(Float32Array.from(data.policy), data.batch, data.model, data.gap);
  } catch {
    return;
  }
}
export function saveChampion(best: Champion) {
  try {
    localStorage.setItem(key, JSON.stringify({ ...best, policy: Array.from(best.policy) }));
  } catch {
    /* Private browsing may only allow a session checkpoint. */
  }
}
