/**
 * SimpleFold flow-matching sampler (linear path, x0 = noise at t = 0, x1 = structure at t = 1).
 *
 * `emStep` is the reference Euler-Maruyama update from apple/ml-simplefold:
 *   score = (t * v - y) / (1 - t)
 *   w(t)  = (1 - t) / (t + 0.01), 0 once t >= 0.99
 *   y'    = y + (v + w * score) * dt + sqrt(2 * dt * w * tau) * eps
 */

/** Log-spaced timesteps in `[tStart, 1]` (`EMSampler(log_timesteps=True)`), length `numSteps + 1`. */
export function logTimesteps(numSteps: number, tStart = 1e-4): Float32Array {
  const n = numSteps + 1;
  const raw = new Float32Array(n);
  // 1 - logspace(-2, 0, n).flip(0)
  for (let i = 0; i < n; i++) {
    const e = Math.fround(-2 + (2 * (n - 1 - i)) / (n - 1));
    raw[i] = 1 - Math.fround(Math.pow(10, e));
  }
  const lo = raw[0]!;
  const out = new Float32Array(n);
  let hi = 0;
  for (let i = 0; i < n; i++) {
    out[i] = raw[i]! - lo;
    hi = Math.max(hi, out[i]!);
  }
  for (let i = 0; i < n; i++) out[i] = Math.min(1, Math.max(tStart, out[i]! / hi));
  return out;
}

export function diffusionCoefficient(t: number, wCutoff = 0.99): number {
  return t >= wCutoff ? 0 : (1 - t) / (t + 0.01);
}

/** Subtract the centroid of the real (mask = 1) atoms from every atom, in place. */
export function centerCoords(y: Float32Array, mask: Float32Array): void {
  let cx = 0;
  let cy = 0;
  let cz = 0;
  let cnt = 0;
  const n = mask.length;
  for (let i = 0; i < n; i++) {
    const m = mask[i]!;
    cx += y[i * 3]! * m;
    cy += y[i * 3 + 1]! * m;
    cz += y[i * 3 + 2]! * m;
    cnt += m;
  }
  cx /= cnt;
  cy /= cnt;
  cz /= cnt;
  for (let i = 0; i < n; i++) {
    y[i * 3] = y[i * 3]! - cx;
    y[i * 3 + 1] = y[i * 3 + 1]! - cy;
    y[i * 3 + 2] = y[i * 3 + 2]! - cz;
  }
}

/**
 * One Euler-Maruyama update of (already centered) `y` given the model velocity `v`; returns a new array.
 *
 * `maxGain` caps `w * dt`. Near t = 0 the score term is `-w * y`, so a step with `w * dt > 2`
 * flips and amplifies the sample instead of contracting it; that is what breaks the reference
 * sampler below ~100 log-spaced steps. `maxGain = 1` keeps every step contractive;
 * `Infinity` reproduces the reference update exactly.
 */
export function emStep(
  y: Float32Array,
  v: Float32Array,
  eps: Float32Array | null,
  t: number,
  tNext: number,
  tau: number,
  maxGain = Number.POSITIVE_INFINITY,
): Float32Array {
  const dt = tNext - t;
  const w = Math.min(diffusionCoefficient(t), maxGain / dt);
  const noiseScale = eps ? Math.sqrt(2 * dt * w * tau) : 0;
  const invVar = 1 / (1 - t);
  const out = new Float32Array(y.length);
  for (let i = 0; i < y.length; i++) {
    const score = (t * v[i]! - y[i]!) * invVar;
    out[i] = y[i]! + (v[i]! + w * score) * dt + (eps ? noiseScale * eps[i]! : 0);
  }
  return out;
}

/** Clean-structure estimate implied by the current velocity: x1 = y + (1 - t) * v. */
export function predictX1(y: Float32Array, v: Float32Array, t: number): Float32Array {
  const out = new Float32Array(y.length);
  for (let i = 0; i < y.length; i++) out[i] = y[i]! + (1 - t) * v[i]!;
  return out;
}

/** Deterministic standard-normal generator (Mulberry32 + Box-Muller). */
export function gaussianSource(seed: number): (length: number) => Float32Array {
  let state = seed >>> 0;
  const rand = (): number => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return (length: number): Float32Array => {
    const out = new Float32Array(length);
    for (let i = 0; i < length; i += 2) {
      const u1 = Math.max(rand(), 1e-12);
      const u2 = rand();
      const r = Math.sqrt(-2 * Math.log(u1));
      out[i] = r * Math.cos(2 * Math.PI * u2);
      if (i + 1 < length) out[i + 1] = r * Math.sin(2 * Math.PI * u2);
    }
    return out;
  };
}

/** Sinusoidal timestep embedding `[cos | sin]` (`TimestepEmbedder.timestep_embedding`, `t` in [0, 1]). */
export function timestepEmbedding(t: number, dim = 256, maxPeriod = 10000): Float32Array {
  const half = dim / 2;
  const out = new Float32Array(dim);
  const tf = Math.fround(t);
  for (let i = 0; i < half; i++) {
    const freq = Math.fround(Math.exp(Math.fround((-Math.log(maxPeriod) * i) / half)));
    const arg = Math.fround(tf * freq);
    out[i] = Math.cos(arg);
    out[half + i] = Math.sin(arg);
  }
  return out;
}
