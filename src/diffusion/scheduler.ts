/**
 * Exact `EulerDiscreteScheduler` matching `stabilityai/sd-turbo/scheduler/scheduler_config.json`:
 * - beta_start = 0.00085, beta_end = 0.012, beta_schedule = "scaled_linear"
 * - num_train_timesteps = 1000, timestep_spacing = "trailing", steps_offset = 1
 * - prediction_type = "epsilon"
 */

export interface EulerSchedule {
  readonly timesteps: readonly number[];
  readonly sigmas: readonly number[]; // length = timesteps.length + 1 (last is 0.0)
  readonly initNoiseSigma: number;
}

const NUM_TRAIN_TIMESTEPS = 1000;
const BETA_START = 0.00085;
const BETA_END = 0.012;

// Precompute alphas_cumprod and sigmas for all 1000 discrete training timesteps
const SIGMAS_ALL = new Float64Array(NUM_TRAIN_TIMESTEPS);
{
  const s0 = Math.sqrt(BETA_START);
  const s1 = Math.sqrt(BETA_END);
  let alphaProd = 1.0;
  for (let t = 0; t < NUM_TRAIN_TIMESTEPS; t++) {
    const b = s0 + (t / (NUM_TRAIN_TIMESTEPS - 1)) * (s1 - s0);
    const beta = b * b;
    alphaProd *= 1.0 - beta;
    SIGMAS_ALL[t] = Math.sqrt((1.0 - alphaProd) / alphaProd);
  }
}

export function buildEulerTrailingSchedule(numSteps: number): EulerSchedule {
  const steps = Math.max(1, Math.min(20, Math.round(numSteps)));
  const stepRatio = NUM_TRAIN_TIMESTEPS / steps;
  const timesteps: number[] = [];
  const sigmas: number[] = [];
  for (let i = 0; i < steps; i++) {
    const t = Math.max(0, Math.min(999, Math.round(NUM_TRAIN_TIMESTEPS - i * stepRatio) - 1));
    timesteps.push(t);
    sigmas.push(SIGMAS_ALL[t]!);
  }
  sigmas.push(0.0);
  return {
    timesteps,
    sigmas,
    initNoiseSigma: sigmas[0]!,
  };
}

/** Deterministic Box-Muller Gaussian PRNG (Mulberry32) for reproducible seeds! */
export function seededGaussianLatent(seed: number, length: number, sigma: number): Float32Array {
  let state = seed >>> 0;
  const rand = (): number => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const out = new Float32Array(length);
  for (let i = 0; i < length; i += 2) {
    const u1 = Math.max(1e-7, rand());
    const u2 = rand();
    const mag = Math.sqrt(-2.0 * Math.log(u1)) * sigma;
    const angle = 2.0 * Math.PI * u2;
    out[i] = mag * Math.cos(angle);
    if (i + 1 < length) out[i + 1] = mag * Math.sin(angle);
  }
  return out;
}

/** Sinusoidal timestep embedding matching diffusers `Timesteps(320, flip_sin_to_cos=True, downscale_freq_shift=0)`. */
export function sinusoidalTimestepEmbedding(t: number, dim = 320): Float32Array {
  const half = dim / 2;
  const out = new Float32Array(dim);
  const logMax = Math.log(10000);
  for (let i = 0; i < half; i++) {
    const freq = Math.exp((-logMax * i) / half);
    const angle = t * freq;
    out[i] = Math.cos(angle); // flip_sin_to_cos = true
    out[i + half] = Math.sin(angle);
  }
  return out;
}
