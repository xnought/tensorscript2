import { Tensor } from "../tensor.js";
import { jit } from "../jit.js";
import { grad } from "../autograd.js";
import type { RuntimeContext } from "../runtime/device.js";
import { random, STATES, collect, type Method } from "./game.js";

const VOCAB = 48,
  HEADS = 4;

// The four-token prompt is [offset, velocity, distance, ACT]. One-hot
// tokens share an ordinal feature per field to generalize to nearby bins.
function prompts() {
  const x = new Float32Array(STATES * 4 * VOCAB);
  for (let i = 0; i < STATES; i++) {
    const offset = Math.floor(i / 72),
      speed = Math.floor(i / 8) % 9,
      time = i % 8;
    const base = i * 4 * VOCAB;
    x[base + offset] = 1;
    x[base + VOCAB + 21 + speed] = 1;
    x[base + 2 * VOCAB + 30 + time] = 1;
    x[base + 3 * VOCAB + 38] = 1;
    x[base + 39] = (offset - 10) * 0.45;
    x[base + VOCAB + 40] = (speed - 4) * 0.8;
    x[base + 2 * VOCAB + 41] = (time - 3.5) * 0.5;
  }
  return x;
}

// A single decoder block evaluated at ACT only. Its query is constant, so
// fold Q*K into a learned score per token per head, and embed values directly.
export function policy(x: Tensor, weights: Tensor[]) {
  const [keys, values, expand, project, head] = weights as [Tensor, Tensor, Tensor, Tensor, Tensor];
  const width = values.shape[1]!,
    count = x.shape[0]! / 4;
  const scores = x.matmul(keys).reshape([count, 4, HEADS, 1]).softmax(1);
  const v = x.matmul(values).reshape([count, 4, HEADS, width / HEADS]);
  const h = v.mul(scores).sum(1).reshape([count, width]);
  // The two actions need only one logit. Project the head once instead of
  // projecting every hidden row back to model width before the same dot product.
  const logits = h.matmul(expand).relu().matmul(project.matmul(head)).add(h.matmul(head));
  return logits.sub(1.2).clamp(-9, 9).sigmoid();
}

export function surrogate(p: Tensor, old: Tensor, bins: Tensor[], method: Method) {
  const clipped = (ratio: Tensor, i: number) =>
    ratio
      .minimum(method === "dapo" ? 1.28 : 1.2)
      .mul(bins[i]!)
      .add(ratio.maximum(0.8).mul(bins[i + 1]!));
  const flap = clipped(p.div(old), 0);
  const glide = clipped(p.sub(1).div(old.sub(1)), 2);
  return flap.add(glide).sum().neg();
}

export function createTrainer(
  ctx: RuntimeContext,
  width = 64,
  hidden = 128,
  seed = 42,
  method: Method = "dapo",
  sampler?: (
    policy: Float32Array,
    seed: number,
    gap: number,
    method: Method,
    ticks?: number,
  ) => Promise<ReturnType<typeof collect>>,
) {
  const shapes = [
    [VOCAB, HEADS],
    [VOCAB, width],
    [width, hidden],
    [hidden, width],
    [width, 1],
  ];
  const parameters = shapes.reduce((s, [m, n]) => s + m! * n!, 0);
  const rng = random(seed);
  const tensor = (a: Float32Array, shape: number[]) => Tensor.fromArray(a, shape, ctx);
  const features = prompts();
  const x = tensor(features, [STATES * 4, VOCAB]);
  let state = shapes.map((shape, i) => {
    const n = shape[0]! * shape[1]!;
    const scale = i === 0 ? 0.05 : i === 1 ? 0.4 : Math.sqrt(3 / shape[0]!) * (i === 4 ? 0.25 : 1);
    const values = new Float32Array(n);
    for (let j = 0; j < n; j++) values[j] = (2 * rng() - 1) * scale;
    return [tensor(values, shape), tensor(new Float32Array(n), shape), tensor(new Float32Array(n), shape)];
  });
  const forward = jit((inputs: Tensor, ...w: Tensor[]) => policy(inputs, w), ctx);
  const compileBackward = () =>
    jit((inputs: Tensor, old: Tensor, ...args: Tensor[]) => {
      const w = args.slice(4);
      const loss = surrogate(policy(inputs, w), old, args.slice(0, 4), method);
      return grad(loss, w);
    }, ctx);
  // Keep one trace per row count so the inspector reports the measured shader.
  const buckets = [768, 1024, STATES].map((rows) => ({ rows, program: compileBackward() }));
  let backward = buckets[0]!.program;
  const adam = jit((weight: Tensor, m: Tensor, v: Tensor, g: Tensor, rate: Tensor) => {
    const first = m.mul(0.9).add(g.mul(0.1));
    const second = v.mul(0.999).add(g.square().mul(0.001));
    return [weight.sub(first.mul(rate).div(second.sqrt().add(1e-8))), first, second];
  }, ctx);
  let step = 0;
  const weights = () => state.map((s) => s[0]!);
  async function predict() {
    const p = await forward(x, ...weights());
    try {
      const data = await p.data();
      if (!data.every((v) => v > 0 && v < 1)) throw Error("Invalid action probabilities");
      return data;
    } finally {
      p.dispose();
    }
  }
  async function train(
    old: Float32Array,
    seed: number,
    gap: number,
    lr = 0.006,
    profile = false,
    ticks?: number,
  ) {
    const batch = sampler
      ? await sampler(old, seed, gap, method, ticks)
      : collect(old, seed, gap, method, ticks);
    // Only visited states with nonzero advantage can contribute gradients.
    // Bound the number of compiled shapes without dropping any states.
    const ids: number[] = [];
    for (let i = 0; i < STATES; i++) if (batch.mass.some((a) => a[i] !== 0)) ids.push(i);
    if (!ids.length) return { batch, next: old, times: undefined, used: 0 };
    const { rows, program } = buckets.find((b) => ids.length <= b.rows)!;
    backward = program;
    const stride = 4 * VOCAB;
    let inputs = x;
    if (rows !== STATES) {
      const data = new Float32Array(rows * stride);
      ids.forEach((id, j) => data.set(features.subarray(id * stride, (id + 1) * stride), j * stride));
      inputs = tensor(data, [rows * 4, VOCAB]);
    }
    const args = [old, ...batch.mass].map((a, i) => {
      if (rows === STATES) return tensor(a, [rows, 1]);
      // Padding has zero mass and a finite importance ratio for both tokens.
      const padded = new Float32Array(rows);
      if (!i) padded.fill(0.5);
      ids.forEach((id, j) => {
        padded[j] = a[id]!;
      });
      return tensor(padded, [rows, 1]);
    });
    let times: number[] | undefined;
    try {
      for (let epoch = 0; epoch < 2; epoch++) {
        const { value: grads, batch: info } = await backward.runWithInfo(
          [inputs, args[0]!, ...args.slice(1), ...weights()],
          profile && !epoch,
        );
        if (!epoch) times = info.perKernelGpuMs;
        step++;
        const rate = tensor(new Float32Array([(lr * Math.sqrt(1 - 0.999 ** step)) / (1 - 0.9 ** step)]), [1]);
        try {
          for (let i = 0; i < state.length; i++) {
            const w = state[i]!;
            state[i] = await adam(w[0]!, w[1]!, w[2]!, grads[i]!, rate);
            w.forEach((t) => t.dispose());
          }
        } finally {
          grads.forEach((t) => t.dispose());
          rate.dispose();
        }
      }
      return { batch, next: await predict(), times, used: ids.length };
    } finally {
      if (inputs !== x) inputs.dispose();
      args.forEach((t) => t.dispose());
    }
  }
  return {
    parameters,
    predict,
    train,
    kernels: () => backward.getCompiledKernels(),
    async readHead() {
      return state[4]![0]!.data();
    },
    dispose() {
      x.dispose();
      state.flat().forEach((t) => t.dispose());
      for (const fn of [forward, adam, ...buckets.map((b) => b.program)]) fn.clearCache();
    },
  };
}
