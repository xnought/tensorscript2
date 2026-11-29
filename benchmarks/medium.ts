import {
  FastSplat3DTrainer,
  grad,
  jit,
  sgdStep,
  Splat3DTrainer,
  Tensor,
} from "../src/index.js";
import type { BenchCase } from "./runner.js";

export const mediumBenchmarks: BenchCase[] = [
  // M1: Fused Softmax [1024, 1024]
  {
    id: "M1-softmax",
    name: "softmax(axis=-1) [1024, 1024]",
    tier: "medium",
    category: "reduce",
    bytes: 2 * 1024 * 1024 * 4,
    async setup(ctx) {
      const fn = jit((x: Tensor) => x.softmax(-1), ctx);
      const x = Tensor.rand([1024, 1024], 40, ctx);
      return {
        async run(profileGpu) {
          const res = await fn.runWithInfo([x], profileGpu);
          res.value.dispose();
          return res.batch;
        },
        teardown() {
          x.dispose();
        },
      };
    },
  },

  // M3 Showdown: General compiler REDUCE matmul vs Dedicated tiled WGSL matmul
  {
    id: "M3-mm-gen",
    name: "Matmul GENERAL REDUCE [512, 512]",
    tier: "medium",
    category: "matmul",
    flops: 2 * 512 * 512 * 512,
    runs: 5,
    async setup(ctx) {
      const fn = jit((a: Tensor, b: Tensor) => a.matmulGeneral(b), ctx);
      const a = Tensor.rand([512, 512], 1, ctx);
      const b = Tensor.rand([512, 512], 2, ctx);
      return {
        async run(profileGpu) {
          const res = await fn.runWithInfo([a, b], profileGpu);
          res.value.dispose();
          return res.batch;
        },
        teardown() {
          a.dispose();
          b.dispose();
        },
      };
    },
  },
  {
    id: "M3-mm-512",
    name: "Matmul TILED 4x4 [512, 512]",
    tier: "medium",
    category: "matmul",
    flops: 2 * 512 * 512 * 512,
    async setup(ctx) {
      const fn = jit((a: Tensor, b: Tensor) => a.matmul(b), ctx);
      const a = Tensor.rand([512, 512], 1, ctx);
      const b = Tensor.rand([512, 512], 2, ctx);
      return {
        async run(profileGpu) {
          const res = await fn.runWithInfo([a, b], profileGpu);
          res.value.dispose();
          return res.batch;
        },
        teardown() {
          a.dispose();
          b.dispose();
        },
      };
    },
  },
  {
    id: "M3-mm-1024",
    name: "Matmul TILED 4x4 [1024, 1024]",
    tier: "medium",
    category: "matmul",
    flops: 2 * 1024 * 1024 * 1024,
    async setup(ctx) {
      const fn = jit((a: Tensor, b: Tensor) => a.matmul(b), ctx);
      const a = Tensor.rand([1024, 1024], 1, ctx);
      const b = Tensor.rand([1024, 1024], 2, ctx);
      return {
        async run(profileGpu) {
          const res = await fn.runWithInfo([a, b], profileGpu);
          res.value.dispose();
          return res.batch;
        },
        teardown() {
          a.dispose();
          b.dispose();
        },
      };
    },
  },

  // M4: Matmul + Bias + ReLU epilogue fusion (1 kernel vs 3 unfused)
  {
    id: "M4-mm-epi",
    name: "Fused relu(A@B + bias) [512, 512]",
    tier: "medium",
    category: "matmul",
    flops: 2 * 512 * 512 * 512,
    async setup(ctx) {
      const fn = jit((a: Tensor, b: Tensor, bias: Tensor) => a.matmul(b).add(bias).relu(), ctx);
      const a = Tensor.rand([512, 512], 1, ctx);
      const b = Tensor.rand([512, 512], 2, ctx);
      const bias = Tensor.rand([1, 512], 3, ctx);
      return {
        async run(profileGpu) {
          const res = await fn.runWithInfo([a, b, bias], profileGpu);
          res.value.dispose();
          return res.batch;
        },
        teardown() {
          a.dispose();
          b.dispose();
          bias.dispose();
        },
      };
    },
  },

  // M5: 4D Self-Attention (Q @ K^T / sqrt(d) -> softmax -> @ V)
  {
    id: "M5-attn",
    name: "Attention [4, 8, 128, 64] (jit)",
    tier: "medium",
    category: "matmul",
    flops: 4 * 8 * (2 * 128 * 128 * 64 * 2),
    async setup(ctx) {
      const scale = 1 / Math.sqrt(64);
      const fn = jit(
        (q: Tensor, k: Tensor, v: Tensor) =>
          q.matmul(k.T).mul(scale).softmax(-1).matmul(v),
        ctx,
      );
      const q = Tensor.rand([4, 8, 128, 64], 10, ctx);
      const k = Tensor.rand([4, 8, 128, 64], 11, ctx);
      const v = Tensor.rand([4, 8, 128, 64], 12, ctx);
      return {
        async run(profileGpu) {
          const res = await fn.runWithInfo([q, k, v], profileGpu);
          res.value.dispose();
          return res.batch;
        },
        teardown() {
          q.dispose();
          k.dispose();
          v.dispose();
        },
      };
    },
  },

  // M7: Exact v1 MNIST MLP (784 -> 256 -> 128 -> 10, batch 64) Fwd + Bwd + SGD in jit()
  {
    id: "M7-mlp-step",
    name: "MNIST MLP 784->256->128->10 (jit)",
    tier: "medium",
    category: "autograd",
    async setup(ctx) {
      const x = Tensor.rand([64, 784], 1, ctx);
      const y = Tensor.rand([64, 10], 2, ctx);
      const w1 = Tensor.rand([784, 256], 3, ctx);
      const b1 = Tensor.rand([1, 256], 4, ctx);
      const w2 = Tensor.rand([256, 128], 5, ctx);
      const b2 = Tensor.rand([1, 128], 6, ctx);
      const w3 = Tensor.rand([128, 10], 7, ctx);
      const b3 = Tensor.rand([1, 10], 8, ctx);

      const step = jit(
        (
          inp: Tensor,
          tgt: Tensor,
          p0: Tensor,
          p1: Tensor,
          p2: Tensor,
          p3: Tensor,
          p4: Tensor,
          p5: Tensor,
        ) => {
          const params = [p0, p1, p2, p3, p4, p5];
          const h1 = inp.matmul(p0).add(p1).relu();
          const h2 = h1.matmul(p2).add(p3).relu();
          const logits = h2.matmul(p4).add(p5);
          const loss = logits.mseLoss(tgt);
          const grads = grad(loss, params);
          const updated = sgdStep(params, grads, 0.01);
          return [loss, ...updated];
        },
        ctx,
      );

      return {
        async run(profileGpu) {
          const res = await step.runWithInfo([x, y, w1, b1, w2, b2, w3, b3], profileGpu);
          for (const t of res.value) t.dispose();
          return res.batch;
        },
        teardown() {
          for (const t of [x, y, w1, b1, w2, b2, w3, b3]) t.dispose();
        },
      };
    },
  },

  // M9: Differentiable 3D Gaussian Splatting (64x64, G=128) full Fwd + Transmittance + Bwd + Adam
  {
    id: "M9-splat3d",
    name: "3D Gaussian Splat 64x64 G=128 (jit)",
    tier: "medium",
    category: "splatting",
    async setup(ctx) {
      const trainer = new Splat3DTrainer(
        { width: 64, height: 64, numGaussians: 128, lr: 0.03 },
        ctx,
        16,
      );
      return {
        async run(profileGpu) {
          const res = await trainer.trainStep({ profileGpu });
          return { dispatches: res.kernels, gpuTimeMs: res.gpuMs };
        },
        teardown() {
          trainer.dispose();
        },
      };
    },
  },

  // M10: Tiled 16x16 3DGS at 1080x1080 (G=512) — 1 full 1.16M-pixel training step!
  {
    id: "M10-1080p",
    name: "Tiled 3DGS 1080x1080 G=512 (1 step)",
    tier: "medium",
    category: "splatting",
    runs: 5,
    async setup(ctx) {
      const trainer = new FastSplat3DTrainer(
        { width: 1080, height: 1080, numGaussians: 512, lr: 0.035 },
        ctx,
      );
      return {
        async run(profileGpu) {
          const res = await trainer.trainStep({ computeLoss: false, profileGpu });
          return { dispatches: 1, gpuTimeMs: res.gpuMs };
        },
        teardown() {
          trainer.dispose();
        },
      };
    },
  },
];
