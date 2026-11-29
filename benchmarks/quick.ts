import { jit, Tensor } from "../src/index.js";
import type { BenchCase } from "./runner.js";

export const quickBenchmarks: BenchCase[] = [
  // Q1a vs Q1b: Dispatch overhead (50 sequential realized ops vs 1 fused kernel)
  {
    id: "Q1-unfused",
    name: "50x add [1024] (unfused/.contiguous)",
    tier: "quick",
    category: "overhead",
    async setup(ctx) {
      const a = Tensor.rand([1024], 1, ctx);
      const b = Tensor.rand([1024], 2, ctx);
      return {
        async run(profileGpu) {
          let cur = a;
          for (let i = 0; i < 50; i++) cur = cur.add(b).contiguous();
          const info = await cur.realize(profileGpu);
          cur.dispose();
          return info.batch;
        },
        teardown() {
          a.dispose();
          b.dispose();
        },
      };
    },
  },
  {
    id: "Q1-fused",
    name: "50x add [1024] (fused)",
    tier: "quick",
    category: "overhead",
    async setup(ctx) {
      const a = Tensor.rand([1024], 1, ctx);
      const b = Tensor.rand([1024], 2, ctx);
      return {
        async run(profileGpu) {
          let cur = a;
          for (let i = 0; i < 50; i++) cur = cur.add(b);
          const info = await cur.realize(profileGpu);
          cur.dispose();
          return info.batch;
        },
        teardown() {
          a.dispose();
          b.dispose();
        },
      };
    },
  },

  // Q2a vs Q2b: Elementwise fusion chain (4 MB per tensor)
  {
    id: "Q2-unfused",
    name: "relu(exp(a*b+c)-d) [1M] unfused",
    tier: "quick",
    category: "fusion",
    bytes: 5 * 1_048_576 * 4,
    async setup(ctx) {
      const N = 1_048_576;
      const a = Tensor.rand([N], 1, ctx);
      const b = Tensor.rand([N], 2, ctx);
      const c = Tensor.rand([N], 3, ctx);
      const d = Tensor.rand([N], 4, ctx);
      return {
        async run(profileGpu) {
          const out = a
            .mul(b)
            .contiguous()
            .add(c)
            .contiguous()
            .exp()
            .contiguous()
            .sub(d)
            .contiguous()
            .relu();
          const info = await out.realize(profileGpu);
          out.dispose();
          return info.batch;
        },
        teardown() {
          a.dispose();
          b.dispose();
          c.dispose();
          d.dispose();
        },
      };
    },
  },
  {
    id: "Q2-fused",
    name: "relu(exp(a*b+c)-d) [1M] fused",
    tier: "quick",
    category: "fusion",
    bytes: 5 * 1_048_576 * 4,
    async setup(ctx) {
      const N = 1_048_576;
      const a = Tensor.rand([N], 1, ctx);
      const b = Tensor.rand([N], 2, ctx);
      const c = Tensor.rand([N], 3, ctx);
      const d = Tensor.rand([N], 4, ctx);
      return {
        async run(profileGpu) {
          const out = a.mul(b).add(c).exp().sub(d).relu();
          const info = await out.realize(profileGpu);
          out.dispose();
          return info.batch;
        },
        teardown() {
          a.dispose();
          b.dispose();
          c.dispose();
          d.dispose();
        },
      };
    },
  },
  {
    id: "Q2-jit",
    name: "relu(exp(a*b+c)-d) [1M] jit+fused",
    tier: "quick",
    category: "fusion",
    bytes: 5 * 1_048_576 * 4,
    async setup(ctx) {
      const N = 1_048_576;
      const fn = jit(
        (a: Tensor, b: Tensor, c: Tensor, d: Tensor) =>
          a.mul(b).add(c).exp().sub(d).relu(),
        ctx,
      );
      const a = Tensor.rand([N], 1, ctx);
      const b = Tensor.rand([N], 2, ctx);
      const c = Tensor.rand([N], 3, ctx);
      const d = Tensor.rand([N], 4, ctx);
      return {
        async run(profileGpu) {
          const res = await fn.runWithInfo([a, b, c, d], profileGpu);
          res.value.dispose();
          return res.batch;
        },
        teardown() {
          a.dispose();
          b.dispose();
          c.dispose();
          d.dispose();
        },
      };
    },
  },

  // Q3: Zero-copy view chain (reshape + permute + expand + add)
  {
    id: "Q3-views",
    name: "Zero-copy reshape+T+expand+add 512²",
    tier: "quick",
    category: "fusion",
    bytes: (512 * 512 * 2 + 512) * 4,
    async setup(ctx) {
      const x = Tensor.rand([512, 512], 10, ctx);
      const bias = Tensor.rand([1, 512], 11, ctx);
      return {
        async run(profileGpu) {
          const out = x.reshape([16, 32, 512]).permute([2, 0, 1]).reshape([512, 512]).add(bias);
          const info = await out.realize(profileGpu);
          out.dispose();
          return info.batch;
        },
        teardown() {
          x.dispose();
          bias.dispose();
        },
      };
    },
  },

  // Q4: Diamond DAG & CSE
  {
    id: "Q4-diamond",
    name: "Diamond sin(t)+cos(t)*t [512K]",
    tier: "quick",
    category: "fusion",
    bytes: 4 * 524_288 * 4,
    async setup(ctx) {
      const N = 524_288;
      const a = Tensor.rand([N], 20, ctx);
      const b = Tensor.rand([N], 21, ctx);
      const c = Tensor.rand([N], 22, ctx);
      return {
        async run(profileGpu) {
          const t = a.mul(b).add(c);
          const out = t.sin().add(t.cos().mul(t));
          const info = await out.realize(profileGpu);
          out.dispose();
          return info.batch;
        },
        teardown() {
          a.dispose();
          b.dispose();
          c.dispose();
        },
      };
    },
  },

  // Q5: 2-stage shared-memory reduction [1024, 1024] -> [1024]
  {
    id: "Q5-reduce",
    name: "sum(axis=-1) [1024, 1024] (2-stage)",
    tier: "quick",
    category: "reduce",
    bytes: (1024 * 1024 + 1024) * 4,
    async setup(ctx) {
      const x = Tensor.rand([1024, 1024], 30, ctx);
      return {
        async run(profileGpu) {
          const out = x.sum(-1);
          const info = await out.realize(profileGpu);
          out.dispose();
          return info.batch;
        },
        teardown() {
          x.dispose();
        },
      };
    },
  },

  // Q6: WebGPU 8-storage-buffer automatic kernel split (12 inputs)
  {
    id: "Q6-8bufs",
    name: "Sum of 12 tensors [256K] (auto-split)",
    tier: "quick",
    category: "fusion",
    bytes: 13 * 262_144 * 4,
    async setup(ctx) {
      const inputs = Array.from({ length: 12 }, (_, i) =>
        Tensor.rand([262_144], 100 + i, ctx),
      );
      return {
        async run(profileGpu) {
          let acc = inputs[0]!;
          for (let i = 1; i < inputs.length; i++) acc = acc.add(inputs[i]!);
          const info = await acc.realize(profileGpu);
          acc.dispose();
          return info.batch;
        },
        teardown() {
          for (const t of inputs) t.dispose();
        },
      };
    },
  },
];
