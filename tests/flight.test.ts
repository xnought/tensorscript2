import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { grad, initWebGPU, jit, Tensor, type RuntimeContext } from "../src/index.js";
import {
  advance,
  collect,
  evaluate,
  GROUPS,
  GROUP_SIZE,
  HEIGHT,
  MAX_GROUPS,
  RADIUS,
  start,
  STATES,
  difficulty,
  raceGap,
  replayGroup,
} from "../src/flight/game.js";
import { certify, soloFlight } from "../src/flight/champion.js";
import { combine, sampleShard, WALL_GROUPS, WORKERS } from "../src/flight/parallel.js";
import { createTrainer, policy, surrogate } from "../src/flight/model.js";

describe("Sky Pup physics and sampling", () => {
  it("allows edge contact at the ceiling, floor and both edges of a gate", () => {
    for (const [y, flap, tick] of [
      [RADIUS + 18, true, 0],
      [HEIGHT - RADIUS - 6, false, 0],
      [146, true, 12],
      [186, false, 12],
    ] as const) {
      const s = { ...start(), y, tick };
      expect(advance(s, [160], flap, 84)).toBe(0.01);
      expect(s.dead).toBe(false);
      expect(advance(s, [160], flap, 84)).toBe(-1);
      expect(s.hitAt).toBe(tick + 1);
    }
  });
  it("tests the swept gate corner only once horizontal contact is possible", () => {
    const s = { ...start(), tick: 11, y: 204 };
    expect(advance(s, [160], true, 84)).toBe(-1);
    expect(s.hitAt).toBeCloseTo(11 + 8 / 14);
    const clear = { ...start(), tick: 11, y: 202 };
    expect(advance(clear, [160], true, 84)).toBe(0.01);
    const early = { ...start(), tick: 10, y: 210 };
    expect(advance(early, [160], true, 84)).toBe(0.01);
    const pass = { ...start(), tick: 15 };
    expect(advance(pass, [160], false, 84)).toBe(1.01);
    expect(pass.score).toBe(1);
    expect(pass.dead).toBe(false);
    expect(difficulty(5).ticks).toBeGreaterThan(difficulty(0).ticks);
    expect(raceGap(84, 5)).toBeLessThan(raceGap(84, 4));
    expect(raceGap(84, 999)).toBe(48);
  });
  it("replenishes tied groups without biasing the reward plot and stops on a deterministic policy", () => {
    const p = new Float32Array(STATES).fill(0.005);
    const b = collect(p, 0, 84);
    expect(b.mean).toBe(collect(p, 0, 84, "grpo").mean);
    expect(b.useful).toBe(GROUPS);
    expect(b.replaced).toBeGreaterThan(0);
    expect(b.groups.slice(0, GROUPS).every((g) => g.useful)).toBe(true);
    expect(b.groups.slice(GROUPS).every((g) => !g.useful)).toBe(true);
    expect(collect(p, 0, 84).mass).toEqual(b.mass);
    const tie = collect(p.fill(0), 123, 84);
    expect(tie.groups).toHaveLength(MAX_GROUPS);
    expect(tie.trainingTokens).toBe(0);
    expect(tie.entropy).toBe(0);
    expect(tie.mass.every((row) => row.every((x) => x === 0))).toBe(true);
  });
});

describe("Parallel course sampling", () => {
  for (const method of ["grpo", "dapo"] as const) {
    it(method + " replays the sampled flights and combines shards with global loss weights", () => {
      const p = new Float32Array(STATES).fill(0.003);
      const parts = Array.from({ length: WORKERS }, (_, seed) =>
        sampleShard({ seed, policy: p, gap: 84, method }),
      );
      const b = combine(parts, method);
      const ref = b.mass.map((row) => new Float64Array(row.length));
      let total = 0,
        training = 0;
      expect(b.groups.length).toBeGreaterThanOrEqual(WALL_GROUPS);
      for (const g of b.groups) {
        expect(g.runs).toHaveLength(0);
        const runs = replayGroup(g, p, b.gap, b.ticks);
        expect(runs.reduce((s, r) => s + r.reward, 0) / GROUP_SIZE).toBe(g.reward);
        for (const r of runs) {
          total += r.ids.length;
          if (!g.useful) continue;
          training += r.ids.length;
          const a =
            r.advantage / (method === "dapo" ? b.trainingTokens : WALL_GROUPS * GROUP_SIZE * r.ids.length);
          r.ids.forEach((id, i) => {
            const row = ref[(r.moves[i] ? 0 : 2) + (a < 0 ? 1 : 0)]!;
            row[id] = row[id]! + a;
          });
        }
      }
      expect(b.tokens).toBe(total);
      expect(b.trainingTokens).toBe(training);
      b.mass.forEach((row, i) => expect(row.every((v, j) => Math.abs(v - ref[i]![j]!) < 1e-6)).toBe(true));
    });
  }
});

describe("Sky Pup WebGPU", () => {
  let ctx: RuntimeContext;
  beforeAll(async () => {
    ctx = await initWebGPU({ compactLargeBuffers: true });
  });
  afterAll(() => ctx.destroy());
  it("matches the full residual projection and all five weight gradients", async () => {
    const inputs = [
      [32, 48],
      [48, 4],
      [48, 16],
      [16, 64],
      [64, 16],
      [16, 1],
    ].map(([m, n], i) =>
      Tensor.fromArray(
        Float32Array.from({ length: m! * n! }, (_, j) => Math.sin(j * 123 + i) * 0.2),
        [m!, n!],
        ctx,
      ),
    );
    const run = (fast: boolean) =>
      jit((x: Tensor, ...w: Tensor[]) => {
        const scores = x.matmul(w[0]!).reshape([8, 4, 4, 1]).softmax(1);
        const values = x.matmul(w[1]!).reshape([8, 4, 4, 4]);
        const h = values.mul(scores).sum(1).reshape([8, 16]);
        const full = h
          .matmul(w[2]!)
          .relu()
          .matmul(w[3]!)
          .add(h)
          .matmul(w[4]!)
          .sub(1.2)
          .clamp(-9, 9)
          .sigmoid();
        const out = fast ? policy(x, w) : full;
        return [out, ...grad(out.sum(), w)];
      }, ctx)(inputs[0]!, ...inputs.slice(1));
    const reference = await run(false),
      actual = await run(true);
    try {
      for (const [i, t] of reference.entries()) {
        const a = await t.data(),
          b = await actual[i]!.data();
        expect(a.every((v, j) => Math.abs(v - b[j]!) < 1e-4)).toBe(true);
      }
    } finally {
      [...inputs, ...reference, ...actual].forEach((t) => t.dispose());
    }
  });
  for (const method of ["dapo", "grpo"] as const) {
    it(method + " signed bins match the per-action clipped objective", async () => {
      const old = new Float32Array(STATES).fill(0.3);
      const p = old.map((_, i) => [0.09, 0.37, 0.5, 0.9][i % 4]!);
      const b = collect(old, 234, 84, method);
      let ref = 0;
      for (const g of b.groups)
        for (const r of g.runs) {
          const weight =
            r.advantage / (method === "dapo" ? b.trainingTokens : GROUP_SIZE * GROUPS * r.ids.length);
          r.ids.forEach((id, t) => {
            const ratio = r.moves[t] ? p[id]! / old[id]! : (1 - p[id]!) / (1 - old[id]!);
            const clipped = Math.min(method === "dapo" ? 1.28 : 1.2, Math.max(0.8, ratio));
            ref -= Math.min(ratio * weight, clipped * weight);
          });
        }
      const fn = jit((...a: Tensor[]) => surrogate(a[0]!, a[1]!, a.slice(2), method), ctx);
      const inputs = [p, old, ...b.mass].map((a) => Tensor.fromArray(a, [STATES, 1], ctx));
      const out = await fn(...inputs);
      expect((await out.data())[0]).toBeCloseTo(ref, 5);
      out.dispose();
      inputs.forEach((x) => x.dispose());
      expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
    });
  }
  it("certifies a learned policy and runs 10,000 gates without a reset", async () => {
    const trainer = createTrainer(ctx, 64, 128, 42, "dapo", async (policy, seed, gap, method, ticks) =>
      combine(
        Array.from({ length: WORKERS }, (_, i) =>
          sampleShard({ policy, seed: (seed + Math.imul(i, 0x9e3779b9)) >>> 0, gap, method, ticks }),
        ),
        method,
      ),
    );
    try {
      let p = await trainer.predict();
      expect(certify(p, 0, "tiny")).toBeUndefined();
      let level = 0,
        streak = 0;
      for (let i = 1; i <= 60; i++) {
        const { gap, ticks } = difficulty(level);
        p = (await trainer.train(p, i * 3425621, gap, 0.002, false, ticks)).next;
        const best = certify(p, i, "tiny");
        if (best) {
          expect(best.transitions).toBeGreaterThan(141);
          const fly = soloFlight(best, 10405);
          for (let n = 0; n < 10000; n++) fly(16);
          expect(fly(0).score).toBe(10000);
          return;
        }
        streak = evaluate(p, gap, 3400187).mean >= Math.max(10, 30 - level * 8) ? streak + 1 : 0;
        if (streak >= 3 && level < 2) {
          level++;
          streak = 0;
        }
      }
      throw Error("No verified Standard policy");
    } finally {
      trainer.dispose();
    }
  }, 30000);
  it("learns from scratch and releases the model and optimizer state", async () => {
    const model = createTrainer(ctx);
    try {
      let p = await model.predict();
      expect(evaluate(p, 84).mean).toBe(0);
      for (let i = 1; i <= 35; i++) {
        const r = await model.train(p, i * 3425621, 84, 0.002, i === 5);
        p = r.next;
        expect(ctx.bufferPool.getStats().activeBuffers).toBe(16);
      }
      expect(evaluate(p, 84).mean).toBeGreaterThan(20);
    } finally {
      model.dispose();
    }
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
  }, 30000);
});
