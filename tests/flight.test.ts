import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { initWebGPU, jit, Tensor, type RuntimeContext } from "../src/index.js";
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
} from "../src/flight/game.js";
import { createTrainer, surrogate } from "../src/flight/model.js";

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

describe("Sky Pup WebGPU", () => {
  let ctx: RuntimeContext;
  beforeAll(async () => {
    ctx = await initWebGPU({ compactLargeBuffers: true });
  });
  afterAll(() => ctx.destroy());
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
