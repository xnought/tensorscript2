import { afterAll, beforeAll, describe, expect, it } from "vitest";
import {
  evalUOpCPU,
  getLiveBufferCount,
  initWebGPU,
  jit,
  type RuntimeContext,
  Tensor,
} from "../src/index.js";

function expectAllClose(
  actual: Float32Array,
  expected: Float32Array,
  atol = 1e-3,
  rtol = 1e-3,
) {
  expect(actual.length).toBe(expected.length);
  for (let i = 0; i < actual.length; i++) {
    const diff = Math.abs(actual[i]! - expected[i]!);
    const tol = atol + rtol * Math.abs(expected[i]!);
    if (diff > tol) {
      throw new Error(
        `Mismatch at index ${i}: actual=${actual[i]}, expected=${expected[i]} (diff=${diff})`,
      );
    }
  }
}

describe("Phase 2 & 3: realizeAll, jit(fn), and Tiled Matmul + Epilogue Fusion", () => {
  let ctx: RuntimeContext;

  beforeAll(async () => {
    ctx = await initWebGPU({ maxStorageBuffersPerShader: 8 });
  });

  afterAll(() => {
    ctx.destroy();
  });

  it("realizeAll executes multiple outputs in one batched submission", async () => {
    const a = Tensor.rand([512], 1, ctx);
    const b = Tensor.rand([512], 2, ctx);
    const cpuData = new Map([
      [(a.uop.arg as { bufferId: number }).bufferId, await a.data()],
      [(b.uop.arg as { bufferId: number }).bufferId, await b.data()],
    ]);

    const shared = a.mul(b).add(1);
    const y1 = shared.sin();
    const y2 = shared.cos();
    const exp1 = evalUOpCPU(y1.uop, cpuData);
    const exp2 = evalUOpCPU(y2.uop, cpuData);

    ctx.executor.resetStats();
    await Tensor.realizeAll([y1, y2]);
    expect(ctx.executor.getStats().totalSubmissions).toBe(1);

    expectAllClose(await y1.data(), exp1, 1e-4, 1e-4);
    expectAllClose(await y2.data(), exp2, 1e-4, 1e-4);

    for (const t of [a, b, y1, y2]) t.dispose();
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
    expect(getLiveBufferCount()).toBe(0);
  });

  it("jit(fn) caches compiled schedule per shape and replays accurately with 0 leaks", async () => {
    const fn = jit((x: Tensor, y: Tensor) => x.mul(y).add(x).relu(), ctx);

    const a1 = Tensor.rand([256], 10, ctx);
    const b1 = Tensor.rand([256], 11, ctx);
    const r1 = await fn.runWithInfo([a1, b1]);
    expect(r1.cacheHit).toBe(false);
    expect(fn.cacheSize).toBe(1);

    // Second call with same shape must hit jit cache!
    const a2 = Tensor.rand([256], 12, ctx);
    const b2 = Tensor.rand([256], 13, ctx);
    const ref = a2.mul(b2).add(a2).relu();
    const refData = await ref.data();

    const r2 = await fn.runWithInfo([a2, b2]);
    expect(r2.cacheHit).toBe(true);
    expect(r2.batch.dispatches).toBe(1);
    expectAllClose(await r2.value.data(), refData, 1e-5, 1e-5);

    // Different shape triggers new cache entry
    const a3 = Tensor.rand([128], 14, ctx);
    const b3 = Tensor.rand([128], 15, ctx);
    const r3 = await fn.runWithInfo([a3, b3]);
    expect(r3.cacheHit).toBe(false);
    expect(fn.cacheSize).toBe(2);

    for (const t of [a1, b1, r1.value, a2, b2, ref, r2.value, a3, b3, r3.value]) {
      t.dispose();
    }
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
  });

  it("tiled matmul matches CPU oracle on non-multiple-of-64 shapes and matmulGeneral", async () => {
    const A = Tensor.rand([37, 53], 20, ctx);
    const B = Tensor.rand([53, 71], 21, ctx);
    const cpuData = new Map([
      [(A.uop.arg as { bufferId: number }).bufferId, await A.data()],
      [(B.uop.arg as { bufferId: number }).bufferId, await B.data()],
    ]);

    const outTiled = A.matmul(B);
    const outGen = A.matmulGeneral(B);
    const expected = evalUOpCPU(outTiled.uop, cpuData);

    expect(outTiled.compile().kernels.length).toBe(1);

    const tiledData = await outTiled.data();
    const genData = await outGen.data();
    expectAllClose(tiledData, expected, 1e-3, 1e-3);
    expectAllClose(genData, expected, 1e-3, 1e-3);

    for (const t of [A, B, outTiled, outGen]) t.dispose();
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
  });

  it("folds A.T and B.T zero-copy into matmul (1 kernel, no transpose copy)", async () => {
    const A = Tensor.rand([40, 30], 30, ctx); // A.T is [30, 40]
    const B = Tensor.rand([50, 40], 31, ctx); // B.T is [40, 50]
    const cpuData = new Map([
      [(A.uop.arg as { bufferId: number }).bufferId, await A.data()],
      [(B.uop.arg as { bufferId: number }).bufferId, await B.data()],
    ]);

    const outTT = A.T.matmul(B.T); // [30, 40] @ [40, 50] -> [30, 50]
    expect(outTT.compile().kernels.length).toBe(1);
    const expected = evalUOpCPU(outTT.uop, cpuData);
    expectAllClose(await outTT.data(), expected, 1e-3, 1e-3);

    for (const t of [A, B, outTT]) t.dispose();
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
  });

  it("fuses bias + activation epilogue directly into matmul (1 kernel instead of 3)", async () => {
    const X = Tensor.rand([64, 96], 40, ctx);
    const W = Tensor.rand([96, 80], 41, ctx);
    const b = Tensor.rand([1, 80], 42, ctx);
    const cpuData = new Map([
      [(X.uop.arg as { bufferId: number }).bufferId, await X.data()],
      [(W.uop.arg as { bufferId: number }).bufferId, await W.data()],
      [(b.uop.arg as { bufferId: number }).bufferId, await b.data()],
    ]);

    const out = X.matmul(W).add(b).relu();
    expect(out.compile().kernels.length).toBe(1);
    const expected = evalUOpCPU(out.uop, cpuData);
    expectAllClose(await out.data(), expected, 1e-3, 1e-3);

    for (const t of [X, W, b, out]) t.dispose();
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
  });

  it("supports 4D batched matmul with broadcasting and full scaled dot-product attention", async () => {
    const Q = Tensor.rand([2, 4, 19, 16], 50, ctx);
    const K = Tensor.rand([2, 4, 19, 16], 51, ctx);
    const V = Tensor.rand([2, 4, 19, 16], 52, ctx);
    const cpuData = new Map([
      [(Q.uop.arg as { bufferId: number }).bufferId, await Q.data()],
      [(K.uop.arg as { bufferId: number }).bufferId, await K.data()],
      [(V.uop.arg as { bufferId: number }).bufferId, await V.data()],
    ]);

    const scores = Q.matmul(K.T).mul(1 / Math.sqrt(16));
    const attn = scores.softmax(-1).matmul(V);
    const expected = evalUOpCPU(attn.uop, cpuData);

    const actual = await attn.data();
    expectAllClose(actual, expected, 1e-3, 1e-3);

    for (const t of [Q, K, V, attn]) t.dispose();
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
  });
});
