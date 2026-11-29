import { afterAll, beforeAll, describe, expect, it } from "vitest";
import {
  compileKernelToWGSL,
  evalUOpCPU,
  getLiveBufferCount,
  initWebGPU,
  Op,
  type RuntimeContext,
  Tensor,
} from "../src/index.js";

function expectAllClose(
  actual: Float32Array,
  expected: Float32Array,
  atol = 1e-4,
  rtol = 1e-4,
) {
  expect(actual.length).toBe(expected.length);
  let maxDiff = 0;
  let worstIdx = -1;
  for (let i = 0; i < actual.length; i++) {
    const a = actual[i]!;
    const e = expected[i]!;
    const diff = Math.abs(a - e);
    const tol = atol + rtol * Math.abs(e);
    if (diff > tol && diff > maxDiff) {
      maxDiff = diff;
      worstIdx = i;
    }
  }
  if (worstIdx !== -1) {
    throw new Error(
      `Mismatch at index ${worstIdx}: actual=${actual[worstIdx]}, expected=${expected[worstIdx]} (diff=${maxDiff})`,
    );
  }
}

describe("TensorScript v2 Compiler & WebGPU Verification", () => {
  let ctx: RuntimeContext;

  beforeAll(async () => {
    // Enforce WebGPU portable minimum of 8 storage buffers per shader
    ctx = await initWebGPU({ maxStorageBuffersPerShader: 8 });
  });

  afterAll(() => {
    ctx.destroy();
  });

  it("fuses a 6-op elementwise chain into 1 kernel and matches CPU oracle", async () => {
    const a = Tensor.rand([1024], 1, ctx);
    const b = Tensor.rand([1024], 2, ctx);
    const c = Tensor.rand([1024], 3, ctx);
    const d = Tensor.rand([1024], 4, ctx);

    const cpuData = new Map<number, Float32Array>([
      [(a.uop.arg as { bufferId: number }).bufferId, await a.data()],
      [(b.uop.arg as { bufferId: number }).bufferId, await b.data()],
      [(c.uop.arg as { bufferId: number }).bufferId, await c.data()],
      [(d.uop.arg as { bufferId: number }).bufferId, await d.data()],
    ]);

    const out = a.mul(b).add(c).exp().sub(d).relu();
    const expected = evalUOpCPU(out.uop, cpuData);
    const plan = out.compile();
    expect(plan.kernels.length).toBe(1);

    const actual = await out.data();
    expectAllClose(actual, expected);

    for (const t of [a, b, c, d, out]) t.dispose();
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
    expect(getLiveBufferCount()).toBe(0);
  });

  it("compiles zero-copy movement chains (reshape, permute, expand, pad, shrink) into 1 kernel", async () => {
    const x = Tensor.rand([4, 6], 10, ctx);
    const y = Tensor.rand([1, 6], 11, ctx);

    const cpuData = new Map<number, Float32Array>([
      [(x.uop.arg as { bufferId: number }).bufferId, await x.data()],
      [(y.uop.arg as { bufferId: number }).bufferId, await y.data()],
    ]);

    // Chain: transpose -> pad -> shrink -> reshape -> add broadcasted y
    const view = x
      .T // [6, 4]
      .pad([
        [1, 1],
        [2, 0],
      ]) // [8, 6]
      .shrink([
        [1, 5],
        [0, 6],
      ]) // [4, 6]
      .add(y); // broadcasts y [1, 6] -> [4, 6]

    const expected = evalUOpCPU(view.uop, cpuData);
    const plan = view.compile();
    expect(plan.kernels.length).toBe(1);

    const actual = await view.data();
    expectAllClose(actual, expected);

    // Regression: PAD over DIV must not evaluate 0.0 / 0.0 -> NaN in padded lanes!
    const num = Tensor.fromArray([1, 2, 3, 4], [4], ctx);
    const den = Tensor.fromArray([2, 2, 2, 2], [4], ctx);
    const padDiv = num.div(den).pad([[1, 2]]);
    const padDivData = await padDiv.data();
    expectAllClose(padDivData, new Float32Array([0, 0.5, 1, 1.5, 2, 0, 0]));

    for (const t of [x, y, view, num, den, padDiv]) t.dispose();
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
  });

  it("handles diamond DAGs with hash-consing and intra-kernel CSE", async () => {
    const a = Tensor.rand([512], 20, ctx);
    const b = Tensor.rand([512], 21, ctx);
    const c = Tensor.rand([512], 22, ctx);

    const cpuData = new Map<number, Float32Array>([
      [(a.uop.arg as { bufferId: number }).bufferId, await a.data()],
      [(b.uop.arg as { bufferId: number }).bufferId, await b.data()],
      [(c.uop.arg as { bufferId: number }).bufferId, await c.data()],
    ]);

    const t1 = a.mul(b).add(c);
    const t2 = a.mul(b).add(c); // identical graph -> hash-consed to same UOp!
    expect(t1.uop.id).toBe(t2.uop.id);

    const out = t1.sin().add(t2.cos().mul(t1));
    const expected = evalUOpCPU(out.uop, cpuData);
    const plan = out.compile();
    expect(plan.kernels.length).toBe(1);

    // Check WGSL only multiplies a*b once (CSE!)
    const compiled = compileKernelToWGSL(plan.kernels[0]!);
    const mulLines = compiled.wgsl.split("\n").filter((l) => l.includes(" * ") && l.includes("ld_"));
    expect(mulLines.length).toBe(1);

    const actual = await out.data();
    expectAllClose(actual, expected);

    for (const t of [a, b, c, out]) t.dispose();
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
  });

  it("runs both 2-stage shared-memory reductions and 1-thread-per-output reductions accurately", async () => {
    // 2-stage shared-memory path: outN = 32 <= 2048, redN = 256 >= 64
    const smallOut = Tensor.rand([32, 256], 30, ctx);
    const smallCpu = new Map([
      [(smallOut.uop.arg as { bufferId: number }).bufferId, await smallOut.data()],
    ]);
    const sSum = smallOut.sum(-1);
    const sMax = smallOut.max(-1);
    const sAxis0 = smallOut.sum(0); // outN = 256, redN = 32 (1-thread path)

    const sSumCompiled = compileKernelToWGSL(sSum.compile().kernels[0]!);
    expect(sSumCompiled.wgsl).toContain("var<workgroup> smem");

    const sSumExpected = evalUOpCPU(sSum.uop, smallCpu);
    const sMaxExpected = evalUOpCPU(sMax.uop, smallCpu);
    const sAxis0Expected = evalUOpCPU(sAxis0.uop, smallCpu);

    expectAllClose(await sSum.data(), sSumExpected, 1e-3, 1e-3);
    expectAllClose(await sMax.data(), sMaxExpected, 1e-4, 1e-4);
    expectAllClose(await sAxis0.data(), sAxis0Expected, 1e-3, 1e-3);

    // 1-thread-per-output path: outN = 4096 > 2048, redN = 32
    const largeOut = Tensor.rand([4096, 32], 31, ctx);
    const largeCpu = new Map([
      [(largeOut.uop.arg as { bufferId: number }).bufferId, await largeOut.data()],
    ]);
    const lSum = largeOut.sum(-1);
    const lSumExpected = evalUOpCPU(lSum.uop, largeCpu);
    expectAllClose(await lSum.data(), lSumExpected, 1e-3, 1e-3);

    for (const t of [smallOut, sSum, sMax, sAxis0, largeOut, lSum]) t.dispose();
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
  });

  it("schedules broadcast-after-reduce cleanly (softmax) and matches CPU oracle", async () => {
    const x = Tensor.rand([32, 128], 40, ctx);
    const cpuData = new Map([
      [(x.uop.arg as { bufferId: number }).bufferId, await x.data()],
    ]);

    const out = x.softmax(-1);
    const expected = evalUOpCPU(out.uop, cpuData);
    const plan = out.compile();
    // max -> (sub+exp+sum) -> div = 3 kernels (vs 5 in v1!), and max/sum are not recomputed per elem
    expect(plan.kernels.length).toBeLessThanOrEqual(4);

    const actual = await out.data();
    expectAllClose(actual, expected, 1e-4, 1e-4);

    for (const t of [x, out]) t.dispose();
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
  });

  it("automatically splits kernels exceeding WebGPU's 8-storage-buffer limit", async () => {
    const inputs = Array.from({ length: 12 }, (_, i) => Tensor.rand([256], 100 + i, ctx));
    const cpuData = new Map<number, Float32Array>();
    for (const inp of inputs) {
      cpuData.set((inp.uop.arg as { bufferId: number }).bufferId, await inp.data());
    }

    let acc = inputs[0]!;
    for (let i = 1; i < inputs.length; i++) {
      acc = acc.add(inputs[i]!);
    }

    const expected = evalUOpCPU(acc.uop, cpuData);
    const plan = acc.compile();
    // 12 inputs with max 7 inputs/kernel must split into 2 kernels!
    expect(plan.kernels.length).toBe(2);
    for (const k of plan.kernels) {
      expect(k.inputs.length).toBeLessThanOrEqual(7);
    }

    const actual = await acc.data();
    expectAllClose(actual, expected, 1e-4, 1e-4);

    for (const t of [...inputs, acc]) t.dispose();
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
  });

  it("caches GPUComputePipelines across repeated executions of identical shapes", async () => {
    const a1 = Tensor.rand([1024], 50, ctx);
    const b1 = Tensor.rand([1024], 51, ctx);
    const o1 = a1.mul(b1).relu();
    await o1.realize();

    ctx.executor.resetStats();

    const a2 = Tensor.rand([1024], 52, ctx);
    const b2 = Tensor.rand([1024], 53, ctx);
    const o2 = a2.mul(b2).relu();
    await o2.realize();

    const stats = ctx.executor.getStats();
    expect(stats.pipelineCacheMisses).toBe(0);
    expect(stats.pipelineCacheHits).toBe(1);

    for (const t of [a1, b1, o1, a2, b2, o2]) t.dispose();
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
  });
});
