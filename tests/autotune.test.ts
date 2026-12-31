import { afterAll, beforeAll, describe, expect, it } from "vitest";
import {
  autotuneKernel,
  clearAutotuneCache,
  clearKernelOverrides,
  compileKernelToWGSL,
  evalUOpCPU,
  getKernelStructuralKey,
  initWebGPU,
  registerKernelOverride,
  type RuntimeContext,
  Tensor,
} from "../src/index.js";
import { generateCandidateConfigs } from "../src/compiler/autotune.js";
import { MATMUL_CANDIDATE_CONFIGS } from "../src/compiler/matmul.js";

function expectAllClose(actual: Float32Array, expected: Float32Array, tol = 1e-3) {
  expect(actual.length).toBe(expected.length);
  for (let i = 0; i < actual.length; i++) {
    const diff = Math.abs(actual[i]! - expected[i]!);
    if (diff > tol + tol * Math.abs(expected[i]!)) {
      throw new Error(`Mismatch at ${i}: ${actual[i]} vs ${expected[i]}`);
    }
  }
}

describe("Hardware Autotuner (BEAM) & WGSL Override Verification", () => {
  let ctx: RuntimeContext;

  beforeAll(async () => {
    ctx = await initWebGPU({ maxStorageBuffersPerShader: 8 });
  });

  afterAll(() => {
    clearKernelOverrides();
    clearAutotuneCache();
    ctx.destroy();
  });

  it("verifies vec4<f32> elementwise codegen matches CPU oracle", async () => {
    const a = Tensor.rand([1024], 1, ctx);
    const b = Tensor.rand([1024], 2, ctx);
    const cpuData = new Map([
      [(a.uop.arg as { bufferId: number }).bufferId, await a.data()],
      [(b.uop.arg as { bufferId: number }).bufferId, await b.data()],
    ]);

    const expr = a.mul(b).add(0.5).exp().relu();
    const expected = evalUOpCPU(expr.uop, cpuData);
    const plan = expr.compile().kernels[0]!;
    const v4 = compileKernelToWGSL(plan, { wgSize: 128, vec4: true });
    expect(v4.wgsl).toContain("array<vec4<f32>>");

    const outBuf = ctx.bufferPool.acquireStorage(1024 * 4);
    await ctx.executor.runBatch([
      {
        key: v4.key,
        wgsl: v4.wgsl,
        buffers: [outBuf, a._getManagedBuffer(), b._getManagedBuffer()],
        workgroups: v4.workgroups,
      },
    ]);
    const actual = await ctx.bufferPool.readFloat32(outBuf, 1024);
    expectAllClose(actual, expected, 1e-4);

    ctx.bufferPool.release(outBuf);
    a.dispose();
    b.dispose();
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
  });

  it("preserves shape-aware projection tiles across BEAM cache serialization", () => {
    const a = Tensor.rand([256, 512], 1, ctx);
    const b = Tensor.rand([512, 256], 2, ctx);
    try {
      const plan = a.matmul(b).compile().kernels[0]!;
      const baseline = compileKernelToWGSL(plan);
      expect(baseline.workgroups).toEqual([8, 16, 1]);
      const cached = JSON.parse(JSON.stringify(generateCandidateConfigs(plan)[0]));
      expect(compileKernelToWGSL(plan, cached).wgsl).toBe(baseline.wgsl);
    } finally {
      a.dispose();
      b.dispose();
    }
  });

  it("verifies EVERY Matmul candidate tile config on non-multiple-of-64 shapes", async () => {
    const A = Tensor.rand([37, 53], 10, ctx);
    const B = Tensor.rand([53, 71], 11, ctx);
    const cpuData = new Map([
      [(A.uop.arg as { bufferId: number }).bufferId, await A.data()],
      [(B.uop.arg as { bufferId: number }).bufferId, await B.data()],
    ]);

    const expr = A.matmul(B);
    const expected = evalUOpCPU(expr.uop, cpuData);
    const plan = expr.compile().kernels[0]!;
    const outBuf = ctx.bufferPool.acquireStorage(37 * 71 * 4);

    for (const cfg of MATMUL_CANDIDATE_CONFIGS) {
      const compiled = compileKernelToWGSL(plan, { matmul: cfg });
      await ctx.executor.runBatch([
        {
          key: compiled.key,
          wgsl: compiled.wgsl,
          buffers: [outBuf, A._getManagedBuffer(), B._getManagedBuffer()],
          workgroups: compiled.workgroups,
        },
      ]);
      const actual = await ctx.bufferPool.readFloat32(outBuf, 37 * 71);
      expectAllClose(actual, expected, 1e-3);
    }

    ctx.bufferPool.release(outBuf);
    A.dispose();
    B.dispose();
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
  });

  it("autotunes a kernel, caches the winner, and supports custom WGSL overrides", async () => {
    clearAutotuneCache();
    clearKernelOverrides();

    const a = Tensor.rand([256, 256], 20, ctx);
    const b = Tensor.rand([256, 256], 21, ctx);
    const expr = a.matmul(b);
    const plan = expr.compile().kernels[0]!;

    const tuned = await autotuneKernel(
      plan,
      [a._getManagedBuffer(), b._getManagedBuffer()],
      ctx,
      { runs: 2, verbose: false },
    );
    expect(tuned.wgsl.length).toBeGreaterThan(0);

    // Test custom WGSL override (e.g. LLM-edited kernel returning constant 42.0)
    const x = Tensor.rand([64], 30, ctx);
    const y = x.add(1.0);
    const yPlan = y.compile().kernels[0]!;
    const sKey = getKernelStructuralKey(yPlan);
    registerKernelOverride(sKey, {
      wgsl: `
        @group(0) @binding(0) var<storage, read_write> out: array<f32>;
        @group(0) @binding(1) var<storage, read> in_0: array<f32>;
        @compute @workgroup_size(64)
        fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
          if (gid.x < 64u) { out[gid.x] = 42.0 + in_0[gid.x] * 0.0; }
        }
      `,
      workgroups: [1, 1, 1],
      label: "llm_override_42",
    });

    const outData = await y.data();
    expect(outData[0]).toBe(42);
    expect(outData[63]).toBe(42);

    clearKernelOverrides();
    for (const t of [a, b, x, y]) t.dispose();
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
  });
});
