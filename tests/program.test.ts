import { expect, it } from "vitest";
import { VisionProgram, unfold2d } from "../src/nn/vision.js";
import { initWebGPU } from "../src/runtime/device.js";
import { profileDispatches } from "../benchmarks/profile.js";

// A prime-length period shifts the pattern across tiles and across rows.
const data = (n: number, offset = 0) =>
  Float32Array.from({ length: n }, (_, i) => (((i * 137 + offset) % 4093) - 2046) / 1024);

it("replays a strided, padded HWC view with odd dimensions", async () => {
  const ctx = await initWebGPU();
  try {
    const g = new VisionProgram(ctx);
    const x = g.input([5, 7, 2]);
    const y = g.block(unfold2d(x, 3, 2, 1));
    const p = await g.compile([x], [y]);
    for (const phase of [0, 719]) {
      const a = data(70, phase);
      ctx.bufferPool.upload(p.bindings.get(x)!, a);
      await p.run();
      const expected: number[] = [];
      for (let y = 0; y < 5; y += 2)
        for (let x = 0; x < 7; x += 2)
          for (let r = y - 1; r <= y + 1; r++)
            for (let c = x - 1; c <= x + 1; c++)
              for (let i = 0; i < 2; i++)
                expected.push(c < 0 || c >= 7 || r < 0 || r >= 5 ? 0 : a[(r * 7 + c) * 2 + i]!);
      expect(await ctx.bufferPool.readFloat32(p.bindings.get(y)!, expected.length)).toEqual(
        new Float32Array(expected),
      );
    }
    p.dispose();
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
  } finally {
    ctx.destroy();
  }
});

it("checks every tile of an optimized projection against TensorScript, including tails and shared inputs", async () => {
  const ctx = await initWebGPU();
  try {
    const g = new VisionProgram(ctx);
    const x = g.input([67, 33]);
    const w = g.constant([263, 33], () => data(263 * 33, 79));
    const b = g.constant([263], () => data(263, 5));
    const y = g.linear(x.add(0.25), w, b, true);
    const z = g.block(y.add(1));
    const outputs: Float32Array[] = [];
    for (const vanilla of [true, false]) {
      const p = await g.compile([x], [y, z], { vanilla });
      expect(p.generated === p.steps.length).toBe(vanilla);
      ctx.bufferPool.upload(p.bindings.get(x)!, data(67 * 33, 17));
      await p.run();
      const result = await ctx.bufferPool.readFloat32(p.bindings.get(y)!, 67 * 263);
      const shifted = await ctx.bufferPool.readFloat32(p.bindings.get(z)!, 67 * 263);
      expect(shifted.every((a, i) => a === Math.fround(result[i]! + 1))).toBe(true);
      outputs.push(result);
      p.dispose();
      expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
    }
    expect(outputs[1]!.every((v, i) => Math.abs(v - outputs[0]![i]!) < 1e-4)).toBe(true);
  } finally {
    ctx.destroy();
  }
});

it("preserves each softmax row across repeated workgroup reductions", async () => {
  const ctx = await initWebGPU();
  try {
    for (const width of [337, 1024]) {
      const g = new VisionProgram(ctx);
      const x = g.input([49, width]),
        y = g.block(x.softmax(-1));
      const p = await g.compile([x], [y], { vanilla: true });
      const a = data(49 * width);
      ctx.bufferPool.upload(p.bindings.get(x)!, a);
      const expected = new Float32Array(a.length);
      for (let start = 0; start < a.length; start += width) {
        let sum = 0;
        for (let i = start; i < start + width; i++) sum += Math.exp(a[i]!);
        for (let i = start; i < start + width; i++) expected[i] = Math.exp(a[i]!) / sum;
      }
      for (let i = 0; i < 5; i++) {
        await p.run();
        const o = await ctx.bufferPool.readFloat32(p.bindings.get(y)!, a.length);
        expect(o.every((v, j) => Math.abs(v - expected[j]!) < 1e-7)).toBe(true);
      }
      p.dispose();
    }
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
  } finally {
    ctx.destroy();
  }
});

it("ranks repeated shaders by cumulative time, isolates grids and distinguishes missing samples", () => {
  const step = {
    label: "test",
    key: "a",
    wgsl: "a",
    workgroups: [1, 1, 1] as [number, number, number],
    buffers: [],
  };
  const steps = [step, step, { ...step, workgroups: [2, 1, 1] as [number, number, number] }];
  const p = profileDispatches(steps, [[0, 2, 2], [2, 2, 2], undefined]);
  expect(p.samples).toBe(2);
  expect(p.ranked).toHaveLength(2);
  expect(p.ranked[0]).toMatchObject({ first: 1, calls: 2, gpuMs: 3, sharePct: 60, zeroSamples: 1 });
  expect(p.stages.test).toBe(5);
  expect(profileDispatches(steps, [undefined]).ranked[0]!.gpuMs).toBeNull();
});
