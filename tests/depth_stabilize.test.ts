import { expect, it } from "vitest";
import { createStabilizer } from "../demo/depth-stabilize.js";
import { initWebGPU } from "../src/runtime/device.js";

it("stabilizes stationary depth without delaying moving edges, cuts or a new source", async () => {
  const ctx = await initWebGPU();
  const { device } = ctx;
  // Exercise the tail of the 256-thread pass and the 2048-sample motion estimate.
  const w = 129, h = 64, n = w * h;
  const make = (size: number, flags = GPUBufferUsage.STORAGE) =>
    device.createBuffer({ size, usage: flags | GPUBufferUsage.COPY_DST });
  const input = make(12 * n), prediction = make(4 * n);
  const points = make(16 * n, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
  const config = make(16, GPUBufferUsage.UNIFORM), read = make(points.size, GPUBufferUsage.MAP_READ);
  const filter = createStabilizer(device, input, prediction, points, config);
  const frame = async (d: Float32Array<ArrayBuffer>, rgb: Float32Array<ArrayBuffer>, useHistory = true) => {
    device.queue.writeBuffer(input, 0, rgb);
    device.queue.writeBuffer(prediction, 0, d);
    device.queue.writeBuffer(config, 0, new Float32Array([w, h, 0, +useHistory]));
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    filter.run(pass);
    pass.end();
    enc.copyBufferToBuffer(points, 0, read, 0, points.size);
    device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const values = new Float32Array(read.getMappedRange());
    const result = Float32Array.from(d, (_, i) => values[4 * i + 3]!);
    read.unmap();
    return result;
  };
  try {
    const rgb = new Float32Array(n * 3);
    const d = Float32Array.from({ length: n }, (_, i) => (i % w) / (w - 1));
    const first = await frame(d, rgb, false);
    expect(first[n - 1]).toBeCloseTo(1);
    expect(first[64]).toBeCloseTo(0.5);

    // Same geometry, shifted and rescaled prediction, one unstable pixel.
    const noisy = d.map((v) => 2 + 1.3 * v);
    noisy[64] = 2.78;
    const stable = await frame(noisy, rgb);
    expect(stable[32]).toBeCloseTo(0.25, 3);
    expect(Math.abs(stable[64]! - 0.5)).toBeLessThan(0.012);

    // Widespread, coherent brightness change vs localized motion.
    await frame(d, rgb, false);
    const flash = d.slice();
    flash[64] = 0.6;
    expect((await frame(flash, rgb.fill(0.5)))[64]).toBeLessThan(0.52);
    await frame(d, rgb.fill(0), false);
    rgb.fill(1, 64 * 3, 65 * 3);
    expect((await frame(flash, rgb))[64]).toBeCloseTo(0.6, 3);
    const occluded = flash.slice();
    occluded[32] = 0.95;
    expect((await frame(occluded, rgb))[32]).toBeCloseTo(0.95, 3);

    const cut = await frame(d.map((v) => 1 - v), rgb.fill(-2));
    expect(cut[32]).toBeCloseTo(0.75, 4);
    const reset = await frame(d, rgb, false);
    expect(reset[32]).toBeCloseTo(0.25, 4);
    expect((await frame(d.fill(3), rgb, false)).every((v) => v === 0)).toBe(true);
  } finally {
    filter.dispose();
    for (const b of [input, prediction, points, config, read]) b.destroy();
    ctx.destroy();
  }
});
