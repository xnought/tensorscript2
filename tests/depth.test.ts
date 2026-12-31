import { existsSync, readFileSync } from "node:fs";
import { describe, it, expect } from "vitest";
import { initWebGPU } from "../src/runtime/device.js";
import { createDepth, sizes, type Mode } from "../src/depth/engine.js";
import { positions } from "../src/depth/positions.js";

it("resamples position grids without mixing the class embedding into patches", () => {
  const pos = new Float32Array(1370 * 384).fill(3);
  pos.fill(1, 0, 384);
  const out = positions(pos, new Float32Array(384).fill(4), 24, 14);
  expect(out.length).toBe(337 * 384);
  expect(out[383]).toBe(5);
  expect(out.slice(384).every((x) => Math.abs(x - 3) < 1e-5)).toBe(true);
});

const root = ".cache/models/depth/";
const read = (name: string) => new Uint8Array(readFileSync(root + name));
describe.skipIf(!existsSync(root + "336-output.bin"))("Depth Anything V2 Small PyTorch parity", () => {
  it("reuses production scratch buffers with the portable attention path", async () => {
    const ctx = await initWebGPU();
    try {
      ctx.hasSubgroups = false;
      const e = await createDepth(ctx, read("model.safetensors"), "balanced");
      ctx.bufferPool.upload(e.input, read("336-input.bin"));
      const baseline = ctx.bufferPool.getStats().activeBuffers;
      const ref = new Float32Array(read("336-output.bin").buffer);
      for (let i = 0; i < 3; i++) {
        await e.run();
        const result = await ctx.bufferPool.readFloat32(e.output, ref.length);
        const err = result.reduce((s, v, j) => s + (ref[j]! - v) ** 2, 0);
        expect(Math.sqrt(err / ref.reduce((s, v) => s + v ** 2, 0))).toBeLessThan(0.005);
        expect(ctx.bufferPool.getStats().activeBuffers).toBe(baseline);
      }
      e.dispose();
      expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
    } finally {
      ctx.destroy();
    }
  }, 60000);

  for (const vanilla of [false, true])
    for (const mode of Object.keys(sizes) as Mode[]) {
      it(
        (vanilla ? "vanilla " : "optimized ") +
          mode +
          " matches each encoder block, fusion level and predicted depth",
        async () => {
          const ctx = await initWebGPU();
          try {
            const e = await createDepth(ctx, read("model.safetensors"), mode, true, { vanilla });
            expect(e.generated === e.steps.length).toBe(vanilla);
            const fixture = (name: string) => new Float32Array(read(e.width + "-" + name + ".bin").buffer);
            ctx.bufferPool.upload(e.input, fixture("input"));
            await e.run();
            expect(e.taps.size).toBe(17);
            e.taps.set("output", e.output);
            for (const [name, buf] of e.taps) {
              const ref = fixture(name);
              const result = await ctx.bufferPool.readFloat32(buf, ref.length);
              let error = 0,
                total = 0;
              for (let j = 0; j < ref.length; j++) {
                error += (ref[j]! - result[j]!) ** 2;
                total += ref[j]! ** 2;
              }
              expect(Math.sqrt(error / total), name).toBeLessThan(0.005);
            }
            e.dispose();
            expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
          } finally {
            ctx.destroy();
          }
        },
        60000,
      );
    }
});
