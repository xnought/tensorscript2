/** Warm inference and hardware stage timings. Run with pnpm tsx benchmarks/depth.ts. */
import { readFileSync } from "node:fs";
import { createDepth } from "../src/depth/engine.js";
import { initWebGPU } from "../src/runtime/device.js";

const root = ".cache/models/depth/";
const weights = readFileSync(root + "model.safetensors");
const ctx = await initWebGPU();
try {
  for (const mode of ["fast", "balanced", "quality"] as const) {
    const e = await createDepth(ctx, weights, mode);
    ctx.bufferPool.upload(e.input, readFileSync(root + e.width + "-input.bin"));
    const times: number[] = [];
    const stages: Record<string, number> = {};
    const kernels: Record<string, number> = {};
    for (let i = -6; i < 35; i++) {
      const start = performance.now();
      const r = await e.run(i >= 30);
      await ctx.device.queue.onSubmittedWorkDone();
      if (i >= 0 && i < 30) times.push(performance.now() - start);
      r.perKernelGpuMs?.forEach((ms, j) => {
        const label = e.steps[j]!.label!;
        stages[label] = (stages[label] ?? 0) + ms / 5;
        const key = label + " " + e.steps.findIndex((s) => s.key === e.steps[j]!.key);
        kernels[key] = (kernels[key] ?? 0) + ms / 5;
      });
    }
    times.sort((a, b) => a - b);
    console.log(mode, {
      p50: times[15],
      p95: times[28],
      stages,
      hot: Object.entries(kernels)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 5),
      MiB: ctx.bufferPool.getStats().activeBytes / 2 ** 20,
    });
    e.dispose();
    ctx.executor.clearCache();
    if (ctx.bufferPool.getStats().activeBuffers) throw Error("Leaked buffer");
  }
} finally {
  ctx.destroy();
}
