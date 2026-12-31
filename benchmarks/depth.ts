/** Measure warm model inference. Camera capture and rendering have a separate browser benchmark. */
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { cpus, release } from "node:os";
import { parseArgs } from "node:util";
import { createDepth, sizes, type Mode } from "../src/depth/engine.js";
import { isAutotuneEnabled } from "../src/compiler/autotune.js";
import { profileDispatches } from "./profile.js";
import { initWebGPU } from "../src/runtime/device.js";

const { values } = parseArgs({
  options: {
    vanilla: { type: "boolean", default: false },
    mode: { type: "string" },
    report: { type: "string" },
    "dump-dir": { type: "string" },
  },
});
const modes = Object.keys(sizes) as Mode[];
if (values.mode !== undefined && !modes.includes(values.mode as Mode))
  throw Error("Expected --mode fast, balanced or quality");
if (values.report && !values.mode) throw Error("Select one --mode for --report");
const root = ".cache/models/depth/";
const weights = readFileSync(root + "model.safetensors");
const ctx = await initWebGPU();
try {
  for (const mode of modes) {
    if (values.mode && mode !== values.mode) continue;
    ctx.bufferPool.resetCounters();
    const startBuild = performance.now();
    const e = await createDepth(ctx, weights, mode, false, { vanilla: values.vanilla });
    const buildMs = performance.now() - startBuild;
    const input = readFileSync(root + e.width + "-input.bin");
    const oracle = readFileSync(root + e.width + "-output.bin");
    const ref = new Float32Array(oracle.buffer, oracle.byteOffset, oracle.byteLength / 4);
    if (ref.length !== e.width * e.height || input.byteLength !== ref.length * 12)
      throw Error("Invalid fixture size");
    ctx.bufferPool.upload(e.input, input);
    const times: number[] = [];
    const samples: (number[] | undefined)[] = [];
    const allocated = ctx.bufferPool.getStats();
    ctx.executor.resetStats();
    let relativeL2 = 0;
    for (let i = -6; i < 35; i++) {
      const start = performance.now();
      const r = await e.run(i >= 30);
      await ctx.device.queue.onSubmittedWorkDone();
      if (i >= 0 && i < 30) times.push(performance.now() - start);
      // Read outside the timed region. Check both the warm and profiled executions.
      if (i === 29 || i === 34) {
        const output = await ctx.bufferPool.readFloat32(e.output, ref.length);
        let diff = 0,
          norm = 0;
        for (let j = 0; j < ref.length; j++) {
          diff += (ref[j]! - output[j]!) ** 2;
          norm += ref[j]! ** 2;
        }
        relativeL2 = Math.max(relativeL2, Math.sqrt(diff / norm));
        if (!(relativeL2 < 0.005)) throw Error("PyTorch parity failed: " + relativeL2);
      }
      if (ctx.bufferPool.getStats().activeBuffers !== allocated.activeBuffers)
        throw Error("Active buffer count changed");
      if (i >= 30) samples.push(r.perKernelGpuMs);
    }
    const profile = profileDispatches(e.steps, samples, values["dump-dir"]);
    if (profile.samples !== samples.length)
      console.warn("Incomplete GPU timestamps", profile.samples, "of", samples.length);
    times.sort((a, b) => a - b);
    const metrics = {
      activeBuffers: allocated.activeBuffers,
      peakMiB: ctx.bufferPool.getStats().peakActiveBytes / 2 ** 20,
      generated: e.generated,
      dispatches: e.steps.length,
      buildMs,
      relativeL2,
      p50Ms: times[15]!,
      p95Ms: times[28]!,
      activeMiB: allocated.activeBytes / 2 ** 20,
    };
    e.dispose();
    if (ctx.bufferPool.getStats().activeBuffers) throw Error("Leaked buffer");
    console.log(mode, { ...metrics, stages: profile.stages });
    if (profile.samples)
      console.table(
        profile.ranked
          .slice(0, 6)
          .map((f) => ({ ...f, gpuMs: f.gpuMs?.toFixed(3), sharePct: f.sharePct?.toFixed(1) })),
      );
    if (values.report) {
      const hash = createHash("sha256").update(weights).update(input).update(oracle).digest("hex");
      const adapter = ctx.device.adapterInfo;
      const report = {
        workload: `depth-v1/warm/6+30/${mode}/${hash}`,
        environment: [
          process.platform,
          release(),
          cpus()[0]?.model,
          process.version,
          adapter.vendor,
          adapter.architecture,
          adapter.device,
          adapter.description,
          ...[...ctx.device.features].sort(),
        ].join("/"),
        variant: { vanilla: values.vanilla, autotune: isAutotuneEnabled() },
        verified: true,
        metrics,
        profile,
        execution: ctx.executor.getStats(),
        times,
      };
      writeFileSync(values.report, JSON.stringify(report, null, 2) + "\n");
    }
    ctx.executor.clearCache();
  }
} finally {
  ctx.destroy();
}
