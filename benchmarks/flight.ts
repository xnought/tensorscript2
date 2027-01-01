import { createTrainer } from "../src/flight/model.js";
import { initWebGPU } from "../src/runtime/device.js";
import { evaluate } from "../src/flight/game.js";

const tiny = process.argv.includes("--tiny");
const gap = process.argv.includes("--hard") ? 76 : 84;
const ctx = await initWebGPU({ maxStorageBuffersPerShader: 8, compactLargeBuffers: true });
try {
  for (const method of ["grpo", "dapo"] as const) {
    ctx.bufferPool.drainPool();
    ctx.bufferPool.resetCounters();
    const trainer = createTrainer(ctx, tiny ? 64 : 512, tiny ? 128 : 5120, 42, method);
    let p = await trainer.predict();
    const warm: number[] = [];
    let useful = 0,
      attempted = 0,
      replaced = 0,
      skipped = 0,
      perfect = 0,
      tokens = 0,
      elapsed = 0;
    console.log(method, trainer.parameters, "initial gates", evaluate(p, gap).mean);
    for (let i = 1; i <= 100; i++) {
      const t = performance.now();
      const r = await trainer.train(p, i * 3425621, gap, tiny ? 0.002 : 0.000045, i === 5);
      const ms = performance.now() - t;
      elapsed += ms;
      if (i > 5 && r.used) warm.push(ms);
      p = r.next;
      if (r.times) {
        const times = r.times;
        console.log(
          trainer
            .kernels()
            .map((k, j) => ({ name: k.label, ms: times[j]! }))
            .sort((a, b) => b.ms - a.ms)
            .slice(0, 3),
        );
      }
      const b = r.batch;
      useful += b.useful;
      attempted += b.groups.length;
      replaced += b.replaced;
      tokens += b.tokens;
      if (!r.used) skipped++;
      const gates = evaluate(p, gap).mean;
      if (!perfect && gates === 100) perfect = i;
      if (i % 20 === 0) console.log({ i, gates, useful, attempted, replaced, skipped });
    }
    warm.sort((a, b) => a - b);
    const stats = ctx.bufferPool.getStats();
    console.log({
      method,
      perfect,
      tokens,
      elapsed,
      medianMs: warm[Math.floor(warm.length / 2)],
      peakMiB: stats.peakActiveBytes / 2 ** 20,
      active: stats.activeBuffers,
    });
    trainer.dispose();
    if (ctx.bufferPool.getStats().activeBuffers) throw Error("Leaked training buffers");
  }
} finally {
  ctx.destroy();
}
