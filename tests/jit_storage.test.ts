import { expect, it } from "vitest";
import { initWebGPU, jit, Tensor } from "../src/index.js";
it("reuses dead JIT temporaries without recycling returned tensors or double releasing aliases", async () => {
  const ctx = await initWebGPU({ compactLargeBuffers: true });
  try {
    const pool = ctx.bufferPool;
    const buf = pool.acquireStorage(2 ** 20 + 4);
    expect(buf.bucketBytes).toBe(2 ** 20 + 256);
    pool.release(buf);
    pool.resetCounters();
    const a = Tensor.fromArray(new Float32Array(1024).fill(1), [32, 32], ctx);
    const b = Tensor.fromArray(
      Float32Array.from({ length: 1024 }, (_, i) => (i % 33 === 0 ? 2 : 0)),
      [32, 32],
      ctx,
    );
    const fn = jit((x: Tensor, w: Tensor) => {
      const keep = x.matmul(w);
      let y = keep;
      for (let i = 0; i < 5; i++) y = y.matmul(w);
      return [keep, y, y];
    }, ctx);
    const [first, last, alias] = await fn(a, b);
    expect(pool.getStats().peakActiveBytes).toBeLessThanOrEqual(5 * 4096);
    expect((await first!.data()).every((v) => v === 2)).toBe(true);
    last!.dispose();
    expect((await alias!.data()).every((v) => v === 64)).toBe(true);
    for (const t of [a, b, first!, alias!]) t.dispose();
    expect(pool.getStats().activeBuffers).toBe(0);
  } finally {
    ctx.destroy();
  }
});
