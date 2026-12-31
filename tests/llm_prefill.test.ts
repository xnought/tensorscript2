import { existsSync } from "node:fs";
import { expect, it } from "vitest";
import { LlmEngine } from "../src/llm/engine.js";
import { initWebGPU } from "../src/runtime/device.js";
import { createFileSource } from "../src/runtime/nodeFileSource.js";

for (const file of ["granite-3.1-1b-a400m-instruct-Q4_0.gguf", "OLMoE-1B-7B-0125-Instruct-Q4_0.gguf"]) {
  const path = ".cache/models/" + file;
  it.skipIf(!existsSync(path))(`prefill preserves greedy tokens and KV position for ${file}`, async () => {
    const ctx = await initWebGPU();
    const source = createFileSource(path);
    let engine: LlmEngine | undefined;
    try {
      engine = await LlmEngine.fromGgufSource(source, ctx, 128);
      const ids = engine.tokenizer.encode("Explain the colors of the rainbow in simple language. ".repeat(4));
      expect(ids.length).toBeGreaterThan(32);
      const active = ctx.bufferPool.getStats().activeBuffers;
      await expect(engine.prefill([])).rejects.toThrow("Empty prompt");
      await expect(engine.prefill(Array(129).fill(1))).rejects.toThrow("maxSeq");
      expect(engine.seqPos).toBe(0);
      const expected = [];
      for (const id of ids) expected.push((await engine.forwardToken(id)).tokenId);
      let next = expected.at(-1)!;
      const continuation = [];
      for (let i = 0; i < 12; i++) {
        next = (await engine.forwardToken(next)).tokenId;
        continuation.push(next);
      }
      engine.resetConversation();
      expect((await engine.prefill(ids.slice(0, 1))).tokenId).toBe(expected[0]);
      ctx.executor.resetStats();
      next = (await engine.prefill(ids.slice(1))).tokenId;
      expect(next).toBe(expected.at(-1));
      expect(engine.seqPos).toBe(ids.length);
      expect(ctx.executor.getStats().totalDispatches).toBeLessThan((ids.length - 1) * engine.dispatchesPerToken);
      for (const token of continuation) {
        next = (await engine.forwardToken(next)).tokenId;
        expect(next).toBe(token);
      }
      expect(ctx.bufferPool.getStats().activeBuffers).toBe(active);
    } finally {
      engine?.dispose();
      source.close();
      ctx.destroy();
    }
  }, 90000);
}
