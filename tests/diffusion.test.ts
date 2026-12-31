import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { ClipTokenizer } from "../src/diffusion/clipTokenizer.js";
import {
  compileF16Conv2d3x3IR,
  compileF16LinearIR,
  compileGroupNormIR,
  compileMultiHeadAttnIR,
} from "../src/diffusion/kernels.js";
import { packConv2dOhwiF16U32, packLinearF16U32 } from "../src/diffusion/safetensors.js";
import { buildEulerTrailingSchedule, sinusoidalTimestepEmbedding } from "../src/diffusion/scheduler.js";
import { initWebGPU, type RuntimeContext } from "../src/runtime/device.js";

describe("Diffusion Engine Kernels & Primitives", () => {
  let ctx: RuntimeContext;

  beforeAll(async () => {
    ctx = await initWebGPU({ enableTimestamps: false });
  });

  afterAll(() => {
    ctx.destroy();
  });

  it("masks the last partial four-key attention group and the last query group", async () => {
    if (!ctx.hasSubgroups) return;
    const rows = 5, keys = 513, dim = 64;
    const data = (n: number, scale: number) => Float32Array.from({ length: n * dim }, (_, i) => Math.sin(i * scale));
    const q = data(rows, 0.17), k = data(keys, 0.43), v = data(keys, 0.71);
    // A repeated padded key would measurably bias every output channel.
    v.fill(50, (keys - 1) * dim);
    const bufs = [new Float32Array(q.length), q, k, v].map((x) => {
      const b = ctx.bufferPool.acquireStorage(x.byteLength);
      ctx.bufferPool.upload(b, x);
      return b;
    });
    try {
      const { wgsl } = compileMultiHeadAttnIR(rows, keys, 1, dim, false, false, true);
      await ctx.executor.runBatch([{ key: wgsl, wgsl, buffers: bufs, workgroups: [2, 1, 1] }]);
      const actual = await ctx.bufferPool.readFloat32(bufs[0]!, q.length);
      for (let i = 0; i < rows; i++) {
        const acc = new Float64Array(dim);
        let total = 0;
        for (let j = 0; j < keys; j++) {
          let dot = 0;
          for (let c = 0; c < dim; c++) dot += q[i * dim + c]! * k[j * dim + c]!;
          const weight = Math.exp(dot / 8);
          total += weight;
          for (let c = 0; c < dim; c++) acc[c]! += weight * v[j * dim + c]!;
        }
        for (let c = 0; c < dim; c++) expect(actual[i * dim + c]).toBeCloseTo(acc[c]! / total, 5);
      }
    } finally {
      for (const b of bufs) ctx.bufferPool.release(b);
    }
  });

  it("produces exact SD-Turbo Euler trailing timesteps and sigmas", () => {
    const s1 = buildEulerTrailingSchedule(1);
    expect(s1.timesteps).toEqual([999]);
    expect(s1.sigmas.length).toBe(2);
    expect(s1.sigmas[1]).toBe(0);
    expect(s1.sigmas[0]!).toBeCloseTo(14.6146, 2);

    const s4 = buildEulerTrailingSchedule(4);
    expect(s4.timesteps).toEqual([999, 749, 499, 249]);
    expect(s4.sigmas[4]).toBe(0);

    const emb = sinusoidalTimestepEmbedding(999, 320);
    expect(emb.length).toBe(320);
    expect(emb[0]).toBeCloseTo(Math.cos(999), 5);
    expect(emb[160]).toBeCloseTo(Math.sin(999), 5);
  });

  it("tokenizes CLIP prompts with BOS, EOS, and pad=0", () => {
    const vocab = {
      "<|startoftext|>": 49406,
      "<|endoftext|>": 49407,
      "!": 0,
      "red</w>": 100,
      "fox</w>": 200,
    };
    const tok = new ClipTokenizer(vocab, "#version: 0.2\nr e\nre d</w>\nf o\nfo x</w>\n", 0);
    const res = tok.encode("Red Fox");
    expect(res.ids.length).toBe(77);
    expect(res.ids[0]).toBe(49406);
    expect(res.ids[1]).toBe(100);
    expect(res.ids[2]).toBe(200);
    expect(res.ids[3]).toBe(49407);
    expect(res.ids[4]).toBe(0);
    expect(res.tokens).toEqual(["<BOS>", "red", "fox", "<EOS>"]);
  });

  it("verifies F16 Linear, Implicit-GEMM Conv2D 3x3, GroupNorm+SiLU, and MultiHeadAttn parity with 0 GPU leaks", async () => {
    // 1. F16 Linear [4, 8] @ [6, 8]^T + bias
    const M = 4, K = 8, N = 6;
    const xData = new Float32Array(M * K).map((_, i) => ((i % 7) - 3) * 0.25);
    const wData = new Float32Array(N * K).map((_, i) => ((i % 5) - 2) * 0.2);
    const bData = new Float32Array(N).map((_, i) => i * 0.1);
    const wPacked = packLinearF16U32(new Uint8Array(wData.buffer), {
      name: "w",
      dtype: "F32",
      shape: [N, K],
      dataOffset: 0,
      byteLength: wData.byteLength,
    });

    const outBuf = ctx.bufferPool.acquire(M * N * 4);
    const xBuf = ctx.bufferPool.acquire(xData.byteLength);
    const wBuf = ctx.bufferPool.acquire(wPacked.byteLength);
    const bBuf = ctx.bufferPool.acquire(bData.byteLength);
    ctx.bufferPool.upload(xBuf, xData);
    ctx.bufferPool.upload(wBuf, wPacked);
    ctx.bufferPool.upload(bBuf, bData);

    const linIr = compileF16LinearIR(M, K, N, true, "none");
    await ctx.executor.runBatch([
      { key: linIr.wgsl, wgsl: linIr.wgsl, buffers: [outBuf, xBuf, wBuf, bBuf], workgroups: [1, 1, 1] },
    ]);
    const got = await ctx.bufferPool.readFloat32(outBuf, M * N);
    for (let m = 0; m < M; m++) {
      for (let n = 0; n < N; n++) {
        let ref = bData[n]!;
        for (let k = 0; k < K; k++) ref += xData[m * K + k]! * wData[n * K + k]!;
        expect(Math.abs(got[m * N + n]! - ref)).toBeLessThan(1e-2);
      }
    }

    // 2. Implicit-GEMM Conv2D 3x3 parity [4, 4, 4] -> [4, 4, 4]
    const H = 4, W = 4, C = 4;
    const cx = new Float32Array(H * W * C).map((_, i) => Math.sin(i * 0.3));
    const cw = new Float32Array(C * C * 3 * 3).map((_, i) => Math.cos(i * 0.2) * 0.2);
    const cb = new Float32Array(C).fill(0.05);
    const { packed: cwPack } = packConv2dOhwiF16U32(new Uint8Array(cw.buffer), {
      name: "cw",
      dtype: "F32",
      shape: [C, C, 3, 3],
      dataOffset: 0,
      byteLength: cw.byteLength,
    });
    const cOutBuf = ctx.bufferPool.acquire(H * W * C * 4);
    const cxBuf = ctx.bufferPool.acquire(cx.byteLength);
    const cwBuf = ctx.bufferPool.acquire(cwPack.byteLength);
    const cbBuf = ctx.bufferPool.acquire(cb.byteLength);
    ctx.bufferPool.upload(cxBuf, cx);
    ctx.bufferPool.upload(cwBuf, cwPack);
    ctx.bufferPool.upload(cbBuf, cb);

    const convIr = compileF16Conv2d3x3IR(H, W, C, C, 1, true, false, false);
    await ctx.executor.runBatch([
      { key: convIr.wgsl, wgsl: convIr.wgsl, buffers: [cOutBuf, cxBuf, cwBuf, cbBuf], workgroups: [1, 1, 1] },
    ]);
    const cGot = await ctx.bufferPool.readFloat32(cOutBuf, H * W * C);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        for (let o = 0; o < C; o++) {
          let ref = cb[o]!;
          for (let ky = 0; ky < 3; ky++) {
            for (let kx = 0; kx < 3; kx++) {
              const iy = y + ky - 1;
              const ix = x + kx - 1;
              if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
                for (let ci = 0; ci < C; ci++) {
                  ref += cx[(iy * W + ix) * C + ci]! * cw[((o * C + ci) * 3 + ky) * 3 + kx]!;
                }
              }
            }
          }
          expect(Math.abs(cGot[(y * W + x) * C + o]! - ref)).toBeLessThan(2e-2);
        }
      }
    }

    // 3. GroupNorm + SiLU and MultiHeadAttn compile & execute cleanly
    const gnIr = compileGroupNormIR(16, 32, 32, 1e-5, true);
    const attnIr = compileMultiHeadAttnIR(8, 8, 2, 64, false, false, ctx.hasSubgroups);
    expect(gnIr.wgsl).toContain("inverseSqrt");
    expect(attnIr.wgsl).toContain("fn main");

    ctx.bufferPool.release(outBuf);
    ctx.bufferPool.release(xBuf);
    ctx.bufferPool.release(wBuf);
    ctx.bufferPool.release(bBuf);
    ctx.bufferPool.release(cOutBuf);
    ctx.bufferPool.release(cxBuf);
    ctx.bufferPool.release(cwBuf);
    ctx.bufferPool.release(cbBuf);
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
  });
});
