/**
 * Unit tests for TensorScript v2 LLM & MoE WebGPU kernels.
 * Verifies exact numerical equivalence against CPU references + zero GPU buffer leaks.
 */
import { describe, expect, it } from "vitest";
import { initWebGPU } from "../src/runtime/device.js";
import { f16ToF32, f32ToF16 } from "../src/llm/gguf.js";
import {
  buildArgmaxWGSL,
  buildGqaDecodeWGSL,
  buildMoeRouterTopKWGSL,
  buildQ4GemvWGSL,
  buildQ4MoeDownWGSL,
  buildQ4MoeGateUpWGSL,
  buildQkRopeKvWriteWGSL,
  buildRmsNormWGSL,
  buildSwiGluWGSL,
  compileGqaDecodeIR,
} from "../src/llm/kernels.js";

function makeDeterministicQ4(rows: number, inDim: number, isQ4_1: boolean) {
  const numBlocks = inDim / 32;
  const totalBlocks = rows * numBlocks;
  const quants = new Uint32Array(totalBlocks * 4);
  const scales = new Uint32Array(Math.ceil(totalBlocks / 2));
  const scalesU16 = new Uint16Array(scales.buffer);
  const mins = isQ4_1 ? new Uint32Array(Math.ceil(totalBlocks / 2)) : null;
  const minsU16 = mins ? new Uint16Array(mins.buffer) : null;
  const dense = new Float32Array(rows * inDim);

  let seed = 1337;
  const nextRand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return (seed & 0xffff) / 65535;
  };

  for (let r = 0; r < rows; r++) {
    for (let b = 0; b < numBlocks; b++) {
      const blkIdx = r * numBlocks + b;
      const dBits = f32ToF16((nextRand() - 0.5) * 0.25);
      const d = f16ToF32(dBits);
      scalesU16[blkIdx] = dBits;
      let m = -8.0 * d;
      if (isQ4_1) {
        const mBits = f32ToF16((nextRand() - 0.5) * 0.1);
        m = f16ToF32(mBits);
        minsU16![blkIdx] = mBits;
      }

      for (let w = 0; w < 4; w++) {
        let word = 0;
        for (let byte = 0; byte < 4; byte++) {
          const lo = Math.floor(nextRand() * 16) & 15;
          const hi = Math.floor(nextRand() * 16) & 15;
          word |= ((lo | (hi << 4)) << (byte * 8)) >>> 0;
          const base = r * inDim + b * 32;
          dense[base + w * 4 + byte] = d * lo + m;
          dense[base + 16 + w * 4 + byte] = d * hi + m;
        }
        quants[blkIdx * 4 + w] = word >>> 0;
      }
    }
  }
  return { quants, scales, mins, dense };
}

describe("LLM & MoE WebGPU kernels", () => {
  it("Q4_0 and Q4_1 GEMV match exact CPU reference", async () => {
    const ctx = await initWebGPU();
    const inDim = 128;
    const outDim = 64;
    const x = new Float32Array(inDim);
    for (let i = 0; i < inDim; i++) x[i] = Math.sin(i * 0.13);

    for (const isQ4_1 of [false, true]) {
      const { quants, scales, mins, dense } = makeDeterministicQ4(outDim, inDim, isQ4_1);
      const wgsl = buildQ4GemvWGSL(inDim, outDim, isQ4_1, 0.5);

      const outB = ctx.bufferPool.acquireStorage(outDim * 4);
      const xB = ctx.bufferPool.acquireStorage(x.byteLength);
      const qB = ctx.bufferPool.acquireStorage(quants.byteLength);
      const sB = ctx.bufferPool.acquireStorage(scales.byteLength);
      const mB = mins ? ctx.bufferPool.acquireStorage(mins.byteLength) : null;

      ctx.bufferPool.upload(xB, x);
      ctx.bufferPool.upload(qB, quants);
      ctx.bufferPool.upload(sB, scales);
      if (mB && mins) ctx.bufferPool.upload(mB, mins);

      const bufs = mB ? [outB, xB, qB, sB, mB] : [outB, xB, qB, sB];
      await ctx.executor.runBatch([
        { key: wgsl, wgsl, buffers: bufs, workgroups: [Math.ceil(outDim / 8), 1, 1] },
      ]);
      const got = await ctx.bufferPool.readFloat32(outB, outDim);

      let maxErr = 0;
      for (let r = 0; r < outDim; r++) {
        let ref = 0;
        for (let k = 0; k < inDim; k++) ref += dense[r * inDim + k]! * x[k]!;
        ref *= 0.5;
        maxErr = Math.max(maxErr, Math.abs(got[r]! - ref));
      }
      expect(maxErr).toBeLessThan(1e-4);

      for (const b of bufs) ctx.bufferPool.release(b);
    }
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
  });

  it("MoE router + indexed top-K Gate/Up + SwiGLU + fused Down match exact CPU reference", async () => {
    const ctx = await initWebGPU();
    const dim = 64;
    const ffnDim = 32;
    const numExperts = 8;
    const topK = 3;

    const x = new Float32Array(dim);
    for (let i = 0; i < dim; i++) x[i] = Math.cos(i * 0.21);

    const routerW = new Float32Array(numExperts * dim);
    for (let i = 0; i < routerW.length; i++) routerW[i] = Math.sin(i * 0.37) * 0.2;

    const gateQ = makeDeterministicQ4(numExperts * ffnDim, dim, false);
    const upQ = makeDeterministicQ4(numExperts * ffnDim, dim, false);
    const downQ = makeDeterministicQ4(numExperts * dim, ffnDim, false);

    // CPU reference
    const logits = new Float32Array(numExperts);
    for (let e = 0; e < numExperts; e++) {
      let s = 0;
      for (let i = 0; i < dim; i++) s += routerW[e * dim + i]! * x[i]!;
      logits[e] = s;
    }
    const maxL = Math.max(...logits);
    const probs = Array.from(logits, (v) => Math.exp(v - maxL));
    const sumP = probs.reduce((a, b) => a + b, 0);
    const normP = probs.map((p) => p / sumP);
    const order = normP.map((p, i) => ({ p, i })).sort((a, b) => b.p - a.p).slice(0, topK);
    const topSum = order.reduce((a, b) => a + b.p, 0);
    const refIds = order.map((o) => o.i);
    const refWeights = order.map((o) => o.p / topSum);

    const refOut = new Float32Array(dim);
    for (let s = 0; s < topK; s++) {
      const eId = refIds[s]!;
      const eW = refWeights[s]!;
      const act = new Float32Array(ffnDim);
      for (let r = 0; r < ffnDim; r++) {
        let g = 0;
        let u = 0;
        const rowOff = (eId * ffnDim + r) * dim;
        for (let k = 0; k < dim; k++) {
          g += gateQ.dense[rowOff + k]! * x[k]!;
          u += upQ.dense[rowOff + k]! * x[k]!;
        }
        act[r] = (g / (1 + Math.exp(-g))) * u;
      }
      for (let r = 0; r < dim; r++) {
        let dSum = 0;
        const rowOff = (eId * dim + r) * ffnDim;
        for (let k = 0; k < ffnDim; k++) dSum += downQ.dense[rowOff + k]! * act[k]!;
        refOut[r] = refOut[r]! + eW * dSum;
      }
    }

    // GPU execution
    const alloc = (bytes: number) => ctx.bufferPool.acquireStorage(bytes);
    const bufs: ReturnType<typeof alloc>[] = [];
    const track = (b: ReturnType<typeof alloc>) => {
      bufs.push(b);
      return b;
    };

    const xB = track(alloc(x.byteLength));
    const rWB = track(alloc(routerW.byteLength));
    const idsB = track(alloc(topK * 4));
    const wtsB = track(alloc(topK * 4));
    const gOutB = track(alloc(topK * ffnDim * 4));
    const uOutB = track(alloc(topK * ffnDim * 4));
    const actB = track(alloc(topK * ffnDim * 4));
    const outB = track(alloc(dim * 4));
    const gQB = track(alloc(gateQ.quants.byteLength));
    const gSB = track(alloc(gateQ.scales.byteLength));
    const uQB = track(alloc(upQ.quants.byteLength));
    const uSB = track(alloc(upQ.scales.byteLength));
    const dQB = track(alloc(downQ.quants.byteLength));
    const dSB = track(alloc(downQ.scales.byteLength));

    ctx.bufferPool.upload(xB, x);
    ctx.bufferPool.upload(rWB, routerW);
    ctx.bufferPool.upload(gQB, gateQ.quants);
    ctx.bufferPool.upload(gSB, gateQ.scales);
    ctx.bufferPool.upload(uQB, upQ.quants);
    ctx.bufferPool.upload(uSB, upQ.scales);
    ctx.bufferPool.upload(dQB, downQ.quants);
    ctx.bufferPool.upload(dSB, downQ.scales);

    const wRouter = buildMoeRouterTopKWGSL(dim, numExperts, topK);
    const wGate = buildQ4MoeGateUpWGSL(dim, ffnDim, false);
    const wSwi = buildSwiGluWGSL(topK * ffnDim);
    const wDown = buildQ4MoeDownWGSL(ffnDim, dim, topK, false);

    await ctx.executor.runBatch([
      { key: wRouter, wgsl: wRouter, buffers: [idsB, wtsB, xB, rWB], workgroups: [1, 1, 1] },
      { key: wGate, wgsl: wGate, buffers: [gOutB, xB, gQB, gSB, idsB], workgroups: [Math.ceil(ffnDim / 4), topK, 1] },
      { key: wGate, wgsl: wGate, buffers: [uOutB, xB, uQB, uSB, idsB], workgroups: [Math.ceil(ffnDim / 4), topK, 1] },
      { key: wSwi, wgsl: wSwi, buffers: [actB, gOutB, uOutB], workgroups: [1, 1, 1] },
      { key: wDown, wgsl: wDown, buffers: [outB, actB, dQB, dSB, idsB, wtsB], workgroups: [Math.ceil(dim / 8), 1, 1] },
    ]);

    const gotIds = await ctx.bufferPool.readUint32(idsB, topK);
    const gotOut = await ctx.bufferPool.readFloat32(outB, dim);
    expect(Array.from(gotIds)).toEqual(refIds);

    let maxErr = 0;
    for (let i = 0; i < dim; i++) maxErr = Math.max(maxErr, Math.abs(gotOut[i]! - refOut[i]!));
    expect(maxErr).toBeLessThan(1e-4);

    for (const b of bufs) ctx.bufferPool.release(b);
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
  });

  it("RMSNorm, RoPE + GQA decode, and GPU Argmax match CPU references with 0 leaks", async () => {
    const ctx = await initWebGPU();
    const dim = 64;
    const nHeads = 4;
    const nKvHeads = 2;
    const headDim = 16;
    const maxSeq = 8;

    const alloc = (bytes: number) => ctx.bufferPool.acquireStorage(bytes);
    const bufs: ReturnType<typeof alloc>[] = [];
    const track = (b: ReturnType<typeof alloc>) => {
      bufs.push(b);
      return b;
    };

    // 1. RMSNorm
    const x = new Float32Array(dim);
    const w = new Float32Array(dim);
    for (let i = 0; i < dim; i++) {
      x[i] = Math.sin(i * 0.5);
      w[i] = 1 + 0.1 * Math.cos(i);
    }
    const xB = track(alloc(x.byteLength));
    const wB = track(alloc(w.byteLength));
    const normOutB = track(alloc(x.byteLength));
    ctx.bufferPool.upload(xB, x);
    ctx.bufferPool.upload(wB, w);

    const wRms = buildRmsNormWGSL(dim, 1e-6);
    await ctx.executor.runBatch([
      { key: wRms, wgsl: wRms, buffers: [normOutB, xB, wB], workgroups: [1, 1, 1] },
    ]);
    const gotNorm = await ctx.bufferPool.readFloat32(normOutB, dim);
    const ss = x.reduce((a, v) => a + v * v, 0) / dim;
    const inv = 1 / Math.sqrt(ss + 1e-6);
    for (let i = 0; i < dim; i++) {
      expect(Math.abs(gotNorm[i]! - x[i]! * inv * w[i]!)).toBeLessThan(1e-5);
    }

    // 2. Interleaved RoPE + KV write + GQA decode at pos=0 (single token -> output must equal V!)
    const q = new Float32Array(nHeads * headDim);
    const k = new Float32Array(nKvHeads * headDim);
    const v = new Float32Array(nKvHeads * headDim);
    for (let i = 0; i < q.length; i++) q[i] = Math.sin(i + 1);
    for (let i = 0; i < k.length; i++) {
      k[i] = Math.cos(i + 1);
      v[i] = (i + 1) * 0.05;
    }

    const qB = track(alloc(q.byteLength));
    const kB = track(alloc(k.byteLength));
    const vB = track(alloc(v.byteLength));
    const kCacheB = track(alloc(nKvHeads * maxSeq * headDim * 4));
    const vCacheB = track(alloc(nKvHeads * maxSeq * headDim * 4));
    const posB = track(alloc(4));
    const attnOutB = track(alloc(q.byteLength));

    ctx.bufferPool.upload(qB, q);
    ctx.bufferPool.upload(kB, k);
    ctx.bufferPool.upload(vB, v);
    ctx.bufferPool.upload(posB, new Uint32Array([0]));

    const wRope = buildQkRopeKvWriteWGSL(nHeads, nKvHeads, headDim, maxSeq, 10000, 1e-6, false, false);
    const wGqa = buildGqaDecodeWGSL(nHeads, nKvHeads, headDim, maxSeq, 1 / Math.sqrt(headDim));
    await ctx.executor.runBatch([
      { key: wRope, wgsl: wRope, buffers: [qB, kB, vB, kCacheB, vCacheB, posB], workgroups: [nHeads + nKvHeads, 1, 1] },
      { key: wGqa, wgsl: wGqa, buffers: [attnOutB, qB, kCacheB, vCacheB, posB], workgroups: [nHeads, 1, 1] },
    ]);
    const gotAttn = await ctx.bufferPool.readFloat32(attnOutB, nHeads * headDim);
    for (let h = 0; h < nHeads; h++) {
      const kvH = Math.floor(h / (nHeads / nKvHeads));
      for (let d = 0; d < headDim; d++) {
        expect(Math.abs(gotAttn[h * headDim + d]! - v[kvH * headDim + d]!)).toBeLessThan(1e-5);
      }
    }

    // 3. GPU Argmax
    const logits = new Float32Array(1024);
    for (let i = 0; i < logits.length; i++) logits[i] = Math.sin(i * 0.1);
    logits[777] = 42.5;
    const logitsB = track(alloc(logits.byteLength));
    const tokB = track(alloc(4));
    ctx.bufferPool.upload(logitsB, logits);

    const wArg = buildArgmaxWGSL(logits.length);
    await ctx.executor.runBatch([
      { key: wArg, wgsl: wArg, buffers: [tokB, logitsB], workgroups: [1, 1, 1] },
    ]);
    const gotTok = await ctx.bufferPool.readUint32(tokB, 1);
    expect(gotTok[0]).toBe(777);

    for (const b of bufs) ctx.bufferPool.release(b);
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
  });

  it("Multi-tile FlashDecoding GQA (maxSeq=4096, seqLen=300, packed f16 KV) matches CPU reference", async () => {
    const ctx = await initWebGPU({ enableTimestamps: false });
    const nHeads = 4;
    const nKvHeads = 2;
    const headDim = 64;
    const maxSeq = 4096;
    const seqLen = 300; // spans multiple 64- and 256-token tiles
    const attnScale = 1 / Math.sqrt(headDim);

    const q = new Float32Array(nHeads * headDim);
    for (let i = 0; i < q.length; i++) q[i] = Math.sin(i * 0.37) * 0.7;

    // Pack f16 K and V caches [nKvHeads, maxSeq, headDim] -> Uint16Array (reinterpreted as u32)
    const kvElems = nKvHeads * maxSeq * headDim;
    const kF16 = new Uint16Array(kvElems);
    const vF16 = new Uint16Array(kvElems);
    const kRef = new Float32Array(kvElems);
    const vRef = new Float32Array(kvElems);
    for (let kvH = 0; kvH < nKvHeads; kvH++) {
      for (let t = 0; t < seqLen; t++) {
        for (let d = 0; d < headDim; d++) {
          const idx = (kvH * maxSeq + t) * headDim + d;
          const kf = Math.cos((t * 17 + d * 3 + kvH * 11) * 0.13) * 0.6;
          const vf = Math.sin((t * 11 + d * 5 + kvH * 7) * 0.19) * 0.8;
          kF16[idx] = f32ToF16(kf);
          vF16[idx] = f32ToF16(vf);
          kRef[idx] = f16ToF32(kF16[idx]!);
          vRef[idx] = f16ToF32(vF16[idx]!);
        }
      }
    }

    // Exact CPU reference
    const cpuOut = new Float32Array(nHeads * headDim);
    for (let h = 0; h < nHeads; h++) {
      const kvH = Math.floor(h / (nHeads / nKvHeads));
      const scores = new Float32Array(seqLen);
      let maxS = -Infinity;
      for (let t = 0; t < seqLen; t++) {
        let dot = 0;
        for (let d = 0; d < headDim; d++) {
          dot += q[h * headDim + d]! * kRef[(kvH * maxSeq + t) * headDim + d]!;
        }
        scores[t] = dot * attnScale;
        if (scores[t]! > maxS) maxS = scores[t]!;
      }
      let sumE = 0;
      for (let t = 0; t < seqLen; t++) {
        scores[t] = Math.exp(scores[t]! - maxS);
        sumE += scores[t]!;
      }
      for (let d = 0; d < headDim; d++) {
        let acc = 0;
        for (let t = 0; t < seqLen; t++) {
          acc += (scores[t]! / sumE) * vRef[(kvH * maxSeq + t) * headDim + d]!;
        }
        cpuOut[h * headDim + d] = acc;
      }
    }

    const qB = ctx.bufferPool.acquireStorage(q.byteLength);
    const kCacheB = ctx.bufferPool.acquireStorage(kF16.byteLength);
    const vCacheB = ctx.bufferPool.acquireStorage(vF16.byteLength);
    const posB = ctx.bufferPool.acquireStorage(4);
    const outB = ctx.bufferPool.acquireStorage(q.byteLength);

    ctx.bufferPool.upload(qB, q);
    ctx.bufferPool.upload(kCacheB, new Uint32Array(kF16.buffer));
    ctx.bufferPool.upload(vCacheB, new Uint32Array(vF16.buffer));
    ctx.bufferPool.upload(posB, new Uint32Array([seqLen - 1]));

    // Test both subgroup fast path (if supported) and fallback tree-reduce path
    const modes = ctx.hasSubgroups ? [true, false] : [false];
    for (const hasSubgroups of modes) {
      const ir = compileGqaDecodeIR(nHeads, nKvHeads, headDim, maxSeq, attnScale, true, { hasSubgroups });
      await ctx.executor.runBatch([
        { key: ir.wgsl, wgsl: ir.wgsl, buffers: [outB, qB, kCacheB, vCacheB, posB], workgroups: [nHeads, 1, 1] },
      ]);
      const got = await ctx.bufferPool.readFloat32(outB, nHeads * headDim);
      for (let i = 0; i < got.length; i++) {
        expect(Math.abs(got[i]! - cpuOut[i]!)).toBeLessThan(1e-4);
      }
    }

    ctx.bufferPool.release(qB);
    ctx.bufferPool.release(kCacheB);
    ctx.bufferPool.release(vCacheB);
    ctx.bufferPool.release(posB);
    ctx.bufferPool.release(outB);
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
  });
});
