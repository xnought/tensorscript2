/**
 * Weight-free tests for the folding stack: sampler math, feature construction, structure
 * metrics, and every new WebGPU kernel against a CPU reference on synthetic data.
 * (Parity with the real SimpleFold / ESM2 weights lives in `fold_reference.test.ts`.)
 */
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { compileF16LinearIR, compileLinearSplitReduceIR, planLinear } from "../src/diffusion/kernels.js";
import { decodeSafetensorF32, packLinearF16U32, packLinearTiledF16U32, readSafetensorBytes } from "../src/diffusion/safetensors.js";
import {
  ATOM_FEAT_DIM,
  atomRopePositions,
  buildAtomFeatureMatrix,
  buildAxialRopeTable,
  buildFoldFeatures,
  cleanSequence,
  FOURIER_DIM,
  fourierFreqBands,
  type ResidueTable,
  toPdb,
} from "../src/fold/features.js";
import {
  compileAdaLayerNormIR,
  compileAtomGroupMeanIR,
  compileAttnProbsIR,
  compileAxpyIR,
  compileEsmRopeIR,
  compileFourierIR,
  compileHeadMeanIR,
  compileRopeQkNormIR,
  compileSelfAttnIR,
  compileSwiGluIR,
  compileUngroupAddIR,
} from "../src/fold/kernels.js";
import { applySuperposition, caBondStats, radiusOfGyration, scoreStructure, superpose } from "../src/fold/metrics.js";
import {
  centerCoords,
  diffusionCoefficient,
  emStep,
  gaussianSource,
  logTimesteps,
  predictX1,
  timestepEmbedding,
} from "../src/fold/sampler.js";
import { createMemoryGgufSource, f16ToF32, f32ToF16 } from "../src/llm/gguf.js";
import type { ManagedBuffer } from "../src/runtime/bufferPool.js";
import { initWebGPU, type RuntimeContext } from "../src/runtime/device.js";
import { grid1DWrap } from "../src/runtime/executor.js";
import { RangeProgress } from "../demo/fold-progress.js";
import { parseWeightsFromSource } from "../src/runtime/torchCheckpoint.js";

const table = JSON.parse(readFileSync(resolve(__dirname, "../demo/public/fold/residues.json"), "utf8")) as ResidueTable;

/** Deterministic pseudo-random floats in [-1, 1). */
function rand(n: number, seed: number): Float32Array {
  const g = gaussianSource(seed);
  return g(n).map((v) => Math.max(-3, Math.min(3, v)) / 3);
}

function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  expect(a.length).toBe(b.length);
  let mx = 0;
  for (let i = 0; i < a.length; i++) mx = Math.max(mx, Math.abs(a[i]! - b[i]!));
  return mx;
}

const silu = (x: number): number => x / (1 + Math.exp(-x));

describe("original checkpoint loading", () => {
  it("reads tensors straight out of a torch.save archive", async () => {
    const bytes = new Uint8Array(readFileSync(resolve(__dirname, "fixtures/tiny_checkpoint.pt")));
    let requests = 0;
    const memory = createMemoryGgufSource(bytes);
    const source = {
      byteLength: memory.byteLength,
      readRange: (offset: number, length: number) => {
        requests++;
        return memory.readRange(offset, length);
      },
    };
    const file = await parseWeightsFromSource(source, { stripPrefixes: ["encoder."] });
    expect(requests).toBeLessThanOrEqual(6); // magic, zip tail, zip64 record, directory, byteorder, pickle
    expect([...file.tensors.keys()]).toEqual(["layers.0.weight", "layers.0.bias", "shared_tail", "step"]);
    const read = async (name: string): Promise<number[]> => {
      const info = file.tensors.get(name)!;
      return [...decodeSafetensorF32(await readSafetensorBytes(file, info), info)];
    };
    const weight = file.tensors.get("layers.0.weight")!;
    expect([weight.dtype, ...weight.shape]).toEqual(["F32", 2, 3]);
    expect(await read("layers.0.weight")).toEqual([-0.5, -0.25, 0, 0.25, 0.5, 0.75]);
    expect(file.tensors.get("layers.0.bias")!.dtype).toBe("F16");
    expect(await read("layers.0.bias")).toEqual([1.5, -2.25, f16ToF32(f32ToF16(1e-3))]);
    // A view into a larger storage: the storage offset must be honoured
    expect(await read("shared_tail")).toEqual([8, 9, 10, 11]);
    expect(file.tensors.get("step")!.dtype).toBe("I64");
  });

  it("counts only unique bytes for parallel, overlapping checkpoint reads above 4 GiB", () => {
    const gib = 2 ** 30;
    const progress = new RangeProgress(5 * gib);
    expect(progress.add(4 * gib, gib)).toBe(gib);
    expect(progress.add(4 * gib, gib)).toBe(gib);
    expect(progress.add(0, gib)).toBe(2 * gib);
    expect(progress.add(2 * gib, gib)).toBe(3 * gib);
    expect(progress.add(gib - 32, 3 * gib + 64)).toBe(5 * gib);
    expect(progress.add(16, 50)).toBe(5 * gib);
    expect(() => progress.add(5 * gib, 1)).toThrow();
  });

  it("shares concurrent storage reads and fetches only the slice for uncached views", async () => {
    const bytes = new Uint8Array(readFileSync(resolve(__dirname, "fixtures/tiny_checkpoint.pt")));
    const source = createMemoryGgufSource(bytes);
    const lengths: number[] = [];
    const tracked = {
      byteLength: bytes.length,
      readRange(offset: number, length: number) {
        lengths.push(length);
        return source.readRange(offset, length);
      },
    };
    for (const maxCachedStorageBytes of [0, 1024]) {
      const file = await parseWeightsFromSource(tracked, { maxCachedStorageBytes, stripPrefixes: ["encoder."] });
      const info = file.tensors.get("shared_tail")!;
      lengths.length = 0;
      const read = () => readSafetensorBytes(file, info);
      const outputs = await Promise.all([read(), read()]);
      for (const result of outputs) expect([...decodeSafetensorF32(result, info)]).toEqual([8, 9, 10, 11]);
      if (maxCachedStorageBytes) expect(lengths).toHaveLength(1);
      else expect(lengths).toEqual([30, 30, info.byteLength, info.byteLength]);
    }
  });

  it("rounds f32 to f16 to nearest-even with carry into the exponent", () => {
    const bits = (hex: number): number => new Float32Array(new Uint32Array([hex]).buffer)[0]!;
    expect(f32ToF16(bits(0x3ffff000))).toBe(0x4000); // mantissa overflow carries: 1.9998 -> 2.0
    expect(f32ToF16(bits(0x3f7ff000))).toBe(0x3c00); // 0.99994 -> 1.0
    expect(f32ToF16(bits(0x3f801000))).toBe(0x3c00); // tie rounds down to even
    expect(f32ToF16(bits(0x3f803000))).toBe(0x3c02); // tie rounds up to even
    expect(f32ToF16(bits(0x477ff000))).toBe(0x7c00); // above the largest f16 -> infinity
    expect(f32ToF16(bits(0x33000001))).toBe(0x0001); // just over half the smallest subnormal
    expect(f32ToF16(-1.5)).toBe(0xbe00);
  });
});

describe("fold sampler", () => {
  it("builds the reference log-spaced schedule", () => {
    const t = logTimesteps(200);
    expect(t.length).toBe(201);
    expect(t[0]).toBeCloseTo(1e-4, 6);
    expect(t[200]).toBe(1);
    for (let i = 1; i <= 200; i++) expect(t[i]!).toBeGreaterThan(t[i - 1]!);
    // Log spacing: early steps are much larger than late ones
    expect(t[1]! - t[0]!).toBeGreaterThan(20 * (t[200]! - t[199]!));
  });

  it("matches the Euler-Maruyama update and caps the gain", () => {
    const y = new Float32Array([1, -2, 0.5]);
    const v = new Float32Array([0.3, 0.1, -0.4]);
    const eps = new Float32Array([1, 0, -1]);
    const [t, tNext, tau] = [0.2, 0.3, 0.01];
    const w = (1 - t) / (t + 0.01);
    const out = emStep(y, v, eps, t, tNext, tau);
    for (let i = 0; i < 3; i++) {
      const score = (t * v[i]! - y[i]!) / (1 - t);
      const want = y[i]! + (v[i]! + w * score) * 0.1 + Math.sqrt(2 * 0.1 * w * tau) * eps[i]!;
      expect(out[i]!).toBeCloseTo(want, 5);
    }
    expect(diffusionCoefficient(0.995)).toBe(0);

    // First step of a coarse schedule: w * dt is ~20, the reference update overshoots, the cap contracts
    const coarse = logTimesteps(20);
    const y0 = new Float32Array([1, 1, 1]);
    const zero = new Float32Array(3);
    const ref = emStep(y0, zero, null, coarse[0]!, coarse[1]!, tau);
    const capped = emStep(y0, zero, null, coarse[0]!, coarse[1]!, tau, 1);
    expect(Math.abs(ref[0]!)).toBeGreaterThan(5);
    expect(Math.abs(capped[0]!)).toBeLessThan(1e-3);

    const x1 = predictX1(y, v, 0.25);
    expect(x1[0]!).toBeCloseTo(1 + 0.75 * 0.3, 6);
  });

  it("centers on real atoms only and produces reproducible unit-variance noise", () => {
    const y = new Float32Array([1, 2, 3, 3, 4, 5, 100, 100, 100]);
    centerCoords(y, new Float32Array([1, 1, 0]));
    expect(Array.from(y.subarray(0, 6))).toEqual([-1, -1, -1, 1, 1, 1]);
    expect(y[6]).toBe(98);

    const a = gaussianSource(7)(30000);
    const b = gaussianSource(7)(30000);
    expect(maxAbsDiff(a, b)).toBe(0);
    let mean = 0;
    let sq = 0;
    for (const v of a) {
      mean += v;
      sq += v * v;
    }
    expect(Math.abs(mean / a.length)).toBeLessThan(0.02);
    expect(sq / a.length).toBeGreaterThan(0.95);
    expect(sq / a.length).toBeLessThan(1.05);

    const emb = timestepEmbedding(0.5, 256);
    expect(emb[0]!).toBeCloseTo(Math.cos(0.5), 6);
    expect(emb[128]!).toBeCloseTo(Math.sin(0.5), 6);
  });
});

describe("fold features", () => {
  it("cleans FASTA input and rejects unknown residues", () => {
    expect(cleanSequence(">sp|P0CG47\nmqif vkt\nLTG").sequence).toBe("MQIFVKTLTG");
    expect(cleanSequence("ACDXZ").invalid).toEqual(["X", "Z"]);
    expect(() => buildFoldFeatures("ACB", table)).toThrow(/unsupported residue/);
  });

  it("pads atoms to the 32-atom query window with all-zero pad features", () => {
    const f = buildFoldFeatures("GAW", table);
    expect(f.M).toBe(3);
    expect(f.nAtoms).toBe(4 + 5 + 14);
    expect(f.N).toBe(32);
    expect(Array.from(f.residueAtomRange)).toEqual([0, 4, 4, 5, 9, 14]);
    expect(f.atomNames[f.caIndex[1]!]).toBe("CA");
    expect(f.atomToToken[22]).toBe(2);
    expect(f.atomToToken[23]).toBe(0); // pad atom
    expect(f.atomPadMask[23]).toBe(0);

    const feat = buildAtomFeatureMatrix(f);
    expect(feat.length).toBe(32 * ATOM_FEAT_DIM);
    // Real atom: exactly one element and four name one-hots, pad mask 1
    const row = (n: number) => feat.subarray(n * ATOM_FEAT_DIM, (n + 1) * ATOM_FEAT_DIM);
    const tail = row(0).subarray(FOURIER_DIM + 41 + 769);
    expect(tail[1]).toBe(1);
    let ones = 0;
    for (let i = 2; i < tail.length; i++) ones += tail[i]!;
    expect(ones).toBe(5);
    // Pad atom: cos(0) = 1 in both position encodings, everything else 0
    const pad = row(31);
    let padSum = 0;
    for (const v of pad) padSum += v;
    expect(padSum).toBe(3 * 128 + 384);

    const rope = buildAxialRopeTable(atomRopePositions(f), f.N);
    expect(rope.length).toBe(32 * 64);
    expect(rope[31 * 64]).toBe(1); // pad atom: angle 0
    expect(rope[31 * 64 + 32]).toBe(0);

    const freqs = fourierFreqBands();
    expect(freqs[0]).toBe(1);
    expect(freqs[127]).toBe(4096);

    const pdb = toPdb(f, new Float32Array(f.nAtoms * 3), table);
    expect(pdb.split("\n").length).toBe(f.nAtoms + 1);
    expect(pdb).toContain("TRP A   3");
  });
});

describe("structure metrics", () => {
  it("recovers a rigid transform and scores it as identical", () => {
    const n = 60;
    const ref = new Float32Array(n * 3);
    // A helix-like trace
    for (let i = 0; i < n; i++) {
      ref[i * 3] = 2.3 * Math.cos(i * 1.745);
      ref[i * 3 + 1] = 2.3 * Math.sin(i * 1.745);
      ref[i * 3 + 2] = 1.5 * i + 3 * Math.sin(i * 0.2);
    }
    const [a, b] = [0.7, -1.1];
    const moved = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      const [x, y, z] = [ref[i * 3]!, ref[i * 3 + 1]!, ref[i * 3 + 2]!];
      const x1 = Math.cos(a) * x - Math.sin(a) * y;
      const y1 = Math.sin(a) * x + Math.cos(a) * y;
      moved[i * 3] = x1 + 5;
      moved[i * 3 + 1] = Math.cos(b) * y1 - Math.sin(b) * z - 3;
      moved[i * 3 + 2] = Math.sin(b) * y1 + Math.cos(b) * z + 11;
    }
    const sp = superpose(moved, ref, n);
    expect(sp.rmsd).toBeLessThan(1e-4);
    expect(maxAbsDiff(applySuperposition(moved, n, sp), ref)).toBeLessThan(1e-3);

    const same = scoreStructure(moved, ref, n);
    expect(same.tm).toBeGreaterThan(0.999);
    expect(same.rmsd).toBeLessThan(1e-4);

    // A mirror image cannot be superposed by a proper rotation
    const mirror = ref.map((v, i) => (i % 3 === 0 ? -v : v));
    expect(scoreStructure(mirror, ref, n).rmsd).toBeGreaterThan(0.5);

    const noise = rand(n * 3, 3).map((v) => v * 20);
    expect(scoreStructure(noise, ref, n).tm).toBeLessThan(0.3);

    expect(radiusOfGyration(ref, n)).toBeGreaterThan(10);
    const straight = new Float32Array(15);
    for (let i = 0; i < 5; i++) straight[i * 3] = 3.8 * i;
    const bond = caBondStats(straight, 5);
    expect(bond.mean).toBeCloseTo(3.8, 5);
    expect(bond.maxDeviation).toBeLessThan(1e-5);
  });
});

describe("fold WebGPU kernels", () => {
  let ctx: RuntimeContext;
  const bufs: ManagedBuffer[] = [];
  const up = (data: Float32Array | Uint32Array): ManagedBuffer => {
    const b = ctx.bufferPool.acquire(Math.max(4, data.byteLength));
    ctx.bufferPool.upload(b, data);
    bufs.push(b);
    return b;
  };
  const out = (floats: number): ManagedBuffer => {
    const b = ctx.bufferPool.acquire(floats * 4);
    bufs.push(b);
    return b;
  };
  const packW = (w: Float32Array, n: number, k: number): Uint32Array =>
    packLinearF16U32(new Uint8Array(w.buffer), { name: "w", dtype: "F32", shape: [n, k], dataOffset: 0, byteLength: w.byteLength });
  const asF16 = (w: Float32Array): Float32Array => w.map((v) => f16ToF32(f32ToF16(v)));

  beforeAll(async () => {
    ctx = await initWebGPU({ enableTimestamps: false });
  });

  afterAll(() => {
    for (const b of bufs) ctx.bufferPool.release(b);
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
    ctx.destroy();
  });

  it("plans GEMM tiles from the measured rules", () => {
    // 76 rows: one 80-row tile instead of two 64-row tiles; deep-and-narrow product splits K
    expect(planLinear(76, 2048, 768)).toEqual({ rowThreads: 10, kSplit: 8, workgroups: [6, 1, 8] });
    // Already wide: plain GEMM on the default tile
    expect(planLinear(608, 768, 768)).toEqual({ rowThreads: 8, kSplit: 1, workgroups: [6, 10, 1] });
    // Small padding saving (240 vs 256 rows) is not worth a non-default tile
    expect(planLinear(214, 768, 4096).rowThreads).toBe(8);
    // Never slices K below 64
    expect(planLinear(1, 64, 128).kSplit).toBe(1);
  });

  it("split-K GEMM + reduce equals the plain GEMM for every epilogue, on every row tile", async () => {
    const [M, K, N] = [21, 200, 70];
    const x = rand(M * K, 1);
    const w = rand(N * K, 2).map((v) => v * 0.5);
    const wq = asF16(w);
    const bias = rand(N, 3);
    const table = rand(3 * 2 * N, 4); // 3 steps x modDim 2N
    const base = rand(M * N, 5);
    const ref = new Float32Array(M * N);
    for (let m = 0; m < M; m++) {
      for (let n = 0; n < N; n++) {
        let acc = 0;
        for (let k = 0; k < K; k++) acc += x[m * K + k]! * wq[n * K + k]!;
        ref[m * N + n] = acc + bias[n]!;
      }
    }
    const xb = up(x);
    const wb = up(packW(w, N, K));
    const bb = up(bias);
    const tb = up(table);
    const step = up(new Uint32Array([2]));
    const gate = { modDim: 2 * N, offset: N };

    for (const rowThreads of [8, 10, 4]) {
      const wgY = Math.ceil(M / (8 * rowThreads));
      // plain, bias + SiLU
      const o1 = out(M * N);
      const plain = compileF16LinearIR(M, K, N, true, "silu", undefined, 1, rowThreads);
      // split-K (3 slices would not divide evenly: use 2 -> slices of 112 and 88)
      const part = out(2 * M * N);
      const o2 = out(M * N);
      const split = compileF16LinearIR(M, K, N, false, "none", undefined, 2, rowThreads);
      const red = compileLinearSplitReduceIR(M, N, 2, true, "silu");
      // gated residual, plain vs split
      const o3 = up(base);
      const o4 = up(base);
      const gPlain = compileF16LinearIR(M, K, N, true, "add_residual_gated", gate, 1, rowThreads);
      const gRed = compileLinearSplitReduceIR(M, N, 2, true, "add_residual_gated", gate);
      await ctx.executor.runBatch([
        { key: plain.wgsl, wgsl: plain.wgsl, buffers: [o1, xb, wb, bb], workgroups: [1, wgY, 1] },
        { key: split.wgsl, wgsl: split.wgsl, buffers: [part, xb, wb], workgroups: [1, wgY, 2] },
        { key: red.wgsl, wgsl: red.wgsl, buffers: [o2, part, bb], workgroups: grid1DWrap(M * N) },
        { key: gPlain.wgsl, wgsl: gPlain.wgsl, buffers: [o3, xb, wb, bb, tb, step], workgroups: [1, wgY, 1] },
        { key: gRed.wgsl, wgsl: gRed.wgsl, buffers: [o4, part, bb, tb, step], workgroups: grid1DWrap(M * N) },
      ]);
      const g1 = await ctx.bufferPool.readFloat32(o1, M * N);
      const g2 = await ctx.bufferPool.readFloat32(o2, M * N);
      const g3 = await ctx.bufferPool.readFloat32(o3, M * N);
      const g4 = await ctx.bufferPool.readFloat32(o4, M * N);
      expect(maxAbsDiff(g1, ref.map(silu)), `plain t${rowThreads}`).toBeLessThan(2e-4);
      expect(maxAbsDiff(g2, ref.map(silu)), `split t${rowThreads}`).toBeLessThan(2e-4);
      const gatedRef = ref.map((v, i) => base[i]! + table[2 * 2 * N + N + (i % N)]! * v);
      expect(maxAbsDiff(g3, gatedRef), `gated t${rowThreads}`).toBeLessThan(2e-4);
      expect(maxAbsDiff(g4, gatedRef), `gated split t${rowThreads}`).toBeLessThan(2e-4);
    }

    // Runtime row count: same results with M read from a dims buffer (plain, split + reduce, gated)
    {
      const dyn = { dim: 2 };
      const dims = up(new Uint32Array([2, 999, M])); // [step, unused, rows]: gated kernels read rows from the step buffer
      const o1 = out(M * N);
      const part = out(2 * M * N);
      const o2 = out(M * N);
      const o3 = up(base);
      const plain = compileF16LinearIR(dyn, K, N, true, "silu");
      const split = compileF16LinearIR(dyn, K, N, false, "none", undefined, 2);
      const red = compileLinearSplitReduceIR(dyn, N, 2, true, "silu");
      const gRed = compileLinearSplitReduceIR(dyn, N, 2, true, "add_residual_gated", gate);
      for (const k of [plain, split, red, gRed]) expect(k.wgsl).not.toContain(`${M}u`);
      await ctx.executor.runBatch([
        { key: plain.wgsl, wgsl: plain.wgsl, buffers: [o1, xb, wb, bb, dims], workgroups: [1, 1, 1] },
        { key: split.wgsl, wgsl: split.wgsl, buffers: [part, xb, wb, dims], workgroups: [1, 1, 2] },
        { key: red.wgsl, wgsl: red.wgsl, buffers: [o2, part, bb, dims], workgroups: grid1DWrap(M * N) },
        { key: gRed.wgsl, wgsl: gRed.wgsl, buffers: [o3, part, bb, tb, dims], workgroups: grid1DWrap(M * N) },
      ]);
      expect(maxAbsDiff(await ctx.bufferPool.readFloat32(o1, M * N), ref.map(silu)), "dynamic plain").toBeLessThan(2e-4);
      expect(maxAbsDiff(await ctx.bufferPool.readFloat32(o2, M * N), ref.map(silu)), "dynamic split").toBeLessThan(2e-4);
      const gatedRef = ref.map((v, i) => base[i]! + table[2 * 2 * N + N + (i % N)]! * v);
      expect(maxAbsDiff(await ctx.bufferPool.readFloat32(o3, M * N), gatedRef), "dynamic gated").toBeLessThan(2e-4);
    }

    // Tiled weight layout: same numbers from the directly-read, pre-arranged weight buffer
    {
      const wTiled = up(packLinearTiledF16U32(Uint16Array.from(w, f32ToF16), N, K));
      const dims = up(new Uint32Array([0, 0, M]));
      for (const rowThreads of [8, 10, 4]) {
        const wgY = Math.ceil(M / (8 * rowThreads));
        const o1 = out(M * N);
        const part = out(2 * M * N);
        const o2 = out(M * N);
        const plain = compileF16LinearIR(M, K, N, true, "silu", undefined, 1, rowThreads, "tiled");
        const split = compileF16LinearIR({ dim: 2 }, K, N, false, "none", undefined, 2, rowThreads, "tiled");
        const red = compileLinearSplitReduceIR(M, N, 2, true, "silu");
        expect(plain.wgsl).not.toContain("tileB");
        await ctx.executor.runBatch([
          { key: plain.wgsl, wgsl: plain.wgsl, buffers: [o1, xb, wTiled, bb], workgroups: [1, wgY, 1] },
          { key: split.wgsl, wgsl: split.wgsl, buffers: [part, xb, wTiled, dims], workgroups: [1, wgY, 2] },
          { key: red.wgsl, wgsl: red.wgsl, buffers: [o2, part, bb], workgroups: grid1DWrap(M * N) },
        ]);
        expect(maxAbsDiff(await ctx.bufferPool.readFloat32(o1, M * N), ref.map(silu)), `tiled t${rowThreads}`).toBeLessThan(2e-4);
        expect(maxAbsDiff(await ctx.bufferPool.readFloat32(o2, M * N), ref.map(silu)), `tiled split t${rowThreads}`).toBeLessThan(2e-4);
      }
    }

    // erf-GELU epilogue (ESM2 feed-forward)
    const o5 = out(M * N);
    const ge = compileF16LinearIR(M, K, N, true, "gelu_erf");
    await ctx.executor.runBatch([{ key: ge.wgsl, wgsl: ge.wgsl, buffers: [o5, xb, wb, bb], workgroups: [1, 1, 1] }]);
    const erf = (v: number): number => {
      // high-precision series / continued fraction is overkill here: use the same A&S form in f64
      const z = Math.abs(v);
      const t = 1 / (1 + 0.3275911 * z);
      const poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
      const e = 1 - poly * Math.exp(-z * z);
      return v < 0 ? -e : e;
    };
    const g5 = await ctx.bufferPool.readFloat32(o5, M * N);
    expect(maxAbsDiff(g5, ref.map((v) => 0.5 * v * (1 + erf(v / Math.SQRT2))))).toBeLessThan(2e-4);
    // and the approximation itself is the exact GELU to ~1e-6: gelu(1) = 0.8413447...
    expect(0.5 * (1 + erf(1 / Math.SQRT2))).toBeCloseTo(0.8413447, 6);
  });

  it("adaLN, SwiGLU, Fourier features and atom <-> residue pooling match CPU references", async () => {
    // adaLN: LN(x) * (1 + scale) + shift from table row 1
    const [M, C] = [5, 48];
    const x = rand(M * C, 11);
    const mod = rand(2 * 6 * C, 12);
    const o = out(M * C);
    const ada = compileAdaLayerNormIR(M, C, 6 * C, 3 * C, 4 * C);
    const xb = up(x);
    await ctx.executor.runBatch([
      { key: ada.wgsl, wgsl: ada.wgsl, buffers: [o, xb, up(mod), up(new Uint32Array([1]))], workgroups: [M, 1, 1] },
    ]);
    const got = await ctx.bufferPool.readFloat32(o, M * C);
    const want = new Float32Array(M * C);
    for (let m = 0; m < M; m++) {
      let mean = 0;
      for (let c = 0; c < C; c++) mean += x[m * C + c]!;
      mean /= C;
      let varc = 0;
      for (let c = 0; c < C; c++) varc += (x[m * C + c]! - mean) ** 2;
      varc /= C;
      for (let c = 0; c < C; c++) {
        const n = (x[m * C + c]! - mean) / Math.sqrt(varc + 1e-6);
        want[m * C + c] = n * (1 + mod[6 * C + 4 * C + c]!) + mod[6 * C + 3 * C + c]!;
      }
    }
    expect(maxAbsDiff(got, want)).toBeLessThan(2e-5);

    // SwiGLU over a stacked [M, 2D] projection
    const D = 24;
    const h = rand(M * 2 * D, 13).map((v) => v * 4);
    const os = out(M * D);
    const sw = compileSwiGluIR(M, D);
    await ctx.executor.runBatch([{ key: sw.wgsl, wgsl: sw.wgsl, buffers: [os, up(h)], workgroups: grid1DWrap(M * D) }]);
    const gs = await ctx.bufferPool.readFloat32(os, M * D);
    for (let m = 0; m < M; m++) {
      for (let d = 0; d < D; d++) {
        expect(Math.abs(gs[m * D + d]! - silu(h[m * 2 * D + d]!) * h[m * 2 * D + D + d]!)).toBeLessThan(2e-5);
      }
    }

    // Fourier features (low bands exactly; top bands within the f32 phase error of sin(4096 x))
    const N = 6;
    const pos = rand(N * 3, 14);
    const freqs = fourierFreqBands();
    const of = out(N * FOURIER_DIM);
    const fo = compileFourierIR(N);
    await ctx.executor.runBatch([{ key: fo.wgsl, wgsl: fo.wgsl, buffers: [of, up(pos), up(freqs)], workgroups: grid1DWrap(N * 384) }]);
    const gf = await ctx.bufferPool.readFloat32(of, N * FOURIER_DIM);
    for (let n = 0; n < N; n++) {
      for (let d = 0; d < 3; d++) {
        expect(gf[n * FOURIER_DIM + d]).toBe(pos[n * 3 + d]);
        for (let k = 0; k < 128; k++) {
          const arg = Math.fround(pos[n * 3 + d]! * freqs[k]!);
          const tol = k < 64 ? 2e-5 : 4e-3;
          expect(Math.abs(gf[n * FOURIER_DIM + 3 + d * 128 + k]! - Math.sin(arg))).toBeLessThan(tol);
          expect(Math.abs(gf[n * FOURIER_DIM + 3 + 384 + d * 128 + k]! - Math.cos(arg))).toBeLessThan(tol);
        }
      }
    }

    // Group mean (residue 0 owns atoms 0..2, residue 1 owns atoms 3..4) and ungroup + skip
    const [nA, nR, Cg] = [6, 2, 8];
    const atoms = rand(nA * Cg, 15);
    const og = out(nR * Cg);
    const gm = compileAtomGroupMeanIR(nR, Cg);
    const ab = up(atoms);
    await ctx.executor.runBatch([
      { key: gm.wgsl, wgsl: gm.wgsl, buffers: [og, ab, up(new Uint32Array([0, 3, 3, 2]))], workgroups: grid1DWrap(nR * Cg) },
    ]);
    const gg = await ctx.bufferPool.readFloat32(og, nR * Cg);
    for (let c = 0; c < Cg; c++) {
      expect(gg[c]!).toBeCloseTo((atoms[c]! + atoms[Cg + c]! + atoms[2 * Cg + c]!) / (3 + 1e-6), 5);
      expect(gg[Cg + c]!).toBeCloseTo((atoms[3 * Cg + c]! + atoms[4 * Cg + c]!) / (2 + 1e-6), 5);
    }
    const tokens = rand(nR * Cg, 16);
    const ou = out(nA * Cg);
    const un = compileUngroupAddIR(nA, Cg);
    await ctx.executor.runBatch([
      {
        key: un.wgsl,
        wgsl: un.wgsl,
        buffers: [ou, up(tokens), ab, up(new Uint32Array([0, 0, 0, 1, 1, 0xffffffff]))],
        workgroups: grid1DWrap(nA * Cg),
      },
    ]);
    const gu = await ctx.bufferPool.readFloat32(ou, nA * Cg);
    for (let c = 0; c < Cg; c++) {
      expect(gu[c]!).toBeCloseTo(tokens[c]! + atoms[c]!, 6);
      expect(gu[4 * Cg + c]!).toBeCloseTo(tokens[Cg + c]! + atoms[4 * Cg + c]!, 6);
      expect(gu[5 * Cg + c]!).toBeCloseTo(atoms[5 * Cg + c]!, 6); // pad atom gets no token
    }
  });

  it("axial RoPE + QK-norm, windowed atom attention and attention probabilities match CPU references", async () => {
    const [N, H] = [72, 2];
    const C = H * 64;
    const qkv = rand(N * 3 * C, 21);
    const pos4 = rand(N * 4, 22).map((v) => v * 6);
    const rope = buildAxialRopeTable(pos4, N);
    const qScale = rand(64, 23).map((v) => 1 + 0.3 * v);
    const kScale = rand(64, 24).map((v) => 1 + 0.3 * v);

    // CPU reference for q, k, v
    const q = new Float32Array(N * C);
    const k = new Float32Array(N * C);
    const v = new Float32Array(N * C);
    for (let n = 0; n < N; n++) {
      for (let h = 0; h < H; h++) {
        for (const [dst, off, scale] of [[q, 0, qScale], [k, C, kScale]] as const) {
          const tmp = new Float64Array(64);
          let ss = 0;
          for (let p = 0; p < 32; p++) {
            const a = qkv[n * 3 * C + off + h * 64 + 2 * p]!;
            const b = qkv[n * 3 * C + off + h * 64 + 2 * p + 1]!;
            const c = rope[n * 64 + p]!;
            const s = rope[n * 64 + 32 + p]!;
            tmp[2 * p] = a * c - b * s;
            tmp[2 * p + 1] = a * s + b * c;
            ss += tmp[2 * p]! ** 2 + tmp[2 * p + 1]! ** 2;
          }
          const inv = 1 / (Math.sqrt(ss) / 8 + 1e-8);
          for (let d = 0; d < 64; d++) dst[n * C + h * 64 + d] = tmp[d]! * inv * scale[d]!;
        }
        for (let d = 0; d < 64; d++) v[n * C + h * 64 + d] = qkv[n * 3 * C + 2 * C + h * 64 + d]!;
      }
    }
    const qb = out(N * C);
    const kb = out(N * C);
    const vb = out(N * C);
    const rq = compileRopeQkNormIR(N, H);
    await ctx.executor.runBatch([
      { key: rq.wgsl, wgsl: rq.wgsl, buffers: [qb, kb, vb, up(qkv), up(rope), up(Float32Array.of(...qScale, ...kScale))], workgroups: grid1DWrap(N * H, 64) },
    ]);
    expect(maxAbsDiff(await ctx.bufferPool.readFloat32(qb, N * C), q)).toBeLessThan(2e-5);
    expect(maxAbsDiff(await ctx.bufferPool.readFloat32(kb, N * C), k)).toBeLessThan(2e-5);
    expect(maxAbsDiff(await ctx.bufferPool.readFloat32(vb, N * C), v)).toBeLessThan(1e-7);

    // Windowed attention: 32-query blocks, block b sees keys [32b - 48, 32b + 80)
    const attnRef = (window: boolean): { out: Float32Array; probs: Float32Array } => {
      const o = new Float32Array(N * C);
      const probs = new Float32Array(H * N * N);
      for (let h = 0; h < H; h++) {
        for (let i = 0; i < N; i++) {
          const blk = Math.floor(i / 32);
          const lo = window ? Math.max(0, 32 * blk - 48) : 0;
          const hi = window ? Math.min(N, 32 * blk + 80) : N;
          const sc = new Float64Array(N).fill(-Infinity);
          let mx = -Infinity;
          for (let j = lo; j < hi; j++) {
            let dot = 0;
            for (let d = 0; d < 64; d++) dot += q[i * C + h * 64 + d]! * k[j * C + h * 64 + d]!;
            sc[j] = dot / 8;
            mx = Math.max(mx, sc[j]!);
          }
          let sum = 0;
          for (let j = lo; j < hi; j++) sum += Math.exp(sc[j]! - mx);
          for (let j = lo; j < hi; j++) {
            const p = Math.exp(sc[j]! - mx) / sum;
            probs[(h * N + i) * N + j] = p;
            for (let d = 0; d < 64; d++) o[i * C + h * 64 + d] = o[i * C + h * 64 + d]! + p * v[j * C + h * 64 + d]!;
          }
        }
      }
      return { out: o, probs };
    };
    const local = attnRef(true);
    const full = attnRef(false);
    // Runtime row counts: the same pipelines must give the same answers with rows read from `dims`
    const dims = up(new Uint32Array([0, N]));
    const paths = ctx.hasSubgroups ? [true, false] : [false];
    for (const sg of paths) {
      const wg: [number, number, number] = sg ? [Math.ceil(N / 4), H, 1] : [Math.ceil(N / 64), H, 1];
      for (const [window, want, name] of [[{ nQ: 32, nK: 128 }, local.out, "local"], [null, full.out, "global"]] as const) {
        const o1 = out(N * C);
        const o2 = out(N * C);
        const baked = compileSelfAttnIR(N, H, window, sg);
        const dyn = compileSelfAttnIR({ dim: 1 }, H, window, sg);
        expect(dyn.wgsl).not.toContain(`${N}u`);
        await ctx.executor.runBatch([
          { key: baked.wgsl, wgsl: baked.wgsl, buffers: [o1, qb, kb, vb], workgroups: wg },
          { key: dyn.wgsl, wgsl: dyn.wgsl, buffers: [o2, qb, kb, vb, dims], workgroups: wg },
        ]);
        expect(maxAbsDiff(await ctx.bufferPool.readFloat32(o1, N * C), want), `${name} attn subgroups=${sg}`).toBeLessThan(3e-5);
        expect(maxAbsDiff(await ctx.bufferPool.readFloat32(o2, N * C), want), `${name} attn dynamic subgroups=${sg}`).toBeLessThan(3e-5);
      }
    }
    // The window must actually exclude far keys: last block of 72 atoms cannot see atom 0
    expect(local.probs[(0 * N + 70) * N + 0]).toBe(0);
    expect(local.probs[(0 * N + 70) * N + 16]).toBeGreaterThan(0);

    // Full attention probabilities + head mean (internals viewer)
    const pb = out(H * N * N);
    const mb = out(N * N);
    const pr = compileAttnProbsIR(N, H);
    const hm = compileHeadMeanIR(N, H);
    await ctx.executor.runBatch([
      { key: pr.wgsl, wgsl: pr.wgsl, buffers: [pb, qb, kb], workgroups: [Math.ceil(N / 64), H, 1] },
      { key: hm.wgsl, wgsl: hm.wgsl, buffers: [mb, pb], workgroups: grid1DWrap(N * N) },
    ]);
    expect(maxAbsDiff(await ctx.bufferPool.readFloat32(pb, H * N * N), full.probs)).toBeLessThan(2e-5);
    const meanRef = new Float32Array(N * N);
    for (let i = 0; i < N * N; i++) meanRef[i] = (full.probs[i]! + full.probs[N * N + i]!) / 2;
    expect(maxAbsDiff(await ctx.bufferPool.readFloat32(mb, N * N), meanRef)).toBeLessThan(2e-5);
  });

  it("ESM2 rotary embedding and layer-mix accumulation match CPU references", async () => {
    const [T, H] = [9, 3];
    const C = H * 64;
    const q0 = rand(T * C, 31);
    const k0 = rand(T * C, 32);
    const rope = new Float32Array(T * 64);
    for (let t = 0; t < T; t++) {
      for (let j = 0; j < 32; j++) {
        const ang = t / Math.pow(10000, (2 * j) / 64);
        rope[t * 64 + j] = Math.cos(ang);
        rope[t * 64 + 32 + j] = Math.sin(ang);
      }
    }
    const qb = up(q0);
    const kb = up(k0);
    const er = compileEsmRopeIR(T, H);
    await ctx.executor.runBatch([{ key: er.wgsl, wgsl: er.wgsl, buffers: [qb, kb, up(rope)], workgroups: grid1DWrap(T * H * 32) }]);
    const gq = await ctx.bufferPool.readFloat32(qb, T * C);
    const gk = await ctx.bufferPool.readFloat32(kb, T * C);
    for (const [got, src] of [[gq, q0], [gk, k0]] as const) {
      for (let t = 0; t < T; t++) {
        for (let h = 0; h < H; h++) {
          for (let j = 0; j < 32; j++) {
            const b = t * C + h * 64 + j;
            const c = rope[t * 64 + j]!;
            const s = rope[t * 64 + 32 + j]!;
            // x * cos + rotate_half(x) * sin, rotate_half([x1, x2]) = [-x2, x1]
            expect(Math.abs(got[b]! - (src[b]! * c - src[b + 32]! * s))).toBeLessThan(2e-6);
            expect(Math.abs(got[b + 32]! - (src[b + 32]! * c + src[b]! * s))).toBeLessThan(2e-6);
          }
        }
      }
    }

    const total = 300;
    const acc0 = rand(total, 33);
    const xs = rand(total, 34);
    const accB = up(acc0);
    const ax = compileAxpyIR(total / 4, 4);
    await ctx.executor.runBatch([{ key: ax.wgsl, wgsl: ax.wgsl, buffers: [accB, up(xs), up(new Float32Array([0.25]))], workgroups: grid1DWrap(total) }]);
    const ga = await ctx.bufferPool.readFloat32(accB, total);
    expect(maxAbsDiff(ga, acc0.map((v, i) => v + 0.25 * xs[i]!))).toBeLessThan(1e-6);
  });
});
