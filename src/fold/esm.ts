/**
 * ESM2 protein language model (`esm2_t36_3B_UR50D`: 36 pre-LN transformer layers, dim 2560,
 * 40 heads, rotary positions) on WebGPU, f16-packed weights.
 *
 * SimpleFold conditions on a softmax-weighted mix of all 37 hidden states (embedding + 36
 * layers). The mix is accumulated on the GPU as each layer finishes, so only the final
 * `[L, 2560]` embedding is ever read back.
 */
import {
  compileF16LinearIR,
  compileLayerNormIR,
  compileLinearSplitReduceIR,
  type LinearAct,
  planLinear,
  type Rows,
} from "../diffusion/kernels.js";
import {
  decodeSafetensorF32,
  f16ViewOf,
  packLinearTiledF16U32,
  readSafetensorBytes,
} from "../diffusion/safetensors.js";
import type { CompiledKernelIR } from "../ir/kernelIr.js";
import type { GgufSource } from "../llm/gguf.js";
import type { ManagedBuffer } from "../runtime/bufferPool.js";
import type { RuntimeContext } from "../runtime/device.js";
import { type DispatchSpec, grid1DWrap } from "../runtime/executor.js";
import { parseWeightsFromSource } from "../runtime/torchCheckpoint.js";
import { compileAxpyIR, compileEsmRopeIR, compileSelfAttnIR } from "./kernels.js";

/** Token count is read on the GPU from `dims[1]`, so one set of pipelines serves every sequence length. */
const ROWS: Rows = { dim: 1 };

/** fair-esm ESM-1b / ESM2 alphabet order. */
const ESM_TOKENS = [
  "<cls>", "<pad>", "<eos>", "<unk>", "L", "A", "G", "V", "S", "E", "R", "T", "I", "D", "P", "K",
  "Q", "N", "F", "Y", "M", "H", "W", "C", "X", "B", "U", "Z", "O", ".", "-", "<null_1>", "<mask>",
];
const CLS = 0;
const EOS = 2;
/** `token_dropout` rescale with no masked tokens: (1 - 0.15 * 0.8). */
const TOKEN_DROPOUT_SCALE = 0.88;

interface GpuLinear {
  readonly w: ManagedBuffer;
  readonly b: ManagedBuffer;
  readonly inDim: number;
  readonly outDim: number;
}

interface GpuNorm {
  readonly w: ManagedBuffer;
  readonly b: ManagedBuffer;
}

interface EsmLayerW {
  readonly ln1: GpuNorm;
  readonly q: GpuLinear;
  readonly k: GpuLinear;
  readonly v: GpuLinear;
  readonly out: GpuLinear;
  readonly ln2: GpuNorm;
  readonly fc1: GpuLinear;
  readonly fc2: GpuLinear;
}

export interface EsmResult {
  /** `[L, dim]` softmax-weighted mix of all hidden states (BOS / EOS rows removed). */
  readonly combined: Float32Array;
  readonly tokens: number;
  readonly ms: number;
  readonly gpuMs: number | null;
}

export class EsmEngine {
  readonly dim: number;
  readonly heads: number;
  readonly numLayers: number;

  private readonly ctx: RuntimeContext;
  private readonly embed: Float32Array;
  private readonly layers: EsmLayerW[];
  private readonly finalLn: GpuNorm;
  private readonly ownedBufs: ManagedBuffer[];
  private _vramBytes: number;
  private readonly irCache = new Map<string, CompiledKernelIR>();

  private constructor(
    ctx: RuntimeContext,
    embed: Float32Array,
    dim: number,
    layers: EsmLayerW[],
    finalLn: GpuNorm,
    owned: ManagedBuffer[],
    vram: number,
  ) {
    this.ctx = ctx;
    this.embed = embed;
    this.dim = dim;
    this.heads = dim / 64;
    this.numLayers = layers.length;
    this.layers = layers;
    this.finalLn = finalLn;
    this.ownedBufs = owned;
    this._vramBytes = vram;
  }

  get vramBytes(): number {
    return this._vramBytes;
  }

  static async load(
    source: GgufSource,
    ctx: RuntimeContext,
    onProgress?: (pct: number, msg: string) => void,
  ): Promise<EsmEngine> {
    const owned: ManagedBuffer[] = [];
    let vram = 0;
    const allocUpload = (data: Float32Array | Uint32Array): ManagedBuffer => {
      const b = ctx.bufferPool.acquireExactStorage(Math.max(4, data.byteLength));
      ctx.bufferPool.upload(b, data);
      owned.push(b);
      vram += b.bucketBytes;
      return b;
    };
    try {
      const st = await parseWeightsFromSource(source, {
        stripPrefixes: ["encoder.sentence_encoder.", "encoder."],
        // The 16 views in one ESM2-3B transformer layer share a 150.06 MiB storage.
        maxCachedStorageBytes: 160 * 1024 * 1024,
      });
      const readF32 = async (key: string): Promise<Float32Array> => {
        const info = st.tensors.get(key);
        if (!info) throw new Error(`[EsmEngine] missing tensor: ${key}`);
        return decodeSafetensorF32(await readSafetensorBytes(st, info), info);
      };
      const loadLinear = async (prefix: string): Promise<GpuLinear> => {
        const info = st.tensors.get(`${prefix}.weight`);
        if (!info) throw new Error(`[EsmEngine] missing tensor: ${prefix}.weight`);
        // Rearranged in memory into the tiled layout the GEMM reads directly (the file is untouched)
        const [outDim, inDim] = [info.shape[0]!, info.shape[1]!];
        const w = allocUpload(packLinearTiledF16U32(f16ViewOf(await readSafetensorBytes(st, info), info), outDim, inDim));
        return { w, b: allocUpload(await readF32(`${prefix}.bias`)), outDim, inDim };
      };
      const loadNorm = async (prefix: string): Promise<GpuNorm> => ({
        w: allocUpload(await readF32(`${prefix}.weight`)),
        b: allocUpload(await readF32(`${prefix}.bias`)),
      });

      const embed = await readF32("embed_tokens.weight");
      // Both tensors share a ZIP storage with the embedding table.
      const finalLn = await loadNorm("emb_layer_norm_after");
      const dim = st.tensors.get("embed_tokens.weight")!.shape[1]!;
      let depth = 0;
      while (st.tensors.has(`layers.${depth}.fc1.weight`)) depth++;
      const layers: EsmLayerW[] = [];
      for (let i = 0; i < depth; i++) {
        onProgress?.((i / depth) * 100, `STREAMING ESM2 LAYER ${i + 1}/${depth} (${(vram / 1073741824).toFixed(2)} GiB)...`);
        const p = `layers.${i}`;
        // A layer's eight tensors are fetched concurrently (one layer, ~157 MB, in flight at a time)
        const [ln1, q, k, v, out, ln2, fc1, fc2] = await Promise.all([
          loadNorm(`${p}.self_attn_layer_norm`),
          loadLinear(`${p}.self_attn.q_proj`),
          loadLinear(`${p}.self_attn.k_proj`),
          loadLinear(`${p}.self_attn.v_proj`),
          loadLinear(`${p}.self_attn.out_proj`),
          loadNorm(`${p}.final_layer_norm`),
          loadLinear(`${p}.fc1`),
          loadLinear(`${p}.fc2`),
        ]);
        layers.push({ ln1, q, k, v, out, ln2, fc1, fc2 });
        // Let queued uploads drain so JS never holds more than one layer of weights.
        await ctx.device.queue.onSubmittedWorkDone();
      }
      onProgress?.(100, "ESM2 READY");
      return new EsmEngine(ctx, embed, dim, layers, finalLn, owned, vram);
    } catch (err) {
      for (const b of owned) ctx.bufferPool.release(b);
      throw err;
    }
  }

  private ir(key: string, make: () => CompiledKernelIR): CompiledKernelIR {
    let ir = this.irCache.get(key);
    if (!ir) {
      ir = make();
      this.irCache.set(key, ir);
    }
    return ir;
  }

  /**
   * Embed one protein sequence. `layerWeights` (length `numLayers + 1`) are the mixing weights
   * over [embedding, layer 1, ..., layer N]; the last layer is taken after the final LayerNorm.
   */
  async embedSequence(
    sequence: string,
    layerWeights: Float32Array,
    opts: { profileGpu?: boolean } = {},
  ): Promise<EsmResult> {
    if (layerWeights.length !== this.numLayers + 1) {
      throw new Error(`[EsmEngine] expected ${this.numLayers + 1} layer weights, got ${layerWeights.length}`);
    }
    const t0 = performance.now();
    const D = this.dim;
    const H = this.heads;
    const L = sequence.length;
    const T = L + 2;
    const pool = this.ctx.bufferPool;
    const sg = this.ctx.hasSubgroups;
    const temps: ManagedBuffer[] = [];
    const tmp = (floats: number): ManagedBuffer => {
      const b = pool.acquire(floats * 4);
      temps.push(b);
      return b;
    };

    try {
      // Token embedding (CPU gather; 33-row table)
      const ids = [CLS];
      for (const aa of sequence) {
        const id = ESM_TOKENS.indexOf(aa);
        if (id < 4) throw new Error(`[EsmEngine] unsupported residue '${aa}'`);
        ids.push(id);
      }
      ids.push(EOS);
      const x0 = new Float32Array(T * D);
      for (let t = 0; t < T; t++) {
        const src = ids[t]! * D;
        for (let d = 0; d < D; d++) x0[t * D + d] = this.embed[src + d]! * TOKEN_DROPOUT_SCALE;
      }
      const rope = new Float32Array(T * 64);
      for (let j = 0; j < 32; j++) {
        const invFreq = Math.fround(1 / Math.fround(Math.pow(10000, Math.fround((2 * j) / 64))));
        for (let t = 0; t < T; t++) {
          const ang = Math.fround(t * invFreq);
          rope[t * 64 + j] = Math.cos(ang);
          rope[t * 64 + 32 + j] = Math.sin(ang);
        }
      }

      const x = tmp(T * D);
      const h = tmp(T * D);
      const q = tmp(T * D);
      const k = tmp(T * D);
      const v = tmp(T * D);
      const a = tmp(T * D);
      const m = tmp(T * 4 * D);
      const acc = tmp(T * D);
      const ropeBuf = tmp(T * 64);
      const wBufs = Array.from(layerWeights, (w) => {
        const b = tmp(1);
        pool.upload(b, new Float32Array([w]));
        return b;
      });
      const dims = tmp(2);
      pool.upload(dims, new Uint32Array([0, T]));
      pool.upload(x, x0);
      pool.upload(acc, new Float32Array(T * D));
      pool.upload(ropeBuf, rope);

      const d: DispatchSpec[] = [];
      // One scratch buffer per size for split-K partial sums (consumed immediately by the reduce).
      const scratchBySize = new Map<number, ManagedBuffer>();
      const lin = (out: ManagedBuffer, inp: ManagedBuffer, w: GpuLinear, act: LinearAct, label: string) => {
        const plan = planLinear(T, w.inDim, w.outDim);
        if (plan.kSplit === 1) {
          const ir = this.ir(`lin_${w.inDim}_${w.outDim}_${act}_t${plan.rowThreads}`, () =>
            compileF16LinearIR(ROWS, w.inDim, w.outDim, true, act, undefined, 1, plan.rowThreads, "tiled"),
          );
          d.push({ key: ir.wgsl, wgsl: ir.wgsl, buffers: [out, inp, w.w, w.b, dims], workgroups: plan.workgroups, label });
          return;
        }
        const floats = plan.kSplit * T * w.outDim;
        let part = scratchBySize.get(floats);
        if (!part) {
          part = tmp(floats);
          scratchBySize.set(floats, part);
        }
        const ir = this.ir(`linsplit_${w.inDim}_${w.outDim}_k${plan.kSplit}_t${plan.rowThreads}`, () =>
          compileF16LinearIR(ROWS, w.inDim, w.outDim, false, "none", undefined, plan.kSplit, plan.rowThreads, "tiled"),
        );
        d.push({ key: ir.wgsl, wgsl: ir.wgsl, buffers: [part, inp, w.w, dims], workgroups: plan.workgroups, label });
        const red = this.ir(`linred_${w.outDim}_k${plan.kSplit}_${act}`, () =>
          compileLinearSplitReduceIR(ROWS, w.outDim, plan.kSplit, true, act),
        );
        d.push({ key: red.wgsl, wgsl: red.wgsl, buffers: [out, part, w.b, dims], workgroups: grid1DWrap(T * w.outDim), label: `${label}_reduce` });
      };
      const ln = (out: ManagedBuffer, inp: ManagedBuffer, n: GpuNorm) => {
        const ir = this.ir("ln", () => compileLayerNormIR(ROWS, D, 1e-5));
        d.push({ key: ir.wgsl, wgsl: ir.wgsl, buffers: [out, inp, n.w, n.b], workgroups: [T, 1, 1], label: "esm_ln" });
      };
      const axpy = (src: ManagedBuffer, wBuf: ManagedBuffer) => {
        const ir = this.ir("axpy", () => compileAxpyIR(ROWS, D));
        d.push({ key: ir.wgsl, wgsl: ir.wgsl, buffers: [acc, src, wBuf, dims], workgroups: grid1DWrap(T * D), label: "esm_layer_mix" });
      };
      const ropeWg = grid1DWrap(T * H * 32);
      const ropeIr = this.ir("rope", () => compileEsmRopeIR(ROWS, H));
      const attnWg: [number, number, number] = sg ? [Math.ceil(T / 4), H, 1] : [Math.ceil(T / 64), H, 1];
      const attnIr = this.ir(`attn_${sg}`, () => compileSelfAttnIR(ROWS, H, null, sg));

      axpy(x, wBufs[0]!);
      for (let i = 0; i < this.numLayers; i++) {
        const lw = this.layers[i]!;
        ln(h, x, lw.ln1);
        lin(q, h, lw.q, "none", "esm_q");
        lin(k, h, lw.k, "none", "esm_k");
        lin(v, h, lw.v, "none", "esm_v");
        d.push({ key: ropeIr.wgsl, wgsl: ropeIr.wgsl, buffers: [q, k, ropeBuf, dims], workgroups: ropeWg, label: "esm_rope" });
        d.push({ key: attnIr.wgsl, wgsl: attnIr.wgsl, buffers: [a, q, k, v, dims], workgroups: attnWg, label: "esm_attn" });
        lin(x, a, lw.out, "add_residual", "esm_attn_out");
        ln(h, x, lw.ln2);
        lin(m, h, lw.fc1, "gelu_erf", "esm_fc1");
        lin(x, m, lw.fc2, "add_residual", "esm_fc2");
        if (i < this.numLayers - 1) {
          axpy(x, wBufs[i + 1]!);
        } else {
          ln(h, x, this.finalLn);
          axpy(h, wBufs[i + 1]!);
        }
      }

      const res = await this.ctx.executor.runBatch(d, opts.profileGpu === true);
      const all = await pool.readFloat32(acc, T * D);
      return {
        combined: all.slice(D, (L + 1) * D),
        tokens: T,
        ms: performance.now() - t0,
        gpuMs: res.gpuTimeMs ?? null,
      };
    } finally {
      for (const b of temps) pool.release(b);
    }
  }

  dispose(): void {
    for (const b of this.ownedBufs) this.ctx.bufferPool.release(b);
    this.ownedBufs.length = 0;
    this._vramBytes = 0;
  }
}
