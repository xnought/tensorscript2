/**
 * TensorScript v2 WebGPU LLM & MoE Inference Engine.
 *
 * Runs:
 *   - IBM Granite-3.1-1B-A400M-Instruct (32-expert Top-8 MoE, 1.3B total / 400M active, Q4_0)
 *   - Qwen3-30B-A3B (128-expert Top-8 MoE Reasoning, 30.5B total / 3.3B active, Q4_0, <17.5 GB VRAM!)
 *   - Qwen3-0.6B (Dense 28-layer GQA + QK-RMSNorm, Q4_0)
 *
 * Key systems properties:
 * - Zero-copy streaming GGUF loader (`fromGgufSource`): streams 1 tensor at a time (<250 MB peak JS heap!).
 * - Compact f16-packed Q4 scales (`unpack2x16float` in WGSL): saves ~1.9 GB VRAM on 30B MoE!
 * - Entire token forward pass encoded in ONE `runBatch()` (1 compute pass when unprofiled).
 * - Zero intermediate GPU->CPU syncs; only 4 bytes (next token ID) read back per token.
 * - Pre-allocated static KV-cache and scratch buffers (0 per-token allocations, 0 leaks).
 * - Full hardware WebGPU timestamp-query stage breakdown when `profileGpu = true`.
 */
import type { ManagedBuffer } from "../runtime/bufferPool.js";
import type { RuntimeContext } from "../runtime/device.js";
import type { DispatchSpec, PreparedDispatch } from "../runtime/executor.js";
import {
  convertQ6KBytesToPackedQ4,
  createMemoryGgufSource,
  decodeTensorBytesAsF32,
  dequantQ4_0Row,
  dequantQ6KRow,
  type GgufFile,
  type GgufSource,
  type GgufTensorInfo,
  GgmlType,
  type PackedQ4Tensor,
  parseGgufFromSource,
  readTensorBytes,
  repackQ4Bytes,
} from "./gguf.js";
import {
  buildArgmaxWGSL,
  buildFullQkRmsNormWGSL,
  buildGqaDecodeWGSL,
  buildMoeRouterGemvWGSL,
  buildMoeTopKSoftmaxWGSL,
  buildQ4GateUpSwiGluWGSL,
  buildQ4GemvWGSL,
  buildQ4MoeDownWGSL,
  buildQ4MoeGateUpSwiGluWGSL,
  buildQkRopeKvWriteWGSL,
  buildRmsNormWGSL,
} from "./kernels.js";
import { type ChatMessage, GgufTokenizer } from "./tokenizer.js";

export interface LlmModelConfig {
  readonly arch: "granitemoe" | "olmoe" | "qwen3" | "qwen3moe";
  readonly name: string;
  readonly numLayers: number;
  readonly dim: number;
  readonly ffnDim: number;
  readonly nHeads: number;
  readonly nKvHeads: number;
  readonly headDim: number;
  readonly vocabSize: number;
  readonly maxSeq: number;
  readonly ropeFreqBase: number;
  readonly rmsEps: number;
  readonly embedScale: number;
  readonly attnScale: number;
  readonly residualScale: number;
  readonly logitScale: number;
  readonly hasQkNorm: boolean;
  readonly fullVectorQkNorm: boolean;
  readonly useNeoXRope: boolean;
  readonly renormTopK: boolean;
  readonly supportsThinking: boolean;
  readonly numExperts: number;
  readonly topK: number;
}

export interface LlmKernelEntry {
  readonly id: string;
  readonly name: string;
  readonly stage: "attnProj" | "attnKv" | "ffnMoe" | "lmHead";
  readonly dispatchesPerToken: number;
  readonly workgroups: [number, number, number];
  readonly wgsl: string;
}

export interface LlmTokenTrace {
  readonly tokenId: number;
  readonly text: string;
  readonly wallMs: number;
  readonly gpuMs: number | null;
  readonly activeExperts?: readonly number[];
  readonly stages?: {
    readonly attnProjMs: number;
    readonly attnKvMs: number;
    readonly ffnOrMoeMs: number;
    readonly lmHeadMs: number;
  };
  readonly kernelBreakdownMs?: Record<string, number>;
}

interface GpuQ4Matrix {
  readonly quants: ManagedBuffer;
  readonly scales: ManagedBuffer;
  readonly mins: ManagedBuffer | null;
  readonly isQ4_1: boolean;
}

interface LayerWeights {
  readonly attnNorm: ManagedBuffer;
  readonly ffnNorm: ManagedBuffer;
  readonly wqkv: GpuQ4Matrix;
  readonly wo: GpuQ4Matrix;
  readonly qNorm: ManagedBuffer | null;
  readonly kNorm: ManagedBuffer | null;
  // Dense FFN (Qwen3)
  readonly wGate: GpuQ4Matrix | null;
  readonly wUp: GpuQ4Matrix | null;
  readonly wDown: GpuQ4Matrix | null;
  // MoE FFN (GraniteMoE / Qwen3-MoE)
  readonly routerW: ManagedBuffer | null;
  readonly wGateExps: GpuQ4Matrix | null;
  readonly wUpExps: GpuQ4Matrix | null;
  readonly wDownExps: GpuQ4Matrix | null;
}

function gridForQ4Gemv(outDim: number): [number, number, number] {
  const wg = Math.ceil(outDim / 8);
  if (wg <= 4096) return [wg, 1, 1];
  return [4096, Math.ceil(wg / 4096), 1];
}

export class LlmEngine {
  readonly config: LlmModelConfig;
  readonly tokenizer: GgufTokenizer;
  private readonly ctx: RuntimeContext;
  private _vramBytes = 0;

  // Compact raw embedding bytes kept on CPU for O(1) row lookup (only 4–8 KB/token)
  private readonly embdBytes: Uint8Array;
  private readonly embdRowBytes: number;
  private readonly embdType: GgmlType;
  private readonly embdTmp: Float32Array;

  // GPU weights
  private readonly layers: LayerWeights[];
  private readonly outputNorm: ManagedBuffer;
  private readonly lmHead: GpuQ4Matrix;
  private readonly allOwnedBufs: ManagedBuffer[];

  // Static KV cache & scratch buffers (0 per-token allocations)
  private readonly kCaches: ManagedBuffer[];
  private readonly vCaches: ManagedBuffer[];
  private readonly xBuf: ManagedBuffer;
  private readonly normBuf: ManagedBuffer;
  private readonly qkvBuf: ManagedBuffer;
  private readonly attnOutBuf: ManagedBuffer;
  private readonly ffnActBuf: ManagedBuffer;
  private readonly routerLogitsBuf: ManagedBuffer | null;
  private readonly expertIdsBuf: ManagedBuffer | null;
  private readonly expertWeightsBuf: ManagedBuffer | null;
  private readonly logitsBuf: ManagedBuffer;
  private readonly tokenOutBuf: ManagedBuffer;
  private readonly posBuf: ManagedBuffer;
  private readonly posU32 = new Uint32Array(1);

  // Pre-built WGSL shader strings
  private readonly wgslRmsNorm: string;
  private readonly wgslWqkv: string;
  private readonly wgslWoRes: string;
  private readonly wgslFullQkNorm?: string;
  private readonly wgslQkRope: string;
  private readonly wgslGqa: string;
  private readonly wgslLmHead: string;
  private readonly wgslArgmax: string;
  // Dense FFN shaders
  private readonly wgslGateUpSwiGlu?: string;
  private readonly wgslDownResQ4_0?: string;
  private readonly wgslDownResQ4_1?: string;
  // MoE shaders
  private readonly wgslRouterGemv?: string;
  private readonly wgslRouterTopK?: string;
  private readonly wgslMoeGateUpSwiGlu?: string;
  private readonly wgslMoeDownResQ4_0?: string;
  private readonly wgslMoeDownResQ4_1?: string;

  // Pre-built & pre-bound dispatch plan (reused every single token with ZERO per-token allocations!)
  private readonly tokenDispatches: DispatchSpec[] = [];
  private readonly preparedDispatches: PreparedDispatch[];
  private readonly tokenReadbackBuf: GPUBuffer;
  private readonly stageBuckets: ("attnProj" | "attnKv" | "ffnMoe" | "lmHead")[] = [];
  private pos = 0;

  private constructor(init: {
    config: LlmModelConfig;
    tokenizer: GgufTokenizer;
    ctx: RuntimeContext;
    vramBytes: number;
    embdBytes: Uint8Array;
    embdRowBytes: number;
    embdType: GgmlType;
    layers: LayerWeights[];
    outputNorm: ManagedBuffer;
    lmHead: GpuQ4Matrix;
    allOwnedBufs: ManagedBuffer[];
    kCaches: ManagedBuffer[];
    vCaches: ManagedBuffer[];
  }) {
    this.config = init.config;
    this.tokenizer = init.tokenizer;
    this.ctx = init.ctx;
    this._vramBytes = init.vramBytes;
    this.embdBytes = init.embdBytes;
    this.embdRowBytes = init.embdRowBytes;
    this.embdType = init.embdType;
    this.embdTmp = new Float32Array(init.config.dim);
    this.layers = init.layers;
    this.outputNorm = init.outputNorm;
    this.lmHead = init.lmHead;
    this.allOwnedBufs = init.allOwnedBufs;
    this.kCaches = init.kCaches;
    this.vCaches = init.vCaches;

    const alloc = (bytes: number): ManagedBuffer => {
      const b = this.ctx.bufferPool.acquireExactStorage(bytes);
      this.allOwnedBufs.push(b);
      this._vramBytes += b.bucketBytes;
      return b;
    };

    const { dim, ffnDim, nHeads, nKvHeads, headDim, vocabSize, maxSeq, numExperts, topK } =
      this.config;
    const qDim = nHeads * headDim;
    const kvDim = nKvHeads * headDim;
    const activeFfn = numExperts > 0 ? topK * ffnDim : ffnDim;

    this.xBuf = alloc(dim * 4);
    this.normBuf = alloc(dim * 4);
    this.qkvBuf = alloc((qDim + 2 * kvDim) * 4);
    this.attnOutBuf = alloc(qDim * 4);
    this.ffnActBuf = alloc(activeFfn * 4);
    this.routerLogitsBuf = numExperts > 0 ? alloc(numExperts * 4) : null;
    this.expertIdsBuf = numExperts > 0 ? alloc(topK * 4) : null;
    this.expertWeightsBuf = numExperts > 0 ? alloc(topK * 4) : null;
    this.logitsBuf = alloc(vocabSize * 4);
    this.tokenOutBuf = alloc(4);
    this.posBuf = alloc(4);

    // Compile fused WGSL shaders
    this.wgslRmsNorm = buildRmsNormWGSL(dim, this.config.rmsEps);
    this.wgslWqkv = buildQ4GemvWGSL(dim, qDim + 2 * kvDim, false);
    this.wgslWoRes = buildQ4GemvWGSL(qDim, dim, false, 1.0, this.config.residualScale);
    if (this.config.fullVectorQkNorm) {
      this.wgslFullQkNorm = buildFullQkRmsNormWGSL(qDim, kvDim, this.config.rmsEps);
    }
    this.wgslQkRope = buildQkRopeKvWriteWGSL(
      nHeads,
      nKvHeads,
      headDim,
      maxSeq,
      this.config.ropeFreqBase,
      this.config.rmsEps,
      this.config.hasQkNorm && !this.config.fullVectorQkNorm,
      this.config.useNeoXRope,
      true,
    );
    this.wgslGqa = buildGqaDecodeWGSL(nHeads, nKvHeads, headDim, maxSeq, this.config.attnScale);
    this.wgslLmHead = buildQ4GemvWGSL(
      dim,
      vocabSize,
      this.lmHead.isQ4_1,
      1.0 / this.config.logitScale,
    );
    this.wgslArgmax = buildArgmaxWGSL(vocabSize);

    if (numExperts > 0) {
      this.wgslRouterGemv = buildMoeRouterGemvWGSL(dim, numExperts);
      this.wgslRouterTopK = buildMoeTopKSoftmaxWGSL(numExperts, topK, this.config.renormTopK);
      this.wgslMoeGateUpSwiGlu = buildQ4MoeGateUpSwiGluWGSL(dim, ffnDim);
      this.wgslMoeDownResQ4_0 = buildQ4MoeDownWGSL(
        ffnDim,
        dim,
        topK,
        false,
        this.config.residualScale,
      );
      this.wgslMoeDownResQ4_1 = buildQ4MoeDownWGSL(
        ffnDim,
        dim,
        topK,
        true,
        this.config.residualScale,
      );
    } else {
      this.wgslGateUpSwiGlu = buildQ4GateUpSwiGluWGSL(dim, ffnDim);
      this.wgslDownResQ4_0 = buildQ4GemvWGSL(ffnDim, dim, false, 1.0, this.config.residualScale);
      this.wgslDownResQ4_1 = buildQ4GemvWGSL(ffnDim, dim, true, 1.0, this.config.residualScale);
    }

    this.buildTokenDispatchPlan();
    this.preparedDispatches = this.ctx.executor.prepareBatch(this.tokenDispatches);
    this.tokenReadbackBuf = this.ctx.device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
  }

  /** Stream a GGUF of any size (including 17+ GB 30B MoE) tensor-by-tensor directly to WebGPU. */
  static async fromGgufSource(
    source: GgufSource,
    ctx: RuntimeContext,
    maxSeq = 1024,
    onProgress?: (pct: number, msg: string) => void,
  ): Promise<LlmEngine> {
    onProgress?.(2, "PARSING GGUF HEADER...");
    const gguf: GgufFile = await parseGgufFromSource(source);
    const tokenizer = new GgufTokenizer(gguf);

    const archRaw = String(gguf.metadata.get("general.architecture") ?? "");
    if (archRaw !== "granitemoe" && archRaw !== "olmoe" && archRaw !== "qwen3" && archRaw !== "qwen3moe") {
      throw new Error(`[LlmEngine] Unsupported GGUF architecture: ${archRaw}`);
    }
    const p = archRaw;
    const getNum = (k: string, fallback: number) =>
      (gguf.metadata.get(`${p}.${k}`) as number | undefined) ?? fallback;

    const dim = getNum("embedding_length", 1024);
    const nHeads = getNum("attention.head_count", 16);
    const nKvHeads = getNum("attention.head_count_kv", 8);
    const headDim =
      archRaw === "qwen3" || archRaw === "qwen3moe"
        ? getNum("attention.key_length", 128)
        : Math.floor(dim / nHeads);
    const ffnDim =
      archRaw === "qwen3moe"
        ? getNum("expert_feed_forward_length", 768)
        : getNum("feed_forward_length", 512);

    const embdInfo = gguf.tensors.get("token_embd.weight");
    if (!embdInfo) throw new Error("[LlmEngine] Missing token_embd.weight");
    const vocabSize = embdInfo.dims[1]!;

    const rawName = String(gguf.metadata.get("general.name") ?? archRaw);
    const displayName =
      archRaw === "olmoe" && rawName === "Open_Instruct_Dev"
        ? "OLMoE-1B-7B-0125-Instruct"
        : rawName;

    const config: LlmModelConfig = {
      arch: archRaw,
      name: displayName,
      numLayers: getNum("block_count", 24),
      dim,
      ffnDim,
      nHeads,
      nKvHeads,
      headDim,
      vocabSize,
      maxSeq,
      ropeFreqBase: getNum("rope.freq_base", 1_000_000),
      rmsEps: getNum("attention.layer_norm_rms_epsilon", 1e-6),
      embedScale: getNum("embedding_scale", 1.0),
      attnScale: getNum("attention.scale", 1.0 / Math.sqrt(headDim)),
      residualScale: getNum("residual_scale", 1.0),
      logitScale: getNum("logit_scale", 1.0),
      hasQkNorm: archRaw === "qwen3" || archRaw === "qwen3moe" || archRaw === "olmoe",
      fullVectorQkNorm: archRaw === "olmoe",
      useNeoXRope: archRaw === "qwen3" || archRaw === "qwen3moe" || archRaw === "olmoe",
      renormTopK: archRaw !== "olmoe",
      supportsThinking: archRaw === "qwen3" || archRaw === "qwen3moe",
      numExperts: getNum("expert_count", 0),
      topK: getNum("expert_used_count", 0),
    };

    const allOwnedBufs: ManagedBuffer[] = [];
    let vramBytes = 0;

    const alloc = (bytes: number): ManagedBuffer => {
      const b = ctx.bufferPool.acquireExactStorage(bytes);
      allOwnedBufs.push(b);
      vramBytes += b.bucketBytes;
      return b;
    };

    const uploadF32 = async (name: string): Promise<ManagedBuffer> => {
      const info = gguf.tensors.get(name);
      if (!info) throw new Error(`[LlmEngine] Missing tensor: ${name}`);
      const raw = await readTensorBytes(gguf, info);
      const arr = decodeTensorBytesAsF32(raw, info);
      const b = alloc(arr.byteLength);
      ctx.bufferPool.upload(b, arr);
      return b;
    };

    const uploadPackedQ4 = (packed: PackedQ4Tensor): GpuQ4Matrix => {
      const quants = alloc(packed.quants.byteLength);
      ctx.bufferPool.upload(quants, packed.quants);
      const scales = alloc(packed.scalesU32.byteLength);
      ctx.bufferPool.upload(scales, packed.scalesU32);
      let mins: ManagedBuffer | null = null;
      if (packed.isQ4_1 && packed.minsU32) {
        mins = alloc(packed.minsU32.byteLength);
        ctx.bufferPool.upload(mins, packed.minsU32);
      }
      return { quants, scales, mins, isQ4_1: packed.isQ4_1 };
    };

    const loadQ4Tensor = async (name: string): Promise<GpuQ4Matrix> => {
      const info = gguf.tensors.get(name);
      if (!info) throw new Error(`[LlmEngine] Missing tensor: ${name}`);
      const raw = await readTensorBytes(gguf, info);
      const packed =
        info.type === GgmlType.Q6_K
          ? convertQ6KBytesToPackedQ4(raw, info)
          : repackQ4Bytes(raw, info);
      return uploadPackedQ4(packed);
    };

    const loadFusedQkvTensor = async (pfx: string): Promise<GpuQ4Matrix> => {
      const names = [`${pfx}.attn_q.weight`, `${pfx}.attn_k.weight`, `${pfx}.attn_v.weight`];
      const parts: PackedQ4Tensor[] = [];
      let totalBlocks = 0;
      for (const name of names) {
        const info = gguf.tensors.get(name);
        if (!info) throw new Error(`[LlmEngine] Missing tensor: ${name}`);
        const raw = await readTensorBytes(gguf, info);
        const packed = repackQ4Bytes(raw, info);
        parts.push(packed);
        totalBlocks += packed.numBlocks;
      }
      const quants = new Uint32Array(totalBlocks * 4);
      const scalesU32 = new Uint32Array(Math.ceil(totalBlocks / 2));
      const scalesU16 = new Uint16Array(scalesU32.buffer);
      let blkOff = 0;
      for (const part of parts) {
        quants.set(part.quants, blkOff * 4);
        const srcU16 = new Uint16Array(part.scalesU32.buffer, 0, part.numBlocks);
        scalesU16.set(srcU16, blkOff);
        blkOff += part.numBlocks;
      }
      return uploadPackedQ4({ quants, scalesU32, minsU32: null, isQ4_1: false, numBlocks: totalBlocks });
    };

    try {
      // 1. Embeddings (compact quantized bytes kept on CPU for O(1) exact row lookup)
      onProgress?.(6, "STREAMING EMBEDDINGS & LM_HEAD...");
      const embdType = embdInfo.type;
      const embdRowBytes =
        embdType === GgmlType.Q6_K
          ? (dim / 256) * 210
          : embdType === GgmlType.Q4_0
            ? (dim / 32) * 18
            : dim * 4;
      const embdBytes = await readTensorBytes(gguf, embdInfo);

      const outInfo = gguf.tensors.get("output.weight");
      const lmHead = outInfo
        ? await loadQ4Tensor("output.weight")
        : uploadPackedQ4(
            embdType === GgmlType.Q6_K
              ? convertQ6KBytesToPackedQ4(embdBytes, embdInfo)
              : repackQ4Bytes(embdBytes, embdInfo),
          );
      const outputNorm = await uploadF32("output_norm.weight");

      // 2. Stream all transformer layers one tensor at a time directly into WebGPU!
      const layers: LayerWeights[] = [];
      const kCaches: ManagedBuffer[] = [];
      const vCaches: ManagedBuffer[] = [];
      const isMoe = config.numExperts > 0;

      for (let l = 0; l < config.numLayers; l++) {
        const gbLoaded = (vramBytes / 1073741824).toFixed(2);
        onProgress?.(
          10 + (l / config.numLayers) * 84,
          `STREAMING LAYER ${l + 1}/${config.numLayers} (${gbLoaded} GiB VRAM)...`,
        );
        const pfx = `blk.${l}`;
        layers.push({
          attnNorm: await uploadF32(`${pfx}.attn_norm.weight`),
          ffnNorm: await uploadF32(`${pfx}.ffn_norm.weight`),
          wqkv: await loadFusedQkvTensor(pfx),
          wo: await loadQ4Tensor(`${pfx}.attn_output.weight`),
          qNorm: config.hasQkNorm ? await uploadF32(`${pfx}.attn_q_norm.weight`) : null,
          kNorm: config.hasQkNorm ? await uploadF32(`${pfx}.attn_k_norm.weight`) : null,
          wGate: isMoe ? null : await loadQ4Tensor(`${pfx}.ffn_gate.weight`),
          wUp: isMoe ? null : await loadQ4Tensor(`${pfx}.ffn_up.weight`),
          wDown: isMoe ? null : await loadQ4Tensor(`${pfx}.ffn_down.weight`),
          routerW: isMoe ? await uploadF32(`${pfx}.ffn_gate_inp.weight`) : null,
          wGateExps: isMoe ? await loadQ4Tensor(`${pfx}.ffn_gate_exps.weight`) : null,
          wUpExps: isMoe ? await loadQ4Tensor(`${pfx}.ffn_up_exps.weight`) : null,
          wDownExps: isMoe ? await loadQ4Tensor(`${pfx}.ffn_down_exps.weight`) : null,
        });

        const kvBytes = nKvHeads * maxSeq * headDim * 4;
        kCaches.push(alloc(kvBytes));
        vCaches.push(alloc(kvBytes));
      }

      onProgress?.(96, "COMPILING FUSED WGSL PIPELINE...");
      const engine = new LlmEngine({
        config,
        tokenizer,
        ctx,
        vramBytes,
        embdBytes,
        embdRowBytes,
        embdType,
        layers,
        outputNorm,
        lmHead,
        allOwnedBufs,
        kCaches,
        vCaches,
      });
      onProgress?.(100, "MODEL READY");
      return engine;
    } catch (err) {
      for (const b of allOwnedBufs) ctx.bufferPool.release(b);
      throw err;
    }
  }

  /** Convenience loader for smaller in-memory GGUF Uint8Arrays (<2 GB). */
  static async fromGgufBytes(
    bytes: Uint8Array,
    ctx: RuntimeContext,
    maxSeq = 1024,
    onProgress?: (pct: number, msg: string) => void,
  ): Promise<LlmEngine> {
    return LlmEngine.fromGgufSource(createMemoryGgufSource(bytes), ctx, maxSeq, onProgress);
  }

  private buildTokenDispatchPlan(): void {
    const { dim, ffnDim, nHeads, nKvHeads, vocabSize, numExperts, topK } = this.config;
    const qDim = nHeads * this.config.headDim;
    const kvDim = nKvHeads * this.config.headDim;

    const push = (
      spec: DispatchSpec,
      bucket: "attnProj" | "attnKv" | "ffnMoe" | "lmHead",
    ) => {
      this.tokenDispatches.push(spec);
      this.stageBuckets.push(bucket);
    };

    const q4Bufs = (out: ManagedBuffer, x: ManagedBuffer, m: GpuQ4Matrix): ManagedBuffer[] =>
      m.isQ4_1 && m.mins ? [out, x, m.quants, m.scales, m.mins] : [out, x, m.quants, m.scales];

    for (let l = 0; l < this.config.numLayers; l++) {
      const L = this.layers[l]!;
      // 1. Attention RMSNorm + Fused Q+K+V projection (1 dispatch instead of 3!)
      push(
        { key: this.wgslRmsNorm, wgsl: this.wgslRmsNorm, buffers: [this.normBuf, this.xBuf, L.attnNorm], workgroups: [1, 1, 1], label: `l${l}_anorm` },
        "attnProj",
      );
      push(
        { key: this.wgslWqkv, wgsl: this.wgslWqkv, buffers: q4Bufs(this.qkvBuf, this.normBuf, L.wqkv), workgroups: gridForQ4Gemv(qDim + 2 * kvDim), label: `l${l}_qkv` },
        "attnProj",
      );

      // 2. QK-Norm + RoPE + KV-cache write + Vectorized GQA Attention
      if (this.config.fullVectorQkNorm && this.wgslFullQkNorm && L.qNorm && L.kNorm) {
        push(
          { key: this.wgslFullQkNorm, wgsl: this.wgslFullQkNorm, buffers: [this.qkvBuf, L.qNorm, L.kNorm], workgroups: [2, 1, 1], label: `l${l}_qknorm` },
          "attnKv",
        );
      }
      const ropeBufs: ManagedBuffer[] = [
        this.qkvBuf,
        this.kCaches[l]!,
        this.vCaches[l]!,
        this.posBuf,
      ];
      if (!this.config.fullVectorQkNorm && L.qNorm && L.kNorm) ropeBufs.push(L.qNorm, L.kNorm);
      push(
        { key: this.wgslQkRope, wgsl: this.wgslQkRope, buffers: ropeBufs, workgroups: [nHeads + nKvHeads, 1, 1], label: `l${l}_rope_kv` },
        "attnKv",
      );
      push(
        { key: this.wgslGqa, wgsl: this.wgslGqa, buffers: [this.attnOutBuf, this.qkvBuf, this.kCaches[l]!, this.vCaches[l]!, this.posBuf], workgroups: [nHeads, 1, 1], label: `l${l}_gqa` },
        "attnKv",
      );

      // 3. Fused Attention output projection + residual add directly into xBuf
      push(
        { key: this.wgslWoRes, wgsl: this.wgslWoRes, buffers: q4Bufs(this.xBuf, this.attnOutBuf, L.wo), workgroups: gridForQ4Gemv(dim), label: `l${l}_wo_res` },
        "attnProj",
      );

      // 4. FFN / MoE RMSNorm
      push(
        { key: this.wgslRmsNorm, wgsl: this.wgslRmsNorm, buffers: [this.normBuf, this.xBuf, L.ffnNorm], workgroups: [1, 1, 1], label: `l${l}_fnorm` },
        "ffnMoe",
      );

      if (numExperts > 0) {
        // Coalesced Multi-WG MoE Router GEMV -> Softmax Top-K -> Fused Gate+Up+SwiGLU -> Fused Down+Sum+Res
        push(
          {
            key: this.wgslRouterGemv!,
            wgsl: this.wgslRouterGemv!,
            buffers: [this.routerLogitsBuf!, this.normBuf, L.routerW!],
            workgroups: [Math.ceil(numExperts / 4), 1, 1],
            label: `l${l}_router_gemv`,
          },
          "ffnMoe",
        );
        push(
          {
            key: this.wgslRouterTopK!,
            wgsl: this.wgslRouterTopK!,
            buffers: [this.expertIdsBuf!, this.expertWeightsBuf!, this.routerLogitsBuf!],
            workgroups: [1, 1, 1],
            label: `l${l}_router_topk`,
          },
          "ffnMoe",
        );
        push(
          {
            key: this.wgslMoeGateUpSwiGlu!,
            wgsl: this.wgslMoeGateUpSwiGlu!,
            buffers: [
              this.ffnActBuf,
              this.normBuf,
              L.wGateExps!.quants,
              L.wGateExps!.scales,
              L.wUpExps!.quants,
              L.wUpExps!.scales,
              this.expertIdsBuf!,
            ],
            workgroups: [Math.ceil(ffnDim / 8), topK, 1],
            label: `l${l}_moe_gate_up_swiglu`,
          },
          "ffnMoe",
        );
        const downWgsl = L.wDownExps!.isQ4_1 ? this.wgslMoeDownResQ4_1! : this.wgslMoeDownResQ4_0!;
        const downBufs: ManagedBuffer[] = [
          this.xBuf,
          this.ffnActBuf,
          L.wDownExps!.quants,
          L.wDownExps!.scales,
          this.expertIdsBuf!,
          this.expertWeightsBuf!,
        ];
        if (L.wDownExps!.isQ4_1 && L.wDownExps!.mins) downBufs.push(L.wDownExps!.mins);
        push(
          { key: downWgsl, wgsl: downWgsl, buffers: downBufs, workgroups: [Math.ceil(dim / 8), 1, 1], label: `l${l}_moe_down_res` },
          "ffnMoe",
        );
      } else {
        // Fused Dense Gate+Up+SwiGLU -> Fused Down+Residual
        push(
          {
            key: this.wgslGateUpSwiGlu!,
            wgsl: this.wgslGateUpSwiGlu!,
            buffers: [
              this.ffnActBuf,
              this.normBuf,
              L.wGate!.quants,
              L.wGate!.scales,
              L.wUp!.quants,
              L.wUp!.scales,
            ],
            workgroups: gridForQ4Gemv(ffnDim),
            label: `l${l}_gate_up_swiglu`,
          },
          "ffnMoe",
        );
        const downWgsl = L.wDown!.isQ4_1 ? this.wgslDownResQ4_1! : this.wgslDownResQ4_0!;
        push(
          { key: downWgsl, wgsl: downWgsl, buffers: q4Bufs(this.xBuf, this.ffnActBuf, L.wDown!), workgroups: gridForQ4Gemv(dim), label: `l${l}_down_res` },
          "ffnMoe",
        );
      }
    }

    // 5. Final RMSNorm + LM Head + GPU Argmax
    push(
      { key: this.wgslRmsNorm, wgsl: this.wgslRmsNorm, buffers: [this.normBuf, this.xBuf, this.outputNorm], workgroups: [1, 1, 1], label: "final_norm" },
      "lmHead",
    );
    push(
      { key: this.wgslLmHead, wgsl: this.wgslLmHead, buffers: q4Bufs(this.logitsBuf, this.normBuf, this.lmHead), workgroups: gridForQ4Gemv(vocabSize), label: "lm_head" },
      "lmHead",
    );
    push(
      { key: this.wgslArgmax, wgsl: this.wgslArgmax, buffers: [this.tokenOutBuf, this.logitsBuf], workgroups: [1, 1, 1], label: "argmax" },
      "lmHead",
    );
  }

  resetConversation(): void {
    this.pos = 0;
  }

  get dispatchesPerToken(): number {
    return this.tokenDispatches.length;
  }

  get seqPos(): number {
    return this.pos;
  }

  get vramBytes(): number {
    return this._vramBytes;
  }

  /** Return all unique compiled WGSL kernels in execution order for the Mission Control inspector. */
  getKernelInspection(): LlmKernelEntry[] {
    const { dim, ffnDim, nHeads, nKvHeads, vocabSize, numLayers, numExperts, topK } = this.config;
    const qDim = nHeads * this.config.headDim;
    const kvDim = nKvHeads * this.config.headDim;
    const entries: LlmKernelEntry[] = [
      { id: "rmsnorm", name: "RMSNORM", stage: "attnProj", dispatchesPerToken: numLayers * 2 + 1, workgroups: [1, 1, 1], wgsl: this.wgslRmsNorm },
      { id: "q4_qkv", name: "Q4_FUSED_QKV", stage: "attnProj", dispatchesPerToken: numLayers, workgroups: gridForQ4Gemv(qDim + 2 * kvDim), wgsl: this.wgslWqkv },
      { id: "rope_kv", name: this.config.hasQkNorm ? "QK_NORM_ROPE_KV" : "ROPE_KV_WRITE", stage: "attnKv", dispatchesPerToken: numLayers, workgroups: [nHeads + nKvHeads, 1, 1], wgsl: this.wgslQkRope },
      { id: "gqa", name: "GQA_ATTN_DECODE", stage: "attnKv", dispatchesPerToken: numLayers, workgroups: [nHeads, 1, 1], wgsl: this.wgslGqa },
      { id: "wo_res", name: "Q4_OUT_RESIDUAL", stage: "attnProj", dispatchesPerToken: numLayers, workgroups: gridForQ4Gemv(dim), wgsl: this.wgslWoRes },
    ];
    if (numExperts > 0) {
      entries.push(
        { id: "router", name: `MOE_ROUTER_${numExperts}X${topK}`, stage: "ffnMoe", dispatchesPerToken: numLayers, workgroups: [Math.ceil(numExperts / 4), 1, 1], wgsl: this.wgslRouterGemv! },
        { id: "moe_gu", name: "MOE_GATE_UP_SWIGLU", stage: "ffnMoe", dispatchesPerToken: numLayers, workgroups: [Math.ceil(ffnDim / 4), topK, 1], wgsl: this.wgslMoeGateUpSwiGlu! },
        { id: "moe_down", name: "MOE_DOWN_SUM_RES", stage: "ffnMoe", dispatchesPerToken: numLayers, workgroups: [Math.ceil(dim / 4), 1, 1], wgsl: this.wgslMoeDownResQ4_0! },
      );
    } else {
      entries.push(
        { id: "ffn_gu", name: "Q4_GATE_UP_SWIGLU", stage: "ffnMoe", dispatchesPerToken: numLayers, workgroups: gridForQ4Gemv(ffnDim), wgsl: this.wgslGateUpSwiGlu! },
        { id: "ffn_down", name: "Q4_DOWN_RESIDUAL", stage: "ffnMoe", dispatchesPerToken: numLayers, workgroups: gridForQ4Gemv(dim), wgsl: this.wgslDownResQ4_0! },
      );
    }
    entries.push(
      { id: "lm_head", name: "Q4_LM_HEAD", stage: "lmHead", dispatchesPerToken: 1, workgroups: gridForQ4Gemv(vocabSize), wgsl: this.wgslLmHead },
      { id: "argmax", name: "GPU_ARGMAX", stage: "lmHead", dispatchesPerToken: 1, workgroups: [1, 1, 1], wgsl: this.wgslArgmax },
    );
    return entries;
  }

  /** Run 1 token forward pass (prefill or decode) and return the next greedy token ID. */
  async forwardToken(tokenId: number, profileGpu = false): Promise<LlmTokenTrace> {
    if (this.pos >= this.config.maxSeq) {
      throw new Error(`[LlmEngine] Sequence length exceeded maxSeq=${this.config.maxSeq}`);
    }
    const t0 = performance.now();
    const { dim, embedScale } = this.config;

    // 1. Exact embedding lookup on CPU (4-8 KB upload)
    const rowSlice = this.embdTmp;
    if (this.embdType === GgmlType.Q6_K) {
      dequantQ6KRow(this.embdBytes, tokenId * this.embdRowBytes, dim, rowSlice);
    } else if (this.embdType === GgmlType.Q4_0) {
      dequantQ4_0Row(this.embdBytes, tokenId * this.embdRowBytes, dim, rowSlice);
    } else {
      const dv = new DataView(
        this.embdBytes.buffer,
        this.embdBytes.byteOffset + tokenId * this.embdRowBytes,
        dim * 4,
      );
      for (let i = 0; i < dim; i++) rowSlice[i] = dv.getFloat32(i * 4, true);
    }
    if (embedScale !== 1.0) {
      for (let i = 0; i < dim; i++) rowSlice[i] = rowSlice[i]! * embedScale;
    }

    this.posU32[0] = this.pos;
    this.ctx.bufferPool.upload(this.xBuf, rowSlice);
    this.ctx.bufferPool.upload(this.posBuf, this.posU32);

    // 2. Run ALL layers + LM Head + Argmax + 4-byte token copy in ONE single queue.submit()!
    const batch = await this.ctx.executor.runPreparedBatch(this.preparedDispatches, profileGpu, {
      src: this.tokenOutBuf.gpuBuffer,
      dst: this.tokenReadbackBuf,
      bytes: 4,
    });

    // 3. Map the already-copied 4-byte token ID (ZERO second submit!)
    await this.tokenReadbackBuf.mapAsync(GPUMapMode.READ, 0, 4);
    const nextToken = new Uint32Array(this.tokenReadbackBuf.getMappedRange(0, 4))[0]!;
    this.tokenReadbackBuf.unmap();
    let activeExperts: number[] | undefined;
    if (profileGpu && this.expertIdsBuf && this.config.topK > 0) {
      const expArr = await this.ctx.bufferPool.readUint32(this.expertIdsBuf, this.config.topK);
      activeExperts = Array.from(expArr);
    }
    this.pos++;

    const wallMs = performance.now() - t0;
    let stages: LlmTokenTrace["stages"];
    let kernelBreakdownMs: Record<string, number> | undefined;
    if (profileGpu && batch.perKernelGpuMs) {
      let attnProjMs = 0;
      let attnKvMs = 0;
      let ffnOrMoeMs = 0;
      let lmHeadMs = 0;
      kernelBreakdownMs = {};
      for (let i = 0; i < batch.perKernelGpuMs.length; i++) {
        const ms = batch.perKernelGpuMs[i]!;
        const b = this.stageBuckets[i]!;
        if (b === "attnProj") attnProjMs += ms;
        else if (b === "attnKv") attnKvMs += ms;
        else if (b === "ffnMoe") ffnOrMoeMs += ms;
        else lmHeadMs += ms;
        const rawLabel = this.tokenDispatches[i]!.label ?? "other";
        const kind = rawLabel.replace(/^l\d+_/, "");
        kernelBreakdownMs[kind] = (kernelBreakdownMs[kind] ?? 0) + ms;
      }
      stages = { attnProjMs, attnKvMs, ffnOrMoeMs, lmHeadMs };
    }

    return {
      tokenId: nextToken,
      text: this.tokenizer.decodeToken(nextToken),
      wallMs,
      gpuMs: batch.gpuTimeMs ?? null,
      activeExperts,
      stages,
      kernelBreakdownMs,
    };
  }

  /** Prefill a chat conversation and stream generated tokens. */
  async generateChat(
    messages: readonly ChatMessage[],
    options: {
      maxNewTokens?: number;
      enableThinking?: boolean;
      profileEvery?: number;
      onToken?: (trace: LlmTokenTrace) => void;
    } = {},
  ): Promise<{ text: string; tokens: number[]; prefillMs: number; decodeTokPerSec: number }> {
    const maxNew = options.maxNewTokens ?? 256;
    const profileEvery = options.profileEvery ?? 0;
    const enableThinking = options.enableThinking ?? true;

    this.resetConversation();
    const prompt = this.tokenizer.formatChat(messages, enableThinking);
    const promptIds = this.tokenizer.encode(prompt);

    const tPrefill0 = performance.now();
    let lastTrace!: LlmTokenTrace;
    for (let i = 0; i < promptIds.length; i++) {
      lastTrace = await this.forwardToken(promptIds[i]!, false);
    }
    const prefillMs = performance.now() - tPrefill0;

    const generated: number[] = [];
    const tDec0 = performance.now();
    let nextId = lastTrace.tokenId;

    for (let step = 0; step < maxNew; step++) {
      if (this.tokenizer.stopTokenIds.has(nextId)) break;
      generated.push(nextId);
      const trace = await this.forwardToken(
        nextId,
        profileEvery > 0 && (step === 0 || step % profileEvery === 0),
      );
      options.onToken?.({
        ...trace,
        tokenId: nextId,
        text: this.tokenizer.decodeToken(nextId),
      });
      nextId = trace.tokenId;
    }

    const decMs = performance.now() - tDec0;
    const decodeTokPerSec =
      generated.length > 0 ? (generated.length * 1000) / Math.max(decMs, 1) : 0;

    return {
      text: this.tokenizer.decode(generated),
      tokens: generated,
      prefillMs,
      decodeTokPerSec,
    };
  }

  dispose(): void {
    this.tokenReadbackBuf.destroy();
    for (const b of this.allOwnedBufs) {
      this.ctx.bufferPool.release(b);
    }
    this.allOwnedBufs.length = 0;
  }
}
