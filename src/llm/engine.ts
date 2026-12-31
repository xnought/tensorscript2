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
import type { CompiledKernelIR, KPassName } from "../ir/kernelIr.js";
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
  GgmlType,
  type PackedQ4Tensor,
  parseGgufFromSource,
  readTensorBytes,
  repackQ4Bytes,
} from "./gguf.js";
import {
  buildFullQkRmsNormWGSL,
  buildMoeTopKSoftmaxWGSL,
  buildQ4GateUpSwiGluWGSL,
  buildQkRopeKvWriteWGSL,
  compileArgmaxIR,
  compileGqaDecodeIR,
  compileMoeRouterGemvIR,
  compileQ4GemvIR,
  compileQ4MoeDownIR,
  compileQ4MoeGateUpSwiGluIR,
  compileRmsNormIR,
  wrapCustomIR,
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
  readonly irText: string;
  readonly passes: readonly KPassName[];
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

  // Compiled KernelIR programs (KernelIR -> optimizeKernelIR() -> lowerKernelIRToWGSL())
  private readonly irRmsNorm: CompiledKernelIR;
  private readonly irWqkv: CompiledKernelIR;
  private readonly irWoRes: CompiledKernelIR;
  private readonly irFullQkNorm?: CompiledKernelIR;
  private readonly irQkRope: CompiledKernelIR;
  private readonly irGqa: CompiledKernelIR;
  private readonly irLmHead: CompiledKernelIR;
  private readonly irArgmax: CompiledKernelIR;
  // Dense FFN
  private readonly irGateUpSwiGlu?: CompiledKernelIR;
  private readonly irDownResQ4_0?: CompiledKernelIR;
  private readonly irDownResQ4_1?: CompiledKernelIR;
  // MoE
  private readonly irRouterGemv?: CompiledKernelIR;
  private readonly irRouterTopK?: CompiledKernelIR;
  private readonly irMoeGateUpSwiGlu?: CompiledKernelIR;
  private readonly irMoeDownResQ4_0?: CompiledKernelIR;
  private readonly irMoeDownResQ4_1?: CompiledKernelIR;

  // Pre-built & pre-bound dispatch plan (reused every single token with ZERO per-token allocations!)
  private readonly tokenDispatches: DispatchSpec[] = [];
  private readonly preparedDispatches: PreparedDispatch[];
  private readonly prefillDispatches: PreparedDispatch[];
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

    // Compile all kernels through KernelIR -> optimizeKernelIR() -> lowerKernelIRToWGSL()
    const irOpts = { hasSubgroups: this.ctx.hasSubgroups };
    this.irRmsNorm = compileRmsNormIR(dim, this.config.rmsEps, irOpts);
    this.irWqkv = compileQ4GemvIR("Q4_FUSED_QKV", dim, qDim + 2 * kvDim, false, 1.0, 0.0, irOpts);
    this.irWoRes = compileQ4GemvIR("Q4_OUT_RESIDUAL", qDim, dim, false, 1.0, this.config.residualScale, irOpts);
    if (this.config.fullVectorQkNorm) {
      const wgsl = buildFullQkRmsNormWGSL(qDim, kvDim, this.config.rmsEps);
      this.irFullQkNorm = wrapCustomIR("FULL_QK_RMSNORM", [256, 1, 1], wgsl, ["VECTORIZE_VEC4", "PARALLEL_TREE_REDUCE"], [
        `RMSNORM.vec4<f32> qkvBuf[0..${qDim / 4}) * qNormW (wg_id.x == 0)`,
        `RMSNORM.vec4<f32> qkvBuf[${qDim / 4}..${(qDim + kvDim) / 4}) * kNormW (wg_id.x == 1)`,
      ]);
    }
    const ropeWgsl = buildQkRopeKvWriteWGSL(
      nHeads,
      nKvHeads,
      headDim,
      maxSeq,
      this.config.ropeFreqBase,
      this.config.rmsEps,
      this.config.hasQkNorm && !this.config.fullVectorQkNorm,
      this.config.useNeoXRope,
      true,
      true,
    );
    this.irQkRope = wrapCustomIR(
      this.config.hasQkNorm && !this.config.fullVectorQkNorm ? "QK_NORM_ROPE_KV" : "ROPE_KV_WRITE",
      [headDim, 1, 1],
      ropeWgsl,
      ["HOIST_SMEM_METADATA", "PACK_F16_KVCACHE"],
      [
        `ROPE.${this.config.useNeoXRope ? "neox_split_half" : "interleaved"} [heads=${nHeads}/${nKvHeads}, headDim=${headDim}, base=${this.config.ropeFreqBase}]`,
        `SCATTER.f16x2 kCache[kvH, posBuf[0], :], vCache[kvH, posBuf[0], :]`,
      ],
    );
    this.irGqa = compileGqaDecodeIR(nHeads, nKvHeads, headDim, maxSeq, this.config.attnScale, true, irOpts);
    this.irLmHead = compileQ4GemvIR(
      "Q4_LM_HEAD",
      dim,
      vocabSize,
      this.lmHead.isQ4_1,
      1.0 / this.config.logitScale,
      0.0,
      irOpts,
    );
    this.irArgmax = compileArgmaxIR(vocabSize);

    if (numExperts > 0) {
      this.irRouterGemv = compileMoeRouterGemvIR(dim, numExperts, irOpts);
      const topKWgsl = buildMoeTopKSoftmaxWGSL(numExperts, topK, this.config.renormTopK);
      this.irRouterTopK = wrapCustomIR(
        `MOE_TOPK_${numExperts}X${topK}`,
        [Math.min(256, Math.max(32, numExperts)), 1, 1],
        topKWgsl,
        ["PARALLEL_TREE_REDUCE"],
        [
          `SOFTMAX inLogits[0..${numExperts - 1}] -> TOP_K(${topK}, renorm=${this.config.renormTopK})`,
          `STORE outIds[0..${topK - 1}], outWeights[0..${topK - 1}]`,
        ],
      );
      this.irMoeGateUpSwiGlu = compileQ4MoeGateUpSwiGluIR(dim, ffnDim, irOpts);
      this.irMoeDownResQ4_0 = compileQ4MoeDownIR(ffnDim, dim, topK, false, this.config.residualScale, irOpts);
      this.irMoeDownResQ4_1 = compileQ4MoeDownIR(ffnDim, dim, topK, true, this.config.residualScale, irOpts);
    } else {
      const guWgsl = buildQ4GateUpSwiGluWGSL(dim, ffnDim);
      this.irGateUpSwiGlu = wrapCustomIR(
        "Q4_GATE_UP_SWIGLU",
        [32, 4, 1],
        guWgsl,
        ["PACK_F16_SCALES", "FUSE_GATE_UP_SWIGLU", "SWIGLU_EXP_CLAMP"],
        [`FUSED Q4_GEMV(gate, up) -> SWIGLU_CLAMP -> outY[0..${ffnDim - 1}]`],
      );
      this.irDownResQ4_0 = compileQ4GemvIR("Q4_DOWN_RESIDUAL", ffnDim, dim, false, 1.0, this.config.residualScale, irOpts);
      this.irDownResQ4_1 = compileQ4GemvIR("Q4_DOWN_RESIDUAL", ffnDim, dim, true, 1.0, this.config.residualScale, irOpts);
    }

    const kvEnd = this.buildTokenDispatchPlan();
    this.preparedDispatches = this.ctx.executor.prepareBatch(this.tokenDispatches);
    this.prefillDispatches = this.preparedDispatches.slice(0, kvEnd);
    this.tokenReadbackBuf = this.ctx.device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
  }

  /** Stream a GGUF of any size (including 17+ GB 30B MoE) tensor-by-tensor directly to WebGPU. */
  static async fromGgufSource(
    source: GgufSource,
    ctx: RuntimeContext,
    maxSeq = 4096,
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

        // f16-packed KV-cache (2× f16 per u32 -> 50% less VRAM & 2× less KV bandwidth!)
        const kvBytes = nKvHeads * maxSeq * (headDim / 2) * 4;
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
    maxSeq = 4096,
    onProgress?: (pct: number, msg: string) => void,
  ): Promise<LlmEngine> {
    return LlmEngine.fromGgufSource(createMemoryGgufSource(bytes), ctx, maxSeq, onProgress);
  }

  private buildTokenDispatchPlan(): number {
    let kvEnd = 0;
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
        { key: this.irRmsNorm.wgsl, wgsl: this.irRmsNorm.wgsl, buffers: [this.normBuf, this.xBuf, L.attnNorm], workgroups: [1, 1, 1], label: `l${l}_anorm` },
        "attnProj",
      );
      push(
        { key: this.irWqkv.wgsl, wgsl: this.irWqkv.wgsl, buffers: q4Bufs(this.qkvBuf, this.normBuf, L.wqkv), workgroups: gridForQ4Gemv(qDim + 2 * kvDim), label: `l${l}_qkv` },
        "attnProj",
      );

      // 2. QK-Norm + RoPE + KV-cache write + Vectorized GQA Attention
      if (this.config.fullVectorQkNorm && this.irFullQkNorm && L.qNorm && L.kNorm) {
        push(
          { key: this.irFullQkNorm.wgsl, wgsl: this.irFullQkNorm.wgsl, buffers: [this.qkvBuf, L.qNorm, L.kNorm], workgroups: [2, 1, 1], label: `l${l}_qknorm` },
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
        { key: this.irQkRope.wgsl, wgsl: this.irQkRope.wgsl, buffers: ropeBufs, workgroups: [nHeads + nKvHeads, 1, 1], label: `l${l}_rope_kv` },
        "attnKv",
      );
      kvEnd = this.tokenDispatches.length;
      push(
        { key: this.irGqa.wgsl, wgsl: this.irGqa.wgsl, buffers: [this.attnOutBuf, this.qkvBuf, this.kCaches[l]!, this.vCaches[l]!, this.posBuf], workgroups: [nHeads, 1, 1], label: `l${l}_gqa` },
        "attnKv",
      );

      // 3. Fused Attention output projection + residual add directly into xBuf
      push(
        { key: this.irWoRes.wgsl, wgsl: this.irWoRes.wgsl, buffers: q4Bufs(this.xBuf, this.attnOutBuf, L.wo), workgroups: gridForQ4Gemv(dim), label: `l${l}_wo_res` },
        "attnProj",
      );

      // 4. FFN / MoE RMSNorm
      push(
        { key: this.irRmsNorm.wgsl, wgsl: this.irRmsNorm.wgsl, buffers: [this.normBuf, this.xBuf, L.ffnNorm], workgroups: [1, 1, 1], label: `l${l}_fnorm` },
        "ffnMoe",
      );

      if (numExperts > 0) {
        // Coalesced Multi-WG MoE Router GEMV -> Softmax Top-K -> Fused Gate+Up+SwiGLU -> Fused Down+Sum+Res
        push(
          {
            key: this.irRouterGemv!.wgsl,
            wgsl: this.irRouterGemv!.wgsl,
            buffers: [this.routerLogitsBuf!, this.normBuf, L.routerW!],
            workgroups: [Math.ceil(numExperts / 4), 1, 1],
            label: `l${l}_router_gemv`,
          },
          "ffnMoe",
        );
        push(
          {
            key: this.irRouterTopK!.wgsl,
            wgsl: this.irRouterTopK!.wgsl,
            buffers: [this.expertIdsBuf!, this.expertWeightsBuf!, this.routerLogitsBuf!],
            workgroups: [1, 1, 1],
            label: `l${l}_router_topk`,
          },
          "ffnMoe",
        );
        push(
          {
            key: this.irMoeGateUpSwiGlu!.wgsl,
            wgsl: this.irMoeGateUpSwiGlu!.wgsl,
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
        const downIr = L.wDownExps!.isQ4_1 ? this.irMoeDownResQ4_1! : this.irMoeDownResQ4_0!;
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
          { key: downIr.wgsl, wgsl: downIr.wgsl, buffers: downBufs, workgroups: [Math.ceil(dim / 8), 1, 1], label: `l${l}_moe_down_res` },
          "ffnMoe",
        );
      } else {
        // Fused Dense Gate+Up+SwiGLU -> Fused Down+Residual
        push(
          {
            key: this.irGateUpSwiGlu!.wgsl,
            wgsl: this.irGateUpSwiGlu!.wgsl,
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
        const downIr = L.wDown!.isQ4_1 ? this.irDownResQ4_1! : this.irDownResQ4_0!;
        push(
          { key: downIr.wgsl, wgsl: downIr.wgsl, buffers: q4Bufs(this.xBuf, this.ffnActBuf, L.wDown!), workgroups: gridForQ4Gemv(dim), label: `l${l}_down_res` },
          "ffnMoe",
        );
      }
    }

    // 5. Final RMSNorm + LM Head + GPU Argmax
    push(
      { key: this.irRmsNorm.wgsl, wgsl: this.irRmsNorm.wgsl, buffers: [this.normBuf, this.xBuf, this.outputNorm], workgroups: [1, 1, 1], label: "final_norm" },
      "lmHead",
    );
    push(
      { key: this.irLmHead.wgsl, wgsl: this.irLmHead.wgsl, buffers: q4Bufs(this.logitsBuf, this.normBuf, this.lmHead), workgroups: gridForQ4Gemv(vocabSize), label: "lm_head" },
      "lmHead",
    );
    push(
      { key: this.irArgmax.wgsl, wgsl: this.irArgmax.wgsl, buffers: [this.tokenOutBuf, this.logitsBuf], workgroups: [1, 1, 1], label: "argmax" },
      "lmHead",
    );
    return kvEnd;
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

  /** Return all unique compiled KernelIR + WGSL entries in execution order for the Mission Control inspector. */
  getKernelInspection(): LlmKernelEntry[] {
    const { dim, ffnDim, nHeads, nKvHeads, vocabSize, numLayers, numExperts, topK } = this.config;
    const qDim = nHeads * this.config.headDim;
    const kvDim = nKvHeads * this.config.headDim;
    const mk = (
      id: string,
      name: string,
      stage: LlmKernelEntry["stage"],
      dispatchesPerToken: number,
      workgroups: [number, number, number],
      ir: CompiledKernelIR,
    ): LlmKernelEntry => ({
      id,
      name,
      stage,
      dispatchesPerToken,
      workgroups,
      wgsl: ir.wgsl,
      irText: ir.irText,
      passes: ir.passes,
    });

    const entries: LlmKernelEntry[] = [
      mk("rmsnorm", "RMSNORM", "attnProj", numLayers * 2 + 1, [1, 1, 1], this.irRmsNorm),
      mk("q4_qkv", "Q4_FUSED_QKV", "attnProj", numLayers, gridForQ4Gemv(qDim + 2 * kvDim), this.irWqkv),
    ];
    if (this.irFullQkNorm) {
      entries.push(mk("qknorm", "FULL_QK_RMSNORM", "attnKv", numLayers, [2, 1, 1], this.irFullQkNorm));
    }
    entries.push(
      mk("rope_kv", this.irQkRope.optimizedIR.name, "attnKv", numLayers, [nHeads + nKvHeads, 1, 1], this.irQkRope),
      mk("gqa", "GQA_ATTN_DECODE", "attnKv", numLayers, [nHeads, 1, 1], this.irGqa),
      mk("wo_res", "Q4_OUT_RESIDUAL", "attnProj", numLayers, gridForQ4Gemv(dim), this.irWoRes),
    );
    if (numExperts > 0) {
      entries.push(
        mk("router", `MOE_ROUTER_${numExperts}X${topK}`, "ffnMoe", numLayers, [Math.ceil(numExperts / 4), 1, 1], this.irRouterGemv!),
        mk("moe_gu", "MOE_GATE_UP_SWIGLU", "ffnMoe", numLayers, [Math.ceil(ffnDim / 8), topK, 1], this.irMoeGateUpSwiGlu!),
        mk("moe_down", "MOE_DOWN_SUM_RES", "ffnMoe", numLayers, [Math.ceil(dim / 8), 1, 1], this.irMoeDownResQ4_0!),
      );
    } else {
      entries.push(
        mk("ffn_gu", "Q4_GATE_UP_SWIGLU", "ffnMoe", numLayers, gridForQ4Gemv(ffnDim), this.irGateUpSwiGlu!),
        mk("ffn_down", "Q4_DOWN_RESIDUAL", "ffnMoe", numLayers, gridForQ4Gemv(dim), this.irDownResQ4_0!),
      );
    }
    entries.push(
      mk("lm_head", "Q4_LM_HEAD", "lmHead", 1, gridForQ4Gemv(vocabSize), this.irLmHead),
      mk("argmax", "GPU_ARGMAX", "lmHead", 1, [1, 1, 1], this.irArgmax),
    );
    return entries;
  }

  // A prompt supplies the next input, so only the final token needs logits.
  // Earlier tokens stop at the last layer's KV write. Queue ordering protects
  // the shared scratch buffers between uploads, without a per-token readback.
  async prefill(ids: readonly number[]): Promise<LlmTokenTrace> {
    if (!ids.length) throw new Error("[LlmEngine] Empty prompt");
    if (this.pos + ids.length > this.config.maxSeq) {
      throw new Error(`[LlmEngine] Sequence length exceeded maxSeq=${this.config.maxSeq}`);
    }
    for (let i = 0; i < ids.length - 1; i++) {
      this.uploadToken(ids[i]!);
      await this.ctx.executor.runPreparedBatch(this.prefillDispatches);
      this.pos++;
      // Bound queued work and let the browser service UI events on long prompts.
      if ((i + 1) % 32 === 0) await this.ctx.device.queue.onSubmittedWorkDone();
    }
    return this.forwardToken(ids[ids.length - 1]!);
  }

  private uploadToken(tokenId: number): void {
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
  }

  /** Run 1 token forward pass (prefill or decode) and return the next greedy token ID. */
  async forwardToken(tokenId: number, profileGpu = false): Promise<LlmTokenTrace> {
    if (this.pos >= this.config.maxSeq) {
      throw new Error(`[LlmEngine] Sequence length exceeded maxSeq=${this.config.maxSeq}`);
    }
    const t0 = performance.now();
    this.uploadToken(tokenId);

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
    const requestedMaxNew = options.maxNewTokens ?? 2048;
    const profileEvery = options.profileEvery ?? 0;
    const enableThinking = options.enableThinking ?? true;

    this.resetConversation();
    const prompt = this.tokenizer.formatChat(messages, enableThinking);
    const promptIds = this.tokenizer.encode(prompt);

    const tPrefill0 = performance.now();
    const lastTrace = await this.prefill(promptIds);
    const prefillMs = performance.now() - tPrefill0;

    const maxNew = Math.min(requestedMaxNew, Math.max(0, this.config.maxSeq - this.pos - 1));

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
