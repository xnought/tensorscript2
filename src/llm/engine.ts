/**
 * TensorScript v2 WebGPU LLM & MoE Inference Engine.
 *
 * Runs both:
 *   - IBM Granite-3.1-1B-A400M-Instruct (32-expert Top-8 MoE, 1.3B total / 400M active)
 *   - Qwen3-0.6B (Dense 28-layer GQA + QK-RMSNorm)
 *
 * Key performance properties:
 * - Entire token forward pass encoded in ONE `runBatch()` (1 compute pass when unprofiled!).
 * - Zero intermediate GPU->CPU syncs; only 4 bytes (next token ID) read back per token.
 * - Pre-allocated static KV-cache and scratch buffers (0 per-token allocations, 0 leaks).
 * - Full hardware WebGPU timestamp-query stage breakdown when `profileGpu = true`.
 */
import type { ManagedBuffer } from "../runtime/bufferPool.js";
import type { RuntimeContext } from "../runtime/device.js";
import type { DispatchSpec } from "../runtime/executor.js";
import {
  convertQ6KToPackedQ4,
  dequantQ6KRow,
  type GgufFile,
  type GgufTensorInfo,
  GgmlType,
  type PackedQ4Tensor,
  parseGguf,
  readTensorAsF32,
  repackQ4Tensor,
} from "./gguf.js";
import {
  buildArgmaxWGSL,
  buildGqaDecodeWGSL,
  buildMoeRouterTopKWGSL,
  buildQ4GateUpSwiGluWGSL,
  buildQ4GemvWGSL,
  buildQ4MoeDownWGSL,
  buildQ4MoeGateUpSwiGluWGSL,
  buildQkRopeKvWriteWGSL,
  buildRmsNormWGSL,
} from "./kernels.js";
import { type ChatMessage, GgufTokenizer } from "./tokenizer.js";

export interface LlmModelConfig {
  readonly arch: "granitemoe" | "qwen3";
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
  readonly wq: GpuQ4Matrix;
  readonly wk: GpuQ4Matrix;
  readonly wv: GpuQ4Matrix;
  readonly wo: GpuQ4Matrix;
  readonly qNorm: ManagedBuffer | null;
  readonly kNorm: ManagedBuffer | null;
  // Dense FFN (Qwen3)
  readonly wGate: GpuQ4Matrix | null;
  readonly wUp: GpuQ4Matrix | null;
  readonly wDown: GpuQ4Matrix | null;
  // MoE FFN (GraniteMoE)
  readonly routerW: ManagedBuffer | null;
  readonly wGateExps: GpuQ4Matrix | null;
  readonly wUpExps: GpuQ4Matrix | null;
  readonly wDownExps: GpuQ4Matrix | null;
}

function gridForQ4Gemv(outDim: number): [number, number, number] {
  const wg = Math.ceil(outDim / 4);
  if (wg <= 4096) return [wg, 1, 1];
  return [4096, Math.ceil(wg / 4096), 1];
}

export class LlmEngine {
  readonly config: LlmModelConfig;
  readonly tokenizer: GgufTokenizer;
  private readonly ctx: RuntimeContext;

  // Raw embedding bytes kept on CPU for O(1) exact Q6_K row lookup (only 4 KB/token)
  private readonly embdBytes: Uint8Array;
  private readonly embdRowBytes: number;
  private readonly embdType: GgmlType;
  private readonly embdTmp = new Float32Array(2048);

  // GPU weights
  private readonly layers: LayerWeights[] = [];
  private readonly outputNorm: ManagedBuffer;
  private readonly lmHead: GpuQ4Matrix;
  private readonly allOwnedBufs: ManagedBuffer[] = [];

  // Static KV cache & scratch buffers (0 per-token allocations)
  private readonly kCaches: ManagedBuffer[] = [];
  private readonly vCaches: ManagedBuffer[] = [];
  private readonly xBuf: ManagedBuffer;
  private readonly normBuf: ManagedBuffer;
  private readonly qBuf: ManagedBuffer;
  private readonly kBuf: ManagedBuffer;
  private readonly vBuf: ManagedBuffer;
  private readonly attnOutBuf: ManagedBuffer;
  private readonly ffnActBuf: ManagedBuffer;
  private readonly expertIdsBuf: ManagedBuffer | null;
  private readonly expertWeightsBuf: ManagedBuffer | null;
  private readonly logitsBuf: ManagedBuffer;
  private readonly tokenOutBuf: ManagedBuffer;
  private readonly posBuf: ManagedBuffer;
  private readonly posU32 = new Uint32Array(1);

  // Pre-built WGSL shader strings
  private readonly wgslRmsNorm: string;
  private readonly wgslWq: string;
  private readonly wgslWk: string;
  private readonly wgslWv: string;
  private readonly wgslWoRes: string;
  private readonly wgslQkRope: string;
  private readonly wgslGqa: string;
  private readonly wgslLmHead: string;
  private readonly wgslArgmax: string;
  // Dense FFN shaders
  private readonly wgslGateUpSwiGlu?: string;
  private readonly wgslDownResQ4_0?: string;
  private readonly wgslDownResQ4_1?: string;
  // MoE shaders
  private readonly wgslRouter?: string;
  private readonly wgslMoeGateUpSwiGlu?: string;
  private readonly wgslMoeDownResQ4_0?: string;
  private readonly wgslMoeDownResQ4_1?: string;

  // Pre-built dispatch plan (reused every single token!)
  private readonly tokenDispatches: DispatchSpec[] = [];
  private readonly stageBuckets: ("attnProj" | "attnKv" | "ffnMoe" | "lmHead")[] = [];
  private pos = 0;

  private constructor(
    gguf: GgufFile,
    ctx: RuntimeContext,
    maxSeq = 1024,
    onProgress?: (pct: number, msg: string) => void,
  ) {
    this.ctx = ctx;
    this.tokenizer = new GgufTokenizer(gguf);

    const archRaw = String(gguf.metadata.get("general.architecture") ?? "");
    if (archRaw !== "granitemoe" && archRaw !== "qwen3") {
      throw new Error(`[LlmEngine] Unsupported GGUF architecture: ${archRaw}`);
    }
    const p = archRaw;
    const getNum = (k: string, fallback: number) =>
      (gguf.metadata.get(`${p}.${k}`) as number | undefined) ?? fallback;

    const dim = getNum("embedding_length", 1024);
    const nHeads = getNum("attention.head_count", 16);
    const nKvHeads = getNum("attention.head_count_kv", 8);
    const headDim =
      archRaw === "qwen3"
        ? getNum("attention.key_length", 128)
        : Math.floor(dim / nHeads);

    const embdInfo = gguf.tensors.get("token_embd.weight");
    if (!embdInfo) throw new Error("[LlmEngine] Missing token_embd.weight");
    const vocabSize = embdInfo.dims[1]!;

    this.config = {
      arch: archRaw,
      name: String(gguf.metadata.get("general.name") ?? archRaw),
      numLayers: getNum("block_count", 24),
      dim,
      ffnDim: getNum("feed_forward_length", 512),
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
      hasQkNorm: archRaw === "qwen3",
      numExperts: getNum("expert_count", 0),
      topK: getNum("expert_used_count", 0),
    };

    const alloc = (bytes: number): ManagedBuffer => {
      const b = ctx.bufferPool.acquireStorage(bytes);
      this.allOwnedBufs.push(b);
      return b;
    };

    const uploadF32 = (info: GgufTensorInfo): ManagedBuffer => {
      const arr = readTensorAsF32(gguf, info);
      const b = alloc(arr.byteLength);
      ctx.bufferPool.upload(b, arr);
      return b;
    };

    const uploadQ4 = (packed: PackedQ4Tensor): GpuQ4Matrix => {
      const quants = alloc(packed.quants.byteLength);
      ctx.bufferPool.upload(quants, packed.quants);
      const scales = alloc(packed.scales.byteLength);
      ctx.bufferPool.upload(scales, packed.scales);
      let mins: ManagedBuffer | null = null;
      if (packed.isQ4_1 && packed.mins) {
        mins = alloc(packed.mins.byteLength);
        ctx.bufferPool.upload(mins, packed.mins);
      }
      return { quants, scales, mins, isQ4_1: packed.isQ4_1 };
    };

    const loadQ4Tensor = (name: string): GpuQ4Matrix => {
      const info = gguf.tensors.get(name);
      if (!info) throw new Error(`[LlmEngine] Missing tensor: ${name}`);
      if (info.type === GgmlType.Q6_K) {
        return uploadQ4(convertQ6KToPackedQ4(gguf, info));
      }
      return uploadQ4(repackQ4Tensor(gguf, info));
    };

    // 1. Embeddings (keep compact Q6_K slice on CPU for O(1) exact row lookup)
    onProgress?.(10, "REPACKING EMBEDDINGS & LM_HEAD...");
    this.embdType = embdInfo.type;
    this.embdRowBytes =
      embdInfo.type === GgmlType.Q6_K ? (dim / 256) * 210 : dim * 4;
    this.embdBytes = gguf.bytes.slice(
      gguf.dataStart + embdInfo.offset,
      gguf.dataStart + embdInfo.offset + embdInfo.byteLength,
    );

    const outInfo = gguf.tensors.get("output.weight") ?? embdInfo;
    this.lmHead = loadQ4Tensor(outInfo.name);
    this.outputNorm = uploadF32(gguf.tensors.get("output_norm.weight")!);

    // 2. Upload all transformer layers
    for (let l = 0; l < this.config.numLayers; l++) {
      onProgress?.(
        20 + (l / this.config.numLayers) * 70,
        `UPLOADING LAYER ${l + 1}/${this.config.numLayers}...`,
      );
      const pfx = `blk.${l}`;
      const isMoe = this.config.numExperts > 0;
      this.layers.push({
        attnNorm: uploadF32(gguf.tensors.get(`${pfx}.attn_norm.weight`)!),
        ffnNorm: uploadF32(gguf.tensors.get(`${pfx}.ffn_norm.weight`)!),
        wq: loadQ4Tensor(`${pfx}.attn_q.weight`),
        wk: loadQ4Tensor(`${pfx}.attn_k.weight`),
        wv: loadQ4Tensor(`${pfx}.attn_v.weight`),
        wo: loadQ4Tensor(`${pfx}.attn_output.weight`),
        qNorm: this.config.hasQkNorm
          ? uploadF32(gguf.tensors.get(`${pfx}.attn_q_norm.weight`)!)
          : null,
        kNorm: this.config.hasQkNorm
          ? uploadF32(gguf.tensors.get(`${pfx}.attn_k_norm.weight`)!)
          : null,
        wGate: isMoe ? null : loadQ4Tensor(`${pfx}.ffn_gate.weight`),
        wUp: isMoe ? null : loadQ4Tensor(`${pfx}.ffn_up.weight`),
        wDown: isMoe ? null : loadQ4Tensor(`${pfx}.ffn_down.weight`),
        routerW: isMoe ? uploadF32(gguf.tensors.get(`${pfx}.ffn_gate_inp.weight`)!) : null,
        wGateExps: isMoe ? loadQ4Tensor(`${pfx}.ffn_gate_exps.weight`) : null,
        wUpExps: isMoe ? loadQ4Tensor(`${pfx}.ffn_up_exps.weight`) : null,
        wDownExps: isMoe ? loadQ4Tensor(`${pfx}.ffn_down_exps.weight`) : null,
      });

      const kvBytes = nKvHeads * maxSeq * headDim * 4;
      this.kCaches.push(alloc(kvBytes));
      this.vCaches.push(alloc(kvBytes));
    }

    // 3. Allocate static scratch buffers
    const qDim = nHeads * headDim;
    const kvDim = nKvHeads * headDim;
    const activeFfn = this.config.numExperts > 0 ? this.config.topK * this.config.ffnDim : this.config.ffnDim;

    this.xBuf = alloc(dim * 4);
    this.normBuf = alloc(dim * 4);
    this.qBuf = alloc(qDim * 4);
    this.kBuf = alloc(kvDim * 4);
    this.vBuf = alloc(kvDim * 4);
    this.attnOutBuf = alloc(qDim * 4);
    this.ffnActBuf = alloc(activeFfn * 4);
    this.expertIdsBuf = this.config.numExperts > 0 ? alloc(this.config.topK * 4) : null;
    this.expertWeightsBuf = this.config.numExperts > 0 ? alloc(this.config.topK * 4) : null;
    this.logitsBuf = alloc(vocabSize * 4);
    this.tokenOutBuf = alloc(4);
    this.posBuf = alloc(4);

    // 4. Compile WGSL shaders (fused Gate+Up+SwiGLU + fused Residual Add!)
    onProgress?.(92, "BUILDING WGSL DISPATCH GRAPH...");
    this.wgslRmsNorm = buildRmsNormWGSL(dim, this.config.rmsEps);
    this.wgslWq = buildQ4GemvWGSL(dim, qDim, false);
    this.wgslWk = buildQ4GemvWGSL(dim, kvDim, false);
    this.wgslWv = buildQ4GemvWGSL(dim, kvDim, false);
    this.wgslWoRes = buildQ4GemvWGSL(qDim, dim, false, 1.0, this.config.residualScale);
    this.wgslQkRope = buildQkRopeKvWriteWGSL(
      nHeads,
      nKvHeads,
      headDim,
      maxSeq,
      this.config.ropeFreqBase,
      this.config.rmsEps,
      this.config.hasQkNorm,
      this.config.arch === "qwen3",
    );
    this.wgslGqa = buildGqaDecodeWGSL(nHeads, nKvHeads, headDim, maxSeq, this.config.attnScale);
    this.wgslLmHead = buildQ4GemvWGSL(dim, vocabSize, this.lmHead.isQ4_1, 1.0 / this.config.logitScale);
    this.wgslArgmax = buildArgmaxWGSL(vocabSize);

    if (this.config.numExperts > 0) {
      this.wgslRouter = buildMoeRouterTopKWGSL(dim, this.config.numExperts, this.config.topK);
      this.wgslMoeGateUpSwiGlu = buildQ4MoeGateUpSwiGluWGSL(dim, this.config.ffnDim);
      this.wgslMoeDownResQ4_0 = buildQ4MoeDownWGSL(this.config.ffnDim, dim, this.config.topK, false, this.config.residualScale);
      this.wgslMoeDownResQ4_1 = buildQ4MoeDownWGSL(this.config.ffnDim, dim, this.config.topK, true, this.config.residualScale);
    } else {
      this.wgslGateUpSwiGlu = buildQ4GateUpSwiGluWGSL(dim, this.config.ffnDim);
      this.wgslDownResQ4_0 = buildQ4GemvWGSL(this.config.ffnDim, dim, false, 1.0, this.config.residualScale);
      this.wgslDownResQ4_1 = buildQ4GemvWGSL(this.config.ffnDim, dim, true, 1.0, this.config.residualScale);
    }

    // 5. Pre-build static dispatch list for an ENTIRE token forward pass (0 per-token JS allocations!)
    this.buildTokenDispatchPlan();
    onProgress?.(100, "MODEL READY");
  }

  static async fromGgufBytes(
    bytes: Uint8Array,
    ctx: RuntimeContext,
    maxSeq = 1024,
    onProgress?: (pct: number, msg: string) => void,
  ): Promise<LlmEngine> {
    onProgress?.(5, "PARSING GGUF HEADER...");
    const gguf = parseGguf(bytes);
    return new LlmEngine(gguf, ctx, maxSeq, onProgress);
  }

  private buildTokenDispatchPlan(): void {
    const { dim, ffnDim, nHeads, nKvHeads, vocabSize, numExperts, topK } = this.config;
    const qDim = nHeads * this.config.headDim;
    const kvDim = nKvHeads * this.config.headDim;
    const activeFfn = numExperts > 0 ? topK * ffnDim : ffnDim;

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
      // 1. Attention RMSNorm + Q/K/V projections
      push(
        { key: this.wgslRmsNorm, wgsl: this.wgslRmsNorm, buffers: [this.normBuf, this.xBuf, L.attnNorm], workgroups: [1, 1, 1], label: `l${l}_anorm` },
        "attnProj",
      );
      push(
        { key: this.wgslWq, wgsl: this.wgslWq, buffers: q4Bufs(this.qBuf, this.normBuf, L.wq), workgroups: gridForQ4Gemv(qDim), label: `l${l}_wq` },
        "attnProj",
      );
      push(
        { key: this.wgslWk, wgsl: this.wgslWk, buffers: q4Bufs(this.kBuf, this.normBuf, L.wk), workgroups: gridForQ4Gemv(kvDim), label: `l${l}_wk` },
        "attnProj",
      );
      push(
        { key: this.wgslWv, wgsl: this.wgslWv, buffers: q4Bufs(this.vBuf, this.normBuf, L.wv), workgroups: gridForQ4Gemv(kvDim), label: `l${l}_wv` },
        "attnProj",
      );

      // 2. QK-Norm + RoPE + KV-cache write + GQA Attention
      const ropeBufs: ManagedBuffer[] = [
        this.qBuf,
        this.kBuf,
        this.vBuf,
        this.kCaches[l]!,
        this.vCaches[l]!,
        this.posBuf,
      ];
      if (L.qNorm && L.kNorm) ropeBufs.push(L.qNorm, L.kNorm);
      push(
        { key: this.wgslQkRope, wgsl: this.wgslQkRope, buffers: ropeBufs, workgroups: [nHeads + nKvHeads, 1, 1], label: `l${l}_rope_kv` },
        "attnKv",
      );
      push(
        { key: this.wgslGqa, wgsl: this.wgslGqa, buffers: [this.attnOutBuf, this.qBuf, this.kCaches[l]!, this.vCaches[l]!, this.posBuf], workgroups: [nHeads, 1, 1], label: `l${l}_gqa` },
        "attnKv",
      );

      // 3. Fused Attention output projection + residual add directly into xBuf!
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
        // MoE Router -> Fused Top-K Gate+Up+SwiGLU -> Fused Down+WeightedSum+Residual!
        push(
          { key: this.wgslRouter!, wgsl: this.wgslRouter!, buffers: [this.expertIdsBuf!, this.expertWeightsBuf!, this.normBuf, L.routerW!], workgroups: [1, 1, 1], label: `l${l}_router` },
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
            workgroups: [Math.ceil(ffnDim / 4), topK, 1],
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
          { key: downWgsl, wgsl: downWgsl, buffers: downBufs, workgroups: [Math.ceil(dim / 4), 1, 1], label: `l${l}_moe_down_res` },
          "ffnMoe",
        );
      } else {
        // Fused Dense Gate+Up+SwiGLU -> Fused Down+Residual!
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

    // 6. Final RMSNorm + LM Head + GPU Argmax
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

  /** Return all unique compiled WGSL kernels in execution order for the Mission Control inspector. */
  getKernelInspection(): LlmKernelEntry[] {
    const { dim, ffnDim, nHeads, nKvHeads, vocabSize, numLayers, numExperts, topK } = this.config;
    const qDim = nHeads * this.config.headDim;
    const kvDim = nKvHeads * this.config.headDim;
    const entries: LlmKernelEntry[] = [
      { id: "rmsnorm", name: "RMSNORM", stage: "attnProj", dispatchesPerToken: numLayers * 2 + 1, workgroups: [1, 1, 1], wgsl: this.wgslRmsNorm },
      { id: "q4_wq", name: "Q4_GEMV_QKV", stage: "attnProj", dispatchesPerToken: numLayers * 3, workgroups: gridForQ4Gemv(qDim), wgsl: this.wgslWq },
      { id: "rope_kv", name: this.config.hasQkNorm ? "QK_NORM_ROPE_KV" : "ROPE_KV_WRITE", stage: "attnKv", dispatchesPerToken: numLayers, workgroups: [nHeads + nKvHeads, 1, 1], wgsl: this.wgslQkRope },
      { id: "gqa", name: "GQA_ATTN_DECODE", stage: "attnKv", dispatchesPerToken: numLayers, workgroups: [nHeads, 1, 1], wgsl: this.wgslGqa },
      { id: "wo_res", name: "Q4_OUT_RESIDUAL", stage: "attnProj", dispatchesPerToken: numLayers, workgroups: gridForQ4Gemv(dim), wgsl: this.wgslWoRes },
    ];
    if (numExperts > 0) {
      entries.push(
        { id: "router", name: `MOE_ROUTER_TOP${topK}`, stage: "ffnMoe", dispatchesPerToken: numLayers, workgroups: [1, 1, 1], wgsl: this.wgslRouter! },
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

    // 1. Exact embedding lookup on CPU (4 KB upload)
    const rowSlice = this.embdTmp.subarray(0, dim);
    if (this.embdType === GgmlType.Q6_K) {
      dequantQ6KRow(this.embdBytes, tokenId * this.embdRowBytes, dim, rowSlice);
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

    // 2. Run ALL layers + LM Head + Argmax in ONE batch submission!
    const batch = await this.ctx.executor.runBatch(this.tokenDispatches, profileGpu);

    // 3. Read back ONLY 4 bytes (next token ID) — plus optional 32 bytes for MoE expert telemetry
    const tokArr = await this.ctx.bufferPool.readUint32(this.tokenOutBuf, 1);
    const nextToken = tokArr[0]!;
    let activeExperts: number[] | undefined;
    if (profileGpu && this.expertIdsBuf && this.config.topK > 0) {
      const expArr = await this.ctx.bufferPool.readUint32(this.expertIdsBuf, this.config.topK);
      activeExperts = Array.from(expArr);
    }
    this.pos++;

    const wallMs = performance.now() - t0;
    let stages: LlmTokenTrace["stages"];
    if (profileGpu && batch.perKernelGpuMs) {
      let attnProjMs = 0;
      let attnKvMs = 0;
      let ffnOrMoeMs = 0;
      let lmHeadMs = 0;
      for (let i = 0; i < batch.perKernelGpuMs.length; i++) {
        const ms = batch.perKernelGpuMs[i]!;
        const b = this.stageBuckets[i]!;
        if (b === "attnProj") attnProjMs += ms;
        else if (b === "attnKv") attnKvMs += ms;
        else if (b === "ffnMoe") ffnOrMoeMs += ms;
        else lmHeadMs += ms;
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
    };
  }

  /** Prefill a chat conversation and stream generated tokens. */
  async generateChat(
    messages: readonly ChatMessage[],
    options: {
      maxNewTokens?: number;
      profileEvery?: number;
      onToken?: (trace: LlmTokenTrace) => void;
    } = {},
  ): Promise<{ text: string; tokens: number[]; prefillMs: number; decodeTokPerSec: number }> {
    const maxNew = options.maxNewTokens ?? 128;
    const profileEvery = options.profileEvery ?? 0;

    this.resetConversation();
    const prompt = this.tokenizer.formatChat(messages);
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
      const emitTrace: LlmTokenTrace =
        step === 0
          ? lastTrace
          : await this.forwardToken(
              nextId,
              profileEvery > 0 && step % profileEvery === 0,
            );
      if (step === 0) {
        options.onToken?.(emitTrace);
        if (maxNew === 1) break;
        const t2 = await this.forwardToken(
          nextId,
          profileEvery > 0 && 1 % profileEvery === 0,
        );
        nextId = t2.tokenId;
        lastTrace = t2;
        continue;
      }
      options.onToken?.({
        ...emitTrace,
        tokenId: generated[generated.length - 1]!,
        text: this.tokenizer.decodeToken(generated[generated.length - 1]!),
      });
      nextId = emitTrace.tokenId;
    }

    const decMs = performance.now() - tDec0;
    const decodeTokPerSec = generated.length > 0 ? (generated.length * 1000) / Math.max(decMs, 1) : 0;

    return {
      text: this.tokenizer.decode(generated),
      tokens: generated,
      prefillMs,
      decodeTokPerSec,
    };
  }

  dispose(): void {
    for (const b of this.allOwnedBufs) {
      this.ctx.bufferPool.release(b);
    }
    this.allOwnedBufs.length = 0;
  }
}
