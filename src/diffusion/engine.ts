/**
 * TensorScript v2 WebGPU Text-to-Image Diffusion Engine (`stabilityai/sd-turbo` + `madebyollin/taesd`).
 *
 * Streams official FP16 safetensors directly to WebGPU (`f16x2` packed in `u32`, ~2.45 GiB VRAM total),
 * runs 1-to-4-step photorealistic 512×512 generation in NHWC layout with zero intermediate transposes,
 * and exposes live diffusion internals:
 *   - Step-by-step denoising trajectory (`z_T -> z_t -> z_0`, predicted noise `eps_t`, live TAESD preview)
 *   - Live 20-head averaged per-token Cross-Attention spatial heatmaps (`[77, 16, 16]` from UNet `up_blocks.1`)
 *   - Compiled `KernelIR` + WGSL + hardware WebGPU `timestamp-query` stage telemetry
 */
import type { CompiledKernelIR, KPassName } from "../ir/kernelIr.js";
import type { GgufSource } from "../llm/gguf.js";
import type { ManagedBuffer } from "../runtime/bufferPool.js";
import type { RuntimeContext } from "../runtime/device.js";
import type { DispatchSpec } from "../runtime/executor.js";
import { type ClipTokenized, ClipTokenizer } from "./clipTokenizer.js";
import {
  compileAddIR,
  compileAddTimeEmbIR,
  compileClipEmbedIR,
  compileConcatChannelsIR,
  compileF16Conv2d3x3IR,
  compileF16LinearIR,
  compileGeGluIR,
  compileGroupNormIR,
  compileLayerNormIR,
  compileMultiHeadAttnIR,
  compileScaleIR,
  compileTaesdClampIR,
  compileUpsample2xIR,
  compileVaeMidAttnIR,
  type LinearAct,
} from "./kernels.js";
import {
  decodeSafetensorF32,
  packConv2dOhwiF16U32,
  packLinearF16U32,
  parseSafetensorsFromSource,
  readSafetensorBytes,
  type SafetensorsFile,
} from "./safetensors.js";
import {
  buildEulerTrailingSchedule,
  seededGaussianLatent,
  sinusoidalTimestepEmbedding,
} from "./scheduler.js";

export interface DiffusionSources {
  readonly vocabJson: Record<string, number>;
  readonly mergesText: string;
  readonly textEncoder: GgufSource;
  readonly unet: GgufSource;
  readonly taesd: GgufSource;
  readonly vae?: GgufSource;
}

export interface DiffusionKernelEntry {
  readonly id: string;
  readonly name: string;
  readonly stage: "clip" | "unet" | "vae";
  readonly workgroups: [number, number, number];
  readonly wgsl: string;
  readonly irText: string;
  readonly passes: readonly KPassName[];
}

export interface DiffusionStepInternals {
  readonly stepIndex: number; // 0 = initial pure noise z_T, 1..steps = denoising steps
  readonly totalSteps: number;
  readonly isInitNoise?: boolean;
  readonly timestep: number;
  readonly sigma: number;
  readonly unetMs: number;
  readonly unetGpuMs: number | null;
  readonly decodeMs: number;
  /** Raw 4-channel denoised estimate `pred_x0` (`64*64*4` NHWC) */
  readonly latentX0: Float32Array;
  /** Raw 4-channel ODE trajectory state `z_t` (`64*64*4` NHWC, unit-normalized for visualization) */
  readonly latentZt: Float32Array;
  /** Raw 4-channel UNet predicted noise `eps_theta` (`64*64*4` NHWC) */
  readonly predNoise: Float32Array;
  /** Live decoded 512×512 RGBA of `pred_x0` (clean estimate) */
  readonly rgba: Uint8ClampedArray;
  /** Live decoded 512×512 RGBA of `z_t` (actual noise-to-image trajectory!) */
  readonly rgbaZt: Uint8ClampedArray;
  /** Per-token 16×16 cross-attention heatmap (`[77 * 256]`) from UNet `up_blocks.1` */
  readonly crossAttnMap16: Float32Array;
}

export interface DiffusionResult {
  readonly prompt: string;
  readonly seed: number;
  readonly steps: number;
  readonly decoder: "taesd" | "vae";
  readonly tokenized: ClipTokenized;
  readonly rgba: Uint8ClampedArray; // 512*512*4
  readonly width: number;
  readonly height: number;
  readonly clipMs: number;
  readonly clipGpuMs: number | null;
  readonly unetTotalMs: number;
  readonly unetTotalGpuMs: number | null;
  readonly unetBreakdownMs?: Record<string, number>;
  readonly decodeMs: number;
  readonly decodeGpuMs: number | null;
  readonly totalMs: number;
  readonly stepHistory: readonly DiffusionStepInternals[];
  readonly crossAttnMap16: Float32Array; // [77 * 256]
  readonly finalLatent: Float32Array; // [64 * 64 * 4]
  readonly finalNoise: Float32Array; // [64 * 64 * 4]
}

interface GpuLinear {
  readonly w: ManagedBuffer;
  readonly b: ManagedBuffer | null;
  readonly inDim: number;
  readonly outDim: number;
}

interface GpuConv {
  readonly w: ManagedBuffer;
  readonly b: ManagedBuffer | null;
  readonly cIn: number;
  readonly cOut: number;
  readonly kH: number;
}

interface GpuNorm {
  readonly w: ManagedBuffer;
  readonly b: ManagedBuffer;
}

interface ClipLayerW {
  readonly ln1: GpuNorm;
  readonly q: GpuLinear;
  readonly k: GpuLinear;
  readonly v: GpuLinear;
  readonly out: GpuLinear;
  readonly ln2: GpuNorm;
  readonly fc1: GpuLinear;
  readonly fc2: GpuLinear;
}

interface UnetResnetW {
  readonly norm1: GpuNorm;
  readonly conv1: GpuConv;
  readonly timeProj: GpuLinear;
  readonly norm2: GpuNorm;
  readonly conv2: GpuConv;
  readonly shortcut: GpuConv | null;
}

interface UnetTransformerW {
  readonly norm: GpuNorm;
  readonly projIn: GpuLinear;
  readonly ln1: GpuNorm;
  readonly attn1Q: GpuLinear;
  readonly attn1K: GpuLinear;
  readonly attn1V: GpuLinear;
  readonly attn1Out: GpuLinear;
  readonly ln2: GpuNorm;
  readonly attn2Q: GpuLinear;
  readonly attn2K: GpuLinear;
  readonly attn2V: GpuLinear;
  readonly attn2Out: GpuLinear;
  readonly ln3: GpuNorm;
  readonly ff0: GpuLinear;
  readonly ff2: GpuLinear;
  readonly projOut: GpuLinear;
}

interface UnetDownBlockW {
  readonly resnets: UnetResnetW[];
  readonly attentions: UnetTransformerW[];
  readonly downsample: GpuConv | null;
}

interface UnetUpBlockW {
  readonly resnets: UnetResnetW[];
  readonly attentions: UnetTransformerW[];
  readonly upsample: GpuConv | null;
}

interface VaeResnetW {
  readonly norm1: GpuNorm;
  readonly conv1: GpuConv;
  readonly norm2: GpuNorm;
  readonly conv2: GpuConv;
  readonly shortcut: GpuConv | null;
}

interface TaesdBlockW {
  readonly c0: GpuConv;
  readonly c2: GpuConv;
  readonly c4: GpuConv;
}

function grid2D(M: number, N: number, bm = 64, bn = 64): [number, number, number] {
  return [Math.ceil(N / bn), Math.ceil(M / bm), 1];
}

function grid1DWrap(total: number, wg = 256): [number, number, number] {
  const n = Math.ceil(total / wg);
  return n <= 32768 ? [n, 1, 1] : [32768, Math.ceil(n / 32768), 1];
}

function grid1D(total: number, wg = 256): [number, number, number] {
  return [Math.ceil(total / wg), 1, 1];
}

export class DiffusionEngine {
  private readonly ctx: RuntimeContext;
  readonly tokenizer: ClipTokenizer;
  private readonly ownedBufs: ManagedBuffer[] = [];
  private _vramBytes = 0;

  // Kernel cache (keyed by signature -> CompiledKernelIR)
  private readonly irCache = new Map<string, CompiledKernelIR>();
  private readonly inspectorEntries = new Map<string, DiffusionKernelEntry>();

  // CLIP weights
  private readonly clipTokEmb: ManagedBuffer;
  private readonly clipPosEmb: ManagedBuffer;
  private readonly clipLayers: ClipLayerW[];
  private readonly clipFinalLn: GpuNorm;

  // UNet weights
  private readonly unetTimeL1: GpuLinear;
  private readonly unetTimeL2: GpuLinear;
  private readonly unetConvIn: GpuConv;
  private readonly unetDown: UnetDownBlockW[];
  private readonly unetMidRes0: UnetResnetW;
  private readonly unetMidAttn: UnetTransformerW;
  private readonly unetMidRes1: UnetResnetW;
  private readonly unetUp: UnetUpBlockW[];
  private readonly unetNormOut: GpuNorm;
  private readonly unetConvOut: GpuConv;

  // TAESD weights
  private readonly taesdConvIn: GpuConv;
  private readonly taesdStage0: TaesdBlockW[];
  private readonly taesdUp0: GpuConv;
  private readonly taesdStage1: TaesdBlockW[];
  private readonly taesdUp1: GpuConv;
  private readonly taesdStage2: TaesdBlockW[];
  private readonly taesdUp2: GpuConv;
  private readonly taesdStage3: TaesdBlockW[];
  private readonly taesdConvOut: GpuConv;

  // Optional Full AutoencoderKL VAE Decoder weights
  private readonly vaeDecoder: {
    postQuant: GpuConv;
    convIn: GpuConv;
    midRes0: VaeResnetW;
    midAttnNorm: GpuNorm;
    midAttnQ: GpuLinear;
    midAttnK: GpuLinear;
    midAttnV: GpuLinear;
    midAttnOut: GpuLinear;
    midRes1: VaeResnetW;
    upBlocks: { resnets: VaeResnetW[]; upsample: GpuConv | null }[];
    normOut: GpuNorm;
    convOut: GpuConv;
  } | null;

  // Cached prompt conditioning (skip CLIP re-run when prompt hasn't changed!)
  private lastPrompt = "";
  private lastTokenized: ClipTokenized | null = null;
  private readonly textCondBuf: ManagedBuffer; // [77, 1024] f32
  private readonly tokenIdsBuf: ManagedBuffer; // [77] u32
  private readonly crossAttnMap16Buf: ManagedBuffer; // [20, 77, 256] f32 (all 20 heads, race-free!)

  private constructor(init: {
    ctx: RuntimeContext;
    tokenizer: ClipTokenizer;
    ownedBufs: ManagedBuffer[];
    vramBytes: number;
    clipTokEmb: ManagedBuffer;
    clipPosEmb: ManagedBuffer;
    clipLayers: ClipLayerW[];
    clipFinalLn: GpuNorm;
    unetTimeL1: GpuLinear;
    unetTimeL2: GpuLinear;
    unetConvIn: GpuConv;
    unetDown: UnetDownBlockW[];
    unetMidRes0: UnetResnetW;
    unetMidAttn: UnetTransformerW;
    unetMidRes1: UnetResnetW;
    unetUp: UnetUpBlockW[];
    unetNormOut: GpuNorm;
    unetConvOut: GpuConv;
    taesdConvIn: GpuConv;
    taesdStage0: TaesdBlockW[];
    taesdUp0: GpuConv;
    taesdStage1: TaesdBlockW[];
    taesdUp1: GpuConv;
    taesdStage2: TaesdBlockW[];
    taesdUp2: GpuConv;
    taesdStage3: TaesdBlockW[];
    taesdConvOut: GpuConv;
    vaeDecoder: DiffusionEngine["vaeDecoder"];
  }) {
    this.ctx = init.ctx;
    this.tokenizer = init.tokenizer;
    this.ownedBufs = init.ownedBufs;
    this._vramBytes = init.vramBytes;
    this.clipTokEmb = init.clipTokEmb;
    this.clipPosEmb = init.clipPosEmb;
    this.clipLayers = init.clipLayers;
    this.clipFinalLn = init.clipFinalLn;
    this.unetTimeL1 = init.unetTimeL1;
    this.unetTimeL2 = init.unetTimeL2;
    this.unetConvIn = init.unetConvIn;
    this.unetDown = init.unetDown;
    this.unetMidRes0 = init.unetMidRes0;
    this.unetMidAttn = init.unetMidAttn;
    this.unetMidRes1 = init.unetMidRes1;
    this.unetUp = init.unetUp;
    this.unetNormOut = init.unetNormOut;
    this.unetConvOut = init.unetConvOut;
    this.taesdConvIn = init.taesdConvIn;
    this.taesdStage0 = init.taesdStage0;
    this.taesdUp0 = init.taesdUp0;
    this.taesdStage1 = init.taesdStage1;
    this.taesdUp1 = init.taesdUp1;
    this.taesdStage2 = init.taesdStage2;
    this.taesdUp2 = init.taesdUp2;
    this.taesdStage3 = init.taesdStage3;
    this.taesdConvOut = init.taesdConvOut;
    this.vaeDecoder = init.vaeDecoder;

    const allocPersist = (bytes: number): ManagedBuffer => {
      const b = this.ctx.bufferPool.acquireExactStorage(bytes);
      this.ownedBufs.push(b);
      this._vramBytes += b.bucketBytes;
      return b;
    };
    this.textCondBuf = allocPersist(77 * 1024 * 4);
    this.tokenIdsBuf = allocPersist(77 * 4);
    this.crossAttnMap16Buf = allocPersist(20 * 77 * 256 * 4);
  }

  get vramBytes(): number {
    return this._vramBytes;
  }

  static async load(
    sources: DiffusionSources,
    ctx: RuntimeContext,
    onProgress?: (pct: number, msg: string) => void,
  ): Promise<DiffusionEngine> {
    const ownedBufs: ManagedBuffer[] = [];
    let vramBytes = 0;

    const allocUpload = (data: Float32Array | Uint32Array): ManagedBuffer => {
      const b = ctx.bufferPool.acquireExactStorage(Math.max(4, data.byteLength));
      ctx.bufferPool.upload(b, data);
      ownedBufs.push(b);
      vramBytes += b.bucketBytes;
      return b;
    };

    const loadF32 = async (st: SafetensorsFile, key: string): Promise<ManagedBuffer> => {
      const info = st.tensors.get(key);
      if (!info) throw new Error(`[DiffusionEngine] Missing tensor: ${key}`);
      const raw = await readSafetensorBytes(st, info);
      return allocUpload(decodeSafetensorF32(raw, info));
    };

    const loadLinear = async (
      st: SafetensorsFile,
      prefix: string,
      hasBias = true,
    ): Promise<GpuLinear> => {
      const wInfo = st.tensors.get(`${prefix}.weight`);
      if (!wInfo) throw new Error(`[DiffusionEngine] Missing linear: ${prefix}.weight`);
      const wRaw = await readSafetensorBytes(st, wInfo);
      const w = allocUpload(packLinearF16U32(wRaw, wInfo));
      const b = hasBias && st.tensors.has(`${prefix}.bias`) ? await loadF32(st, `${prefix}.bias`) : null;
      return { w, b, outDim: wInfo.shape[0]!, inDim: wInfo.shape[1]! };
    };

    const loadConv = async (
      st: SafetensorsFile,
      prefix: string,
      hasBias = true,
    ): Promise<GpuConv> => {
      const wInfo = st.tensors.get(`${prefix}.weight`);
      if (!wInfo) throw new Error(`[DiffusionEngine] Missing conv: ${prefix}.weight`);
      const wRaw = await readSafetensorBytes(st, wInfo);
      const { packed } = packConv2dOhwiF16U32(wRaw, wInfo);
      const w = allocUpload(packed);
      const b = hasBias && st.tensors.has(`${prefix}.bias`) ? await loadF32(st, `${prefix}.bias`) : null;
      return { w, b, cOut: wInfo.shape[0]!, cIn: wInfo.shape[1]!, kH: wInfo.shape[2]! };
    };

    const loadNorm = async (st: SafetensorsFile, prefix: string): Promise<GpuNorm> => ({
      w: await loadF32(st, `${prefix}.weight`),
      b: await loadF32(st, `${prefix}.bias`),
    });

    try {
      onProgress?.(2, "INITIALIZING CLIP BPE TOKENIZER...");
      const tokenizer = new ClipTokenizer(sources.vocabJson, sources.mergesText, 0);

      // 1. Stream OpenCLIP ViT-H/14 Text Encoder (~649 MB FP16)
      onProgress?.(5, "STREAMING OPENCLIP VIT-H TEXT ENCODER...");
      const clipSt = await parseSafetensorsFromSource(sources.textEncoder);
      const tokEmbInfo = clipSt.tensors.get("text_model.embeddings.token_embedding.weight")!;
      const posEmbInfo = clipSt.tensors.get("text_model.embeddings.position_embedding.weight")!;
      const clipTokEmb = allocUpload(packLinearF16U32(await readSafetensorBytes(clipSt, tokEmbInfo), tokEmbInfo));
      const clipPosEmb = allocUpload(packLinearF16U32(await readSafetensorBytes(clipSt, posEmbInfo), posEmbInfo));

      const clipLayers: ClipLayerW[] = [];
      for (let i = 0; i < 23; i++) {
        if (i % 4 === 0) {
          onProgress?.(6 + (i / 23) * 20, `STREAMING CLIP LAYER ${i + 1}/23 (${(vramBytes / 1073741824).toFixed(2)} GiB)...`);
        }
        const p = `text_model.encoder.layers.${i}`;
        clipLayers.push({
          ln1: await loadNorm(clipSt, `${p}.layer_norm1`),
          q: await loadLinear(clipSt, `${p}.self_attn.q_proj`, true),
          k: await loadLinear(clipSt, `${p}.self_attn.k_proj`, true),
          v: await loadLinear(clipSt, `${p}.self_attn.v_proj`, true),
          out: await loadLinear(clipSt, `${p}.self_attn.out_proj`, true),
          ln2: await loadNorm(clipSt, `${p}.layer_norm2`),
          fc1: await loadLinear(clipSt, `${p}.mlp.fc1`, true),
          fc2: await loadLinear(clipSt, `${p}.mlp.fc2`, true),
        });
      }
      const clipFinalLn = await loadNorm(clipSt, "text_model.final_layer_norm");

      // 2. Stream SD-Turbo UNet (~1.65 GB FP16)
      onProgress?.(28, "STREAMING SD-TURBO UNET (865M FP16)...");
      const unetSt = await parseSafetensorsFromSource(sources.unet);
      const unetTimeL1 = await loadLinear(unetSt, "time_embedding.linear_1", true);
      const unetTimeL2 = await loadLinear(unetSt, "time_embedding.linear_2", true);
      const unetConvIn = await loadConv(unetSt, "conv_in", true);

      const loadUnetResnet = async (p: string): Promise<UnetResnetW> => ({
        norm1: await loadNorm(unetSt, `${p}.norm1`),
        conv1: await loadConv(unetSt, `${p}.conv1`, true),
        timeProj: await loadLinear(unetSt, `${p}.time_emb_proj`, true),
        norm2: await loadNorm(unetSt, `${p}.norm2`),
        conv2: await loadConv(unetSt, `${p}.conv2`, true),
        shortcut: unetSt.tensors.has(`${p}.conv_shortcut.weight`)
          ? await loadConv(unetSt, `${p}.conv_shortcut`, true)
          : null,
      });

      const loadUnetAttn = async (p: string): Promise<UnetTransformerW> => {
        const tb = `${p}.transformer_blocks.0`;
        return {
          norm: await loadNorm(unetSt, `${p}.norm`),
          projIn: await loadLinear(unetSt, `${p}.proj_in`, true),
          ln1: await loadNorm(unetSt, `${tb}.norm1`),
          attn1Q: await loadLinear(unetSt, `${tb}.attn1.to_q`, false),
          attn1K: await loadLinear(unetSt, `${tb}.attn1.to_k`, false),
          attn1V: await loadLinear(unetSt, `${tb}.attn1.to_v`, false),
          attn1Out: await loadLinear(unetSt, `${tb}.attn1.to_out.0`, true),
          ln2: await loadNorm(unetSt, `${tb}.norm2`),
          attn2Q: await loadLinear(unetSt, `${tb}.attn2.to_q`, false),
          attn2K: await loadLinear(unetSt, `${tb}.attn2.to_k`, false),
          attn2V: await loadLinear(unetSt, `${tb}.attn2.to_v`, false),
          attn2Out: await loadLinear(unetSt, `${tb}.attn2.to_out.0`, true),
          ln3: await loadNorm(unetSt, `${tb}.norm3`),
          ff0: await loadLinear(unetSt, `${tb}.ff.net.0.proj`, true),
          ff2: await loadLinear(unetSt, `${tb}.ff.net.2`, true),
          projOut: await loadLinear(unetSt, `${p}.proj_out`, true),
        };
      };

      const unetDown: UnetDownBlockW[] = [];
      for (let b = 0; b < 4; b++) {
        onProgress?.(30 + b * 7, `STREAMING UNET DOWN BLOCK ${b + 1}/4 (${(vramBytes / 1073741824).toFixed(2)} GiB)...`);
        const p = `down_blocks.${b}`;
        const hasAttn = b < 3;
        const resnets = [await loadUnetResnet(`${p}.resnets.0`), await loadUnetResnet(`${p}.resnets.1`)];
        const attentions = hasAttn
          ? [await loadUnetAttn(`${p}.attentions.0`), await loadUnetAttn(`${p}.attentions.1`)]
          : [];
        const downsample = b < 3 ? await loadConv(unetSt, `${p}.downsamplers.0.conv`, true) : null;
        unetDown.push({ resnets, attentions, downsample });
      }

      onProgress?.(58, `STREAMING UNET MID BLOCK (${(vramBytes / 1073741824).toFixed(2)} GiB)...`);
      const unetMidRes0 = await loadUnetResnet("mid_block.resnets.0");
      const unetMidAttn = await loadUnetAttn("mid_block.attentions.0");
      const unetMidRes1 = await loadUnetResnet("mid_block.resnets.1");

      const unetUp: UnetUpBlockW[] = [];
      for (let b = 0; b < 4; b++) {
        onProgress?.(62 + b * 7, `STREAMING UNET UP BLOCK ${b + 1}/4 (${(vramBytes / 1073741824).toFixed(2)} GiB)...`);
        const p = `up_blocks.${b}`;
        const hasAttn = b > 0;
        const resnets = [
          await loadUnetResnet(`${p}.resnets.0`),
          await loadUnetResnet(`${p}.resnets.1`),
          await loadUnetResnet(`${p}.resnets.2`),
        ];
        const attentions = hasAttn
          ? [
              await loadUnetAttn(`${p}.attentions.0`),
              await loadUnetAttn(`${p}.attentions.1`),
              await loadUnetAttn(`${p}.attentions.2`),
            ]
          : [];
        const upsample = b < 3 ? await loadConv(unetSt, `${p}.upsamplers.0.conv`, true) : null;
        unetUp.push({ resnets, attentions, upsample });
      }
      const unetNormOut = await loadNorm(unetSt, "conv_norm_out");
      const unetConvOut = await loadConv(unetSt, "conv_out", true);

      // 3. Stream TAESD Tiny Decoder (4.7 MB -> instant live step preview!)
      onProgress?.(90, "STREAMING TAESD REAL-TIME DECODER...");
      const taesdSt = await parseSafetensorsFromSource(sources.taesd);
      const loadTaesdBlock = async (idx: number): Promise<TaesdBlockW> => ({
        c0: await loadConv(taesdSt, `${idx}.conv.0`, true),
        c2: await loadConv(taesdSt, `${idx}.conv.2`, true),
        c4: await loadConv(taesdSt, `${idx}.conv.4`, true),
      });
      const taesdConvIn = await loadConv(taesdSt, "1", true);
      const taesdStage0 = [await loadTaesdBlock(3), await loadTaesdBlock(4), await loadTaesdBlock(5)];
      const taesdUp0 = await loadConv(taesdSt, "7", false);
      const taesdStage1 = [await loadTaesdBlock(8), await loadTaesdBlock(9), await loadTaesdBlock(10)];
      const taesdUp1 = await loadConv(taesdSt, "12", false);
      const taesdStage2 = [await loadTaesdBlock(13), await loadTaesdBlock(14), await loadTaesdBlock(15)];
      const taesdUp2 = await loadConv(taesdSt, "17", false);
      const taesdStage3 = [await loadTaesdBlock(18)];
      const taesdConvOut = await loadConv(taesdSt, "19", true);

      // 4. Optional Full AutoencoderKL VAE Decoder (~95 MB FP16)
      let vaeDecoder: DiffusionEngine["vaeDecoder"] = null;
      if (sources.vae) {
        onProgress?.(94, "STREAMING AUTOENCODERKL VAE DECODER...");
        const vaeSt = await parseSafetensorsFromSource(sources.vae);
        const loadVaeResnet = async (p: string): Promise<VaeResnetW> => ({
          norm1: await loadNorm(vaeSt, `${p}.norm1`),
          conv1: await loadConv(vaeSt, `${p}.conv1`, true),
          norm2: await loadNorm(vaeSt, `${p}.norm2`),
          conv2: await loadConv(vaeSt, `${p}.conv2`, true),
          shortcut: vaeSt.tensors.has(`${p}.conv_shortcut.weight`)
            ? await loadConv(vaeSt, `${p}.conv_shortcut`, true)
            : null,
        });
        const upBlocks: { resnets: VaeResnetW[]; upsample: GpuConv | null }[] = [];
        for (let b = 0; b < 4; b++) {
          const p = `decoder.up_blocks.${b}`;
          upBlocks.push({
            resnets: [
              await loadVaeResnet(`${p}.resnets.0`),
              await loadVaeResnet(`${p}.resnets.1`),
              await loadVaeResnet(`${p}.resnets.2`),
            ],
            upsample: b < 3 ? await loadConv(vaeSt, `${p}.upsamplers.0.conv`, true) : null,
          });
        }
        vaeDecoder = {
          postQuant: await loadConv(vaeSt, "post_quant_conv", true),
          convIn: await loadConv(vaeSt, "decoder.conv_in", true),
          midRes0: await loadVaeResnet("decoder.mid_block.resnets.0"),
          midAttnNorm: await loadNorm(vaeSt, "decoder.mid_block.attentions.0.group_norm"),
          midAttnQ: await loadLinear(vaeSt, "decoder.mid_block.attentions.0.to_q", true),
          midAttnK: await loadLinear(vaeSt, "decoder.mid_block.attentions.0.to_k", true),
          midAttnV: await loadLinear(vaeSt, "decoder.mid_block.attentions.0.to_v", true),
          midAttnOut: await loadLinear(vaeSt, "decoder.mid_block.attentions.0.to_out.0", true),
          midRes1: await loadVaeResnet("decoder.mid_block.resnets.1"),
          upBlocks,
          normOut: await loadNorm(vaeSt, "decoder.conv_norm_out"),
          convOut: await loadConv(vaeSt, "decoder.conv_out", true),
        };
      }

      onProgress?.(100, "DIFFUSION ENGINE READY");
      return new DiffusionEngine({
        ctx,
        tokenizer,
        ownedBufs,
        vramBytes,
        clipTokEmb,
        clipPosEmb,
        clipLayers,
        clipFinalLn,
        unetTimeL1,
        unetTimeL2,
        unetConvIn,
        unetDown,
        unetMidRes0,
        unetMidAttn,
        unetMidRes1,
        unetUp,
        unetNormOut,
        unetConvOut,
        taesdConvIn,
        taesdStage0,
        taesdUp0,
        taesdStage1,
        taesdUp1,
        taesdStage2,
        taesdUp2,
        taesdStage3,
        taesdConvOut,
        vaeDecoder,
      });
    } catch (err) {
      for (const b of ownedBufs) ctx.bufferPool.release(b);
      throw err;
    }
  }

  private getIR(
    cacheKey: string,
    inspectId: string,
    stage: DiffusionKernelEntry["stage"],
    workgroups: [number, number, number],
    build: () => CompiledKernelIR,
  ): CompiledKernelIR {
    let ir = this.irCache.get(cacheKey);
    if (!ir) {
      ir = build();
      this.irCache.set(cacheKey, ir);
    }
    if (!this.inspectorEntries.has(inspectId)) {
      this.inspectorEntries.set(inspectId, {
        id: inspectId,
        name: ir.optimizedIR.name,
        stage,
        workgroups,
        wgsl: ir.wgsl,
        irText: ir.irText,
        passes: ir.passes,
      });
    }
    return ir;
  }

  getKernelInspection(): DiffusionKernelEntry[] {
    return Array.from(this.inspectorEntries.values());
  }

  // Helper to emit a Linear dispatch
  private pushLinear(
    dispatches: DispatchSpec[],
    out: ManagedBuffer,
    x: ManagedBuffer,
    lin: GpuLinear,
    M: number,
    stage: DiffusionKernelEntry["stage"],
    act: LinearAct = "none",
  ) {
    const wg = grid2D(M, lin.outDim, 64, 128);
    const hasB = lin.b !== null;
    const ir = this.getIR(
      `lin_${M}_${lin.inDim}_${lin.outDim}_${hasB}_${act}`,
      `${stage}_linear_${act}`,
      stage,
      wg,
      () => compileF16LinearIR(M, lin.inDim, lin.outDim, hasB, act),
    );
    const bufs = lin.b ? [out, x, lin.w, lin.b] : [out, x, lin.w];
    dispatches.push({ key: ir.wgsl, wgsl: ir.wgsl, buffers: bufs, workgroups: wg, label: `${stage}_lin` });
  }

  private pushConv(
    dispatches: DispatchSpec[],
    out: ManagedBuffer,
    x: ManagedBuffer,
    conv: GpuConv,
    H: number,
    W: number,
    stage: DiffusionKernelEntry["stage"],
    stride = 1,
    reluOut = false,
    skipBuf: ManagedBuffer | null = null,
  ) {
    if (conv.kH === 1 && stride === 1 && !reluOut && !skipBuf) {
      this.pushLinear(
        dispatches,
        out,
        x,
        { w: conv.w, b: conv.b, inDim: conv.cIn, outDim: conv.cOut },
        H * W,
        stage,
        "none",
      );
      return;
    }
    if (conv.kH !== 3) {
      throw new Error(`[DiffusionEngine] Unsupported conv kernel size kH=${conv.kH} with stride=${stride}`);
    }
    const hOut = stride === 1 ? H : Math.floor((H + 1) / 2);
    const wOut = stride === 1 ? W : Math.floor((W + 1) / 2);
    const bn = conv.cOut <= 64 ? 64 : 128;
    const wg = grid2D(hOut * wOut, conv.cOut, 64, bn);
    const hasB = conv.b !== null;
    const hasSkip = skipBuf !== null;
    const ir = this.getIR(
      `conv3_${H}_${W}_${conv.cIn}_${conv.cOut}_s${stride}_b${hasB}_r${reluOut}_sk${hasSkip}`,
      `${stage}_conv3x3_s${stride}`,
      stage,
      wg,
      () => compileF16Conv2d3x3IR(H, W, conv.cIn, conv.cOut, stride, hasB, reluOut, hasSkip),
    );
    const bufs: ManagedBuffer[] = [out, x, conv.w];
    if (conv.b) bufs.push(conv.b);
    if (skipBuf) bufs.push(skipBuf);
    dispatches.push({ key: ir.wgsl, wgsl: ir.wgsl, buffers: bufs, workgroups: wg, label: `${stage}_conv` });
  }

  private pushGroupNorm(
    dispatches: DispatchSpec[],
    out: ManagedBuffer,
    x: ManagedBuffer,
    norm: GpuNorm,
    HW: number,
    C: number,
    stage: DiffusionKernelEntry["stage"],
    applySilu: boolean,
  ) {
    const wg: [number, number, number] = [32, 1, 1];
    const ir = this.getIR(
      `gn_${HW}_${C}_${applySilu}`,
      `${stage}_gn_${applySilu ? "silu" : "raw"}`,
      stage,
      wg,
      () => compileGroupNormIR(HW, C, 32, 1e-5, applySilu),
    );
    dispatches.push({ key: ir.wgsl, wgsl: ir.wgsl, buffers: [out, x, norm.w, norm.b], workgroups: wg, label: `${stage}_gn` });
  }

  private pushLayerNorm(
    dispatches: DispatchSpec[],
    out: ManagedBuffer,
    x: ManagedBuffer,
    norm: GpuNorm,
    M: number,
    C: number,
    stage: DiffusionKernelEntry["stage"],
  ) {
    const wg: [number, number, number] = [M, 1, 1];
    const ir = this.getIR(`ln_${M}_${C}`, `${stage}_ln`, stage, wg, () => compileLayerNormIR(M, C, 1e-5));
    dispatches.push({ key: ir.wgsl, wgsl: ir.wgsl, buffers: [out, x, norm.w, norm.b], workgroups: wg, label: `${stage}_ln` });
  }

  private pushAdd(
    dispatches: DispatchSpec[],
    out: ManagedBuffer,
    a: ManagedBuffer,
    b: ManagedBuffer,
    total: number,
    stage: DiffusionKernelEntry["stage"],
  ) {
    const count = total % 4 === 0 ? total / 4 : total;
    const wg = grid1DWrap(count);
    const ir = this.getIR(`add_${total}`, `${stage}_add`, stage, wg, () => compileAddIR(total));
    dispatches.push({ key: ir.wgsl, wgsl: ir.wgsl, buffers: [out, a, b], workgroups: wg, label: `${stage}_add` });
  }

  /** Encode prompt via 23-layer OpenCLIP ViT-H/14 into `this.textCondBuf` (`[77, 1024]`). */
  async encodePrompt(
    prompt: string,
    profileGpu = false,
  ): Promise<{ tokenized: ClipTokenized; ms: number; gpuMs: number | null }> {
    const t0 = performance.now();
    const tokenized = this.tokenizer.encode(prompt);
    if (prompt === this.lastPrompt && this.lastTokenized) {
      return { tokenized: this.lastTokenized, ms: 0, gpuMs: 0 };
    }

    const temps: ManagedBuffer[] = [];
    const tmp = (floats: number): ManagedBuffer => {
      const b = this.ctx.bufferPool.acquire(floats * 4);
      temps.push(b);
      return b;
    };

    try {
      this.ctx.bufferPool.upload(this.tokenIdsBuf, tokenized.ids);
      const M = 77;
      const D = 1024;
      const xBuf = tmp(M * D);
      const lnBuf = tmp(M * D);
      const qBuf = tmp(M * D);
      const kBuf = tmp(M * D);
      const vBuf = tmp(M * D);
      const attnBuf = tmp(M * D);
      const mlpBuf = tmp(M * 4096);

      const dispatches: DispatchSpec[] = [];
      const embWg = grid1D(M * D);
      const embIr = this.getIR("clip_emb", "clip_embed", "clip", embWg, () => compileClipEmbedIR(M, D));
      dispatches.push({
        key: embIr.wgsl,
        wgsl: embIr.wgsl,
        buffers: [xBuf, this.tokenIdsBuf, this.clipTokEmb, this.clipPosEmb],
        workgroups: embWg,
        label: "clip_emb",
      });

      const sg = this.ctx.hasSubgroups;
      const attnWg: [number, number, number] = sg ? [Math.ceil(M / 4), 16, 1] : [Math.ceil(M / 64), 16, 1];
      const attnIr = this.getIR(`clip_attn_${sg}`, "clip_causal_attn", "clip", attnWg, () =>
        compileMultiHeadAttnIR(M, M, 16, 64, true, false, sg),
      );

      for (let i = 0; i < this.clipLayers.length; i++) {
        const L = this.clipLayers[i]!;
        this.pushLayerNorm(dispatches, lnBuf, xBuf, L.ln1, M, D, "clip");
        this.pushLinear(dispatches, qBuf, lnBuf, L.q, M, "clip", "none");
        this.pushLinear(dispatches, kBuf, lnBuf, L.k, M, "clip", "none");
        this.pushLinear(dispatches, vBuf, lnBuf, L.v, M, "clip", "none");
        dispatches.push({
          key: attnIr.wgsl,
          wgsl: attnIr.wgsl,
          buffers: [attnBuf, qBuf, kBuf, vBuf],
          workgroups: attnWg,
          label: `clip_l${i}_attn`,
        });
        this.pushLinear(dispatches, xBuf, attnBuf, L.out, M, "clip", "add_residual");
        this.pushLayerNorm(dispatches, lnBuf, xBuf, L.ln2, M, D, "clip");
        this.pushLinear(dispatches, mlpBuf, lnBuf, L.fc1, M, "clip", "gelu");
        this.pushLinear(dispatches, xBuf, mlpBuf, L.fc2, M, "clip", "add_residual");
      }

      this.pushLayerNorm(dispatches, this.textCondBuf, xBuf, this.clipFinalLn, M, D, "clip");

      const res = await this.ctx.executor.runBatch(dispatches, profileGpu);
      this.lastPrompt = prompt;
      this.lastTokenized = tokenized;
      return { tokenized, ms: performance.now() - t0, gpuMs: res.gpuTimeMs ?? null };
    } finally {
      for (const b of temps) this.ctx.bufferPool.release(b);
    }
  }

  /** Run 1 full UNet forward pass (`[64, 64, 4]` -> `[64, 64, 4]` predicted noise + `[77, 16, 16]` heatmap). */
  private async runUnetStep(
    latentInput: Float32Array,
    timestep: number,
    profileGpu: boolean,
  ): Promise<{ eps: Float32Array; crossAttnMap16: Float32Array; ms: number; gpuMs: number | null; breakdown: Record<string, number> }> {
    const t0 = performance.now();
    const temps: ManagedBuffer[] = [];
    const tmp = (floats: number): ManagedBuffer => {
      const b = this.ctx.bufferPool.acquire(floats * 4);
      temps.push(b);
      return b;
    };

    try {
      const dispatches: DispatchSpec[] = [];

      // 1. Timestep embedding: sinusoidal[320] -> linear1(1280)+SiLU -> linear2(1280)+SiLU
      // (Every ResNet applies silu(tEmb) before time_emb_proj, so fusing SiLU into linear_2 is exact!)
      const sinBuf = tmp(320);
      this.ctx.bufferPool.upload(sinBuf, sinusoidalTimestepEmbedding(timestep, 320));
      const tHid = tmp(1280);
      const tEmb = tmp(1280);
      this.pushLinear(dispatches, tHid, sinBuf, this.unetTimeL1, 1, "unet", "silu");
      this.pushLinear(dispatches, tEmb, tHid, this.unetTimeL2, 1, "unet", "silu");

    // 2. Input latent -> conv_in -> [64, 64, 320]
    const zInBuf = tmp(64 * 64 * 4);
    this.ctx.bufferPool.upload(zInBuf, latentInput);
    let h = tmp(64 * 64 * 320);
    this.pushConv(dispatches, h, zInBuf, this.unetConvIn, 64, 64, "unet", 1);

    const skips: { buf: ManagedBuffer; C: number }[] = [{ buf: h, C: 320 }];

    const runResnet = (x: ManagedBuffer, r: UnetResnetW, H: number, W: number): ManagedBuffer => {
      const HW = H * W;
      const cIn = r.conv1.cIn;
      const cOut = r.conv1.cOut;
      const n1 = tmp(HW * cIn);
      this.pushGroupNorm(dispatches, n1, x, r.norm1, HW, cIn, "unet", true);
      const c1 = tmp(HW * cOut);
      this.pushConv(dispatches, c1, n1, r.conv1, H, W, "unet", 1);
      const tProj = tmp(cOut);
      this.pushLinear(dispatches, tProj, tEmb, r.timeProj, 1, "unet", "none");
      const c1t = tmp(HW * cOut);
      const addTWg = grid1D(HW * cOut);
      const addTIr = this.getIR(`addT_${HW}_${cOut}`, "unet_add_time", "unet", addTWg, () =>
        compileAddTimeEmbIR(HW, cOut),
      );
      dispatches.push({ key: addTIr.wgsl, wgsl: addTIr.wgsl, buffers: [c1t, c1, tProj], workgroups: addTWg, label: "unet_add_t" });
      const n2 = tmp(HW * cOut);
      this.pushGroupNorm(dispatches, n2, c1t, r.norm2, HW, cOut, "unet", true);
      const c2 = tmp(HW * cOut);
      this.pushConv(dispatches, c2, n2, r.conv2, H, W, "unet", 1);

      let skip = x;
      if (r.shortcut) {
        skip = tmp(HW * cOut);
        this.pushConv(dispatches, skip, x, r.shortcut, H, W, "unet", 1);
      }
      const out = tmp(HW * cOut);
      this.pushAdd(dispatches, out, c2, skip, HW * cOut, "unet");
      return out;
    };

    const runTransformer = (
      x: ManagedBuffer,
      tr: UnetTransformerW,
      H: number,
      W: number,
      nHeads: number,
      captureHeatmap: boolean,
    ): ManagedBuffer => {
      const HW = H * W;
      const C = tr.projIn.outDim;
      const headDim = C / nHeads;
      const gn = tmp(HW * C);
      this.pushGroupNorm(dispatches, gn, x, tr.norm, HW, C, "unet", false);
      const hidden = tmp(HW * C);
      this.pushLinear(dispatches, hidden, gn, tr.projIn, HW, "unet", "none");

      // Self-Attention (attn1)
      const ln1 = tmp(HW * C);
      this.pushLayerNorm(dispatches, ln1, hidden, tr.ln1, HW, C, "unet");
      const q1 = tmp(HW * C);
      const k1 = tmp(HW * C);
      const v1 = tmp(HW * C);
      this.pushLinear(dispatches, q1, ln1, tr.attn1Q, HW, "unet", "none");
      this.pushLinear(dispatches, k1, ln1, tr.attn1K, HW, "unet", "none");
      this.pushLinear(dispatches, v1, ln1, tr.attn1V, HW, "unet", "none");
      const a1 = tmp(HW * C);
      const sg = this.ctx.hasSubgroups && headDim === 64;
      const saWg: [number, number, number] = sg ? [Math.ceil(HW / 4), nHeads, 1] : [Math.ceil(HW / 64), nHeads, 1];
      const saIr = this.getIR(`sa_${HW}_${nHeads}_${headDim}_${sg}`, "unet_self_attn", "unet", saWg, () =>
        compileMultiHeadAttnIR(HW, HW, nHeads, headDim, false, false, sg),
      );
      dispatches.push({ key: saIr.wgsl, wgsl: saIr.wgsl, buffers: [a1, q1, k1, v1], workgroups: saWg, label: "unet_sa" });
      this.pushLinear(dispatches, hidden, a1, tr.attn1Out, HW, "unet", "add_residual");

      // Cross-Attention (attn2) with textCondBuf [77, 1024]
      const ln2 = tmp(HW * C);
      this.pushLayerNorm(dispatches, ln2, hidden, tr.ln2, HW, C, "unet");
      const q2 = tmp(HW * C);
      const k2 = tmp(77 * C);
      const v2 = tmp(77 * C);
      this.pushLinear(dispatches, q2, ln2, tr.attn2Q, HW, "unet", "none");
      this.pushLinear(dispatches, k2, this.textCondBuf, tr.attn2K, 77, "unet", "none");
      this.pushLinear(dispatches, v2, this.textCondBuf, tr.attn2V, 77, "unet", "none");
      const a2 = tmp(HW * C);
      const caSg = sg && !captureHeatmap;
      const caWg: [number, number, number] = caSg ? [Math.ceil(HW / 4), nHeads, 1] : [Math.ceil(HW / 64), nHeads, 1];
      const caIr = this.getIR(
        `ca_${HW}_${nHeads}_${headDim}_${captureHeatmap}_${caSg}`,
        captureHeatmap ? "unet_cross_attn_heatmap" : "unet_cross_attn",
        "unet",
        caWg,
        () => compileMultiHeadAttnIR(HW, 77, nHeads, headDim, false, captureHeatmap, caSg),
      );
      const caBufs = captureHeatmap ? [a2, q2, k2, v2, this.crossAttnMap16Buf] : [a2, q2, k2, v2];
      dispatches.push({ key: caIr.wgsl, wgsl: caIr.wgsl, buffers: caBufs, workgroups: caWg, label: "unet_ca" });
      this.pushLinear(dispatches, hidden, a2, tr.attn2Out, HW, "unet", "add_residual");

      // FeedForward GEGLU
      const ln3 = tmp(HW * C);
      this.pushLayerNorm(dispatches, ln3, hidden, tr.ln3, HW, C, "unet");
      const ffHalf = tr.ff0.outDim / 2;
      const ffRaw = tmp(HW * tr.ff0.outDim);
      this.pushLinear(dispatches, ffRaw, ln3, tr.ff0, HW, "unet", "none");
      const ffAct = tmp(HW * ffHalf);
      const geWg = grid1D(HW * ffHalf);
      const geIr = this.getIR(`geglu_${HW}_${ffHalf}`, "unet_geglu", "unet", geWg, () =>
        compileGeGluIR(HW, ffHalf),
      );
      dispatches.push({ key: geIr.wgsl, wgsl: geIr.wgsl, buffers: [ffAct, ffRaw], workgroups: geWg, label: "unet_geglu" });
      this.pushLinear(dispatches, hidden, ffAct, tr.ff2, HW, "unet", "add_residual");

      // proj_out + residual
      const out = tmp(HW * C);
      this.pushLinear(dispatches, out, hidden, tr.projOut, HW, "unet", "none");
      const finalOut = tmp(HW * C);
      this.pushAdd(dispatches, finalOut, out, x, HW * C, "unet");
      return finalOut;
    };

    // 3. Down Blocks
    const downHeads = [5, 10, 20, 20];
    let curH = 64;
    let curW = 64;
    for (let b = 0; b < 4; b++) {
      const blk = this.unetDown[b]!;
      for (let i = 0; i < blk.resnets.length; i++) {
        h = runResnet(h, blk.resnets[i]!, curH, curW);
        if (blk.attentions[i]) {
          h = runTransformer(h, blk.attentions[i]!, curH, curW, downHeads[b]!, false);
        }
        skips.push({ buf: h, C: blk.resnets[i]!.conv1.cOut });
      }
      if (blk.downsample) {
        const nextH = curH / 2;
        const nextW = curW / 2;
        const ds = tmp(nextH * nextW * blk.downsample.cOut);
        this.pushConv(dispatches, ds, h, blk.downsample, curH, curW, "unet", 2);
        h = ds;
        curH = nextH;
        curW = nextW;
        skips.push({ buf: h, C: blk.downsample.cOut });
      }
    }

    // 4. Mid Block (8×8, C=1280, 20 heads)
    h = runResnet(h, this.unetMidRes0, curH, curW);
    h = runTransformer(h, this.unetMidAttn, curH, curW, 20, false);
    h = runResnet(h, this.unetMidRes1, curH, curW);

    // 5. Up Blocks (capture live 16×16 Cross-Attention Token Heatmap at up_blocks.1.attentions.1!)
    const upHeads = [20, 20, 10, 5];
    let curC = 1280;
    for (let b = 0; b < 4; b++) {
      const blk = this.unetUp[b]!;
      for (let i = 0; i < blk.resnets.length; i++) {
        const skip = skips.pop()!;
        const catC = curC + skip.C;
        const cat = tmp(curH * curW * catC);
        const catWg = grid1D(curH * curW * catC);
        const catIr = this.getIR(`cat_${curH * curW}_${curC}_${skip.C}`, "unet_concat_skip", "unet", catWg, () =>
          compileConcatChannelsIR(curH * curW, curC, skip.C),
        );
        dispatches.push({ key: catIr.wgsl, wgsl: catIr.wgsl, buffers: [cat, h, skip.buf], workgroups: catWg, label: "unet_cat" });
        h = runResnet(cat, blk.resnets[i]!, curH, curW);
        curC = blk.resnets[i]!.conv1.cOut;
        if (blk.attentions[i]) {
          const captureMap = b === 1 && i === 1; // 16×16 resolution, richest semantic token attention!
          h = runTransformer(h, blk.attentions[i]!, curH, curW, upHeads[b]!, captureMap);
        }
      }
      if (blk.upsample) {
        const upRaw = tmp(curH * 2 * curW * 2 * curC);
        const upWg = grid1D((curH * 2 * curW * 2 * curC) / 4);
        const upIr = this.getIR(`up2x_${curH}_${curW}_${curC}`, "unet_upsample2x", "unet", upWg, () =>
          compileUpsample2xIR(curH, curW, curC),
        );
        dispatches.push({ key: upIr.wgsl, wgsl: upIr.wgsl, buffers: [upRaw, h], workgroups: upWg, label: "unet_up2x" });
        curH *= 2;
        curW *= 2;
        const upConv = tmp(curH * curW * blk.upsample.cOut);
        this.pushConv(dispatches, upConv, upRaw, blk.upsample, curH, curW, "unet", 1);
        h = upConv;
        curC = blk.upsample.cOut;
      }
    }

    // 6. Output head: GroupNorm(32) + SiLU -> Conv3x3(320 -> 4)
    const outNorm = tmp(64 * 64 * 320);
    this.pushGroupNorm(dispatches, outNorm, h, this.unetNormOut, 64 * 64, 320, "unet", true);
    const epsBuf = tmp(64 * 64 * 4);
    this.pushConv(dispatches, epsBuf, outNorm, this.unetConvOut, 64, 64, "unet", 1);

      const res = await this.ctx.executor.runBatch(dispatches, profileGpu);
      const breakdown: Record<string, number> = {};
      if (profileGpu && res.perKernelGpuMs) {
        for (let i = 0; i < dispatches.length; i++) {
          const lbl = dispatches[i]!.label ?? "other";
          breakdown[lbl] = (breakdown[lbl] ?? 0) + (res.perKernelGpuMs[i] ?? 0);
        }
      }
      const [eps, rawHeads] = await Promise.all([
        this.ctx.bufferPool.readFloat32(epsBuf, 64 * 64 * 4),
        this.ctx.bufferPool.readFloat32(this.crossAttnMap16Buf, 20 * 77 * 256),
      ]);
      // Average across all 20 heads into [77, 256] for crisp semantic token heatmaps!
      const crossAttnMap16 = new Float32Array(77 * 256);
      const planeSize = 77 * 256;
      const invHeads = 1 / 20;
      for (let hIdx = 0; hIdx < 20; hIdx++) {
        const hOff = hIdx * planeSize;
        for (let i = 0; i < planeSize; i++) {
          crossAttnMap16[i]! += rawHeads[hOff + i]! * invHeads;
        }
      }
      return { eps, crossAttnMap16, ms: performance.now() - t0, gpuMs: res.gpuTimeMs ?? null, breakdown };
    } finally {
      for (const b of temps) this.ctx.bufferPool.release(b);
    }
  }

  /** Fast TAESD decoder: `[64, 64, 4]` latent -> `512×512` RGBA in ~20ms! */
  async decodeTaesd(
    latent: Float32Array,
    profileGpu = false,
  ): Promise<{ rgba: Uint8ClampedArray; ms: number; gpuMs: number | null }> {
    const t0 = performance.now();
    const temps: ManagedBuffer[] = [];
    const tmp = (floats: number): ManagedBuffer => {
      const b = this.ctx.bufferPool.acquire(floats * 4);
      temps.push(b);
      return b;
    };
    try {
      const dispatches: DispatchSpec[] = [];

      const zIn = tmp(64 * 64 * 4);
      this.ctx.bufferPool.upload(zIn, latent);
      const zClamp = tmp(64 * 64 * 4);
      const clWg = grid1D(64 * 64 * 4);
      const clIr = this.getIR("taesd_clamp", "taesd_clamp", "vae", clWg, () => compileTaesdClampIR(64 * 64 * 4));
      dispatches.push({ key: clIr.wgsl, wgsl: clIr.wgsl, buffers: [zClamp, zIn], workgroups: clWg, label: "taesd_clamp" });

      let h = tmp(64 * 64 * 64);
      this.pushConv(dispatches, h, zClamp, this.taesdConvIn, 64, 64, "vae", 1, true);

      const runTaesdBlock = (x: ManagedBuffer, blk: TaesdBlockW, H: number, W: number): ManagedBuffer => {
        const t1 = tmp(H * W * 64);
        this.pushConv(dispatches, t1, x, blk.c0, H, W, "vae", 1, true);
        const t2 = tmp(H * W * 64);
        this.pushConv(dispatches, t2, t1, blk.c2, H, W, "vae", 1, true);
        const out = tmp(H * W * 64);
        this.pushConv(dispatches, out, t2, blk.c4, H, W, "vae", 1, true, x); // fused +skip + ReLU!
        return out;
      };

      const runUpsample = (x: ManagedBuffer, conv: GpuConv, H: number, W: number): ManagedBuffer => {
        const up = tmp(H * 2 * W * 2 * 64);
        const upWg = grid1DWrap((H * 2 * W * 2 * 64) / 4);
        const upIr = this.getIR(`up2x_${H}_${W}_64`, "vae_upsample2x", "vae", upWg, () => compileUpsample2xIR(H, W, 64));
        dispatches.push({ key: upIr.wgsl, wgsl: upIr.wgsl, buffers: [up, x], workgroups: upWg, label: "taesd_up" });
        const out = tmp(H * 2 * W * 2 * 64);
        this.pushConv(dispatches, out, up, conv, H * 2, W * 2, "vae", 1, false);
        return out;
      };

      for (const blk of this.taesdStage0) h = runTaesdBlock(h, blk, 64, 64);
      h = runUpsample(h, this.taesdUp0, 64, 64);
      for (const blk of this.taesdStage1) h = runTaesdBlock(h, blk, 128, 128);
      h = runUpsample(h, this.taesdUp1, 128, 128);
      for (const blk of this.taesdStage2) h = runTaesdBlock(h, blk, 256, 256);
      h = runUpsample(h, this.taesdUp2, 256, 256);
      for (const blk of this.taesdStage3) h = runTaesdBlock(h, blk, 512, 512);

      const rgbBuf = tmp(512 * 512 * 3);
      this.pushConv(dispatches, rgbBuf, h, this.taesdConvOut, 512, 512, "vae", 1, false);

      const res = await this.ctx.executor.runBatch(dispatches, profileGpu);
      const rgb = await this.ctx.bufferPool.readFloat32(rgbBuf, 512 * 512 * 3);
      const rgba = new Uint8ClampedArray(512 * 512 * 4);
      for (let i = 0; i < 512 * 512; i++) {
        rgba[i * 4 + 0] = Math.max(0, Math.min(255, Math.round(rgb[i * 3 + 0]! * 255)));
        rgba[i * 4 + 1] = Math.max(0, Math.min(255, Math.round(rgb[i * 3 + 1]! * 255)));
        rgba[i * 4 + 2] = Math.max(0, Math.min(255, Math.round(rgb[i * 3 + 2]! * 255)));
        rgba[i * 4 + 3] = 255;
      }
      return { rgba, ms: performance.now() - t0, gpuMs: res.gpuTimeMs ?? null };
    } finally {
      for (const b of temps) this.ctx.bufferPool.release(b);
    }
  }

  /** Full AutoencoderKL VAE Decoder: `[64, 64, 4]` -> crisp photorealistic `512×512` RGBA! */
  async decodeFullVae(
    latent: Float32Array,
    profileGpu = false,
  ): Promise<{ rgba: Uint8ClampedArray; ms: number; gpuMs: number | null }> {
    if (!this.vaeDecoder) return this.decodeTaesd(latent, profileGpu);
    const vae = this.vaeDecoder;
    const t0 = performance.now();
    const temps: ManagedBuffer[] = [];
    const tmp = (floats: number): ManagedBuffer => {
      const b = this.ctx.bufferPool.acquire(floats * 4);
      temps.push(b);
      return b;
    };
    try {
      const dispatches: DispatchSpec[] = [];

      const zIn = tmp(64 * 64 * 4);
      this.ctx.bufferPool.upload(zIn, latent);
      const zScaled = tmp(64 * 64 * 4);
      const scWg = grid1D(64 * 64 * 4);
      const scIr = this.getIR("vae_scale", "vae_scale", "vae", scWg, () =>
        compileScaleIR(64 * 64 * 4, 1.0 / 0.18215),
      );
      dispatches.push({ key: scIr.wgsl, wgsl: scIr.wgsl, buffers: [zScaled, zIn], workgroups: scWg, label: "vae_scale" });

      const pq = tmp(64 * 64 * 4);
      this.pushConv(dispatches, pq, zScaled, vae.postQuant, 64, 64, "vae", 1);
      let h = tmp(64 * 64 * 512);
      this.pushConv(dispatches, h, pq, vae.convIn, 64, 64, "vae", 1);

      const runVaeResnet = (x: ManagedBuffer, r: VaeResnetW, H: number, W: number): ManagedBuffer => {
        const HW = H * W;
        const n1 = tmp(HW * r.conv1.cIn);
        this.pushGroupNorm(dispatches, n1, x, r.norm1, HW, r.conv1.cIn, "vae", true);
        const c1 = tmp(HW * r.conv1.cOut);
        this.pushConv(dispatches, c1, n1, r.conv1, H, W, "vae", 1);
        const n2 = tmp(HW * r.conv1.cOut);
        this.pushGroupNorm(dispatches, n2, c1, r.norm2, HW, r.conv1.cOut, "vae", true);
        const c2 = tmp(HW * r.conv2.cOut);
        this.pushConv(dispatches, c2, n2, r.conv2, H, W, "vae", 1);
        let skip = x;
        if (r.shortcut) {
          skip = tmp(HW * r.conv2.cOut);
          this.pushConv(dispatches, skip, x, r.shortcut, H, W, "vae", 1);
        }
        const out = tmp(HW * r.conv2.cOut);
        this.pushAdd(dispatches, out, c2, skip, HW * r.conv2.cOut, "vae");
        return out;
      };

      // Mid block
      h = runVaeResnet(h, vae.midRes0, 64, 64);
      const mn = tmp(64 * 64 * 512);
      this.pushGroupNorm(dispatches, mn, h, vae.midAttnNorm, 64 * 64, 512, "vae", false);
      const mq = tmp(64 * 64 * 512);
      const mk = tmp(64 * 64 * 512);
      const mv = tmp(64 * 64 * 512);
      this.pushLinear(dispatches, mq, mn, vae.midAttnQ, 64 * 64, "vae", "none");
      this.pushLinear(dispatches, mk, mn, vae.midAttnK, 64 * 64, "vae", "none");
      this.pushLinear(dispatches, mv, mn, vae.midAttnV, 64 * 64, "vae", "none");
      const ma = tmp(64 * 64 * 512);
      const maWg: [number, number, number] = [4096, 1, 1];
      const sg = this.ctx.hasSubgroups;
      const maIr = this.getIR(`vae_mid_attn_${sg}`, "vae_mid_attn", "vae", maWg, () =>
        compileVaeMidAttnIR(4096, 512, sg),
      );
      dispatches.push({ key: maIr.wgsl, wgsl: maIr.wgsl, buffers: [ma, mq, mk, mv], workgroups: maWg, label: "vae_mid_attn" });
      this.pushLinear(dispatches, h, ma, vae.midAttnOut, 64 * 64, "vae", "add_residual");
      h = runVaeResnet(h, vae.midRes1, 64, 64);

      // Up blocks (64 -> 128 -> 256 -> 512)
      let curH = 64;
      let curW = 64;
      for (let b = 0; b < 4; b++) {
        const blk = vae.upBlocks[b]!;
        for (const r of blk.resnets) {
          h = runVaeResnet(h, r, curH, curW);
        }
        if (blk.upsample) {
          const c = blk.upsample.cIn;
          const up = tmp(curH * 2 * curW * 2 * c);
          const upWg = grid1DWrap((curH * 2 * curW * 2 * c) / 4);
          const upIr = this.getIR(`up2x_${curH}_${curW}_${c}`, "vae_upsample2x", "vae", upWg, () =>
            compileUpsample2xIR(curH, curW, c),
          );
          dispatches.push({ key: upIr.wgsl, wgsl: upIr.wgsl, buffers: [up, h], workgroups: upWg, label: "vae_up2x" });
          curH *= 2;
          curW *= 2;
          const uc = tmp(curH * curW * blk.upsample.cOut);
          this.pushConv(dispatches, uc, up, blk.upsample, curH, curW, "vae", 1);
          h = uc;
        }
      }

      const nOut = tmp(512 * 512 * 128);
      this.pushGroupNorm(dispatches, nOut, h, vae.normOut, 512 * 512, 128, "vae", true);
      const rgbBuf = tmp(512 * 512 * 3);
      this.pushConv(dispatches, rgbBuf, nOut, vae.convOut, 512, 512, "vae", 1);

      const res = await this.ctx.executor.runBatch(dispatches, profileGpu);
      const rgb = await this.ctx.bufferPool.readFloat32(rgbBuf, 512 * 512 * 3);
      const rgba = new Uint8ClampedArray(512 * 512 * 4);
      for (let i = 0; i < 512 * 512; i++) {
        rgba[i * 4 + 0] = Math.max(0, Math.min(255, Math.round((rgb[i * 3 + 0]! * 0.5 + 0.5) * 255)));
        rgba[i * 4 + 1] = Math.max(0, Math.min(255, Math.round((rgb[i * 3 + 1]! * 0.5 + 0.5) * 255)));
        rgba[i * 4 + 2] = Math.max(0, Math.min(255, Math.round((rgb[i * 3 + 2]! * 0.5 + 0.5) * 255)));
        rgba[i * 4 + 3] = 255;
      }
      return { rgba, ms: performance.now() - t0, gpuMs: res.gpuTimeMs ?? null };
    } finally {
      for (const b of temps) this.ctx.bufferPool.release(b);
    }
  }

  /**
   * End-to-end Text-to-Image Generation with live per-step callbacks & full internals!
   */
  async generate(
    prompt: string,
    opts: {
      steps?: number;
      seed?: number;
      decoder?: "taesd" | "vae";
      profileGpu?: boolean;
      onStep?: (step: DiffusionStepInternals) => void;
    } = {},
  ): Promise<DiffusionResult> {
    const tAll = performance.now();
    const steps = Math.max(1, Math.min(8, opts.steps ?? 2));
    const seed = opts.seed ?? 42;
    const decoder = opts.decoder ?? "taesd";
    const profileGpu = opts.profileGpu ?? false;

    const clipRes = await this.encodePrompt(prompt, profileGpu);
    const sched = buildEulerTrailingSchedule(steps);
    const latent = seededGaussianLatent(seed, 64 * 64 * 4, sched.initNoiseSigma);
    const scaledIn = new Float32Array(64 * 64 * 4);
    const predX0 = new Float32Array(64 * 64 * 4);

    let unetTotalMs = 0;
    let unetTotalGpuMs = 0;
    let hasGpuTs = false;
    let lastDecodeMs = 0;
    let lastDecodeGpuMs: number | null = null;
    let lastRgba!: Uint8ClampedArray;
    let lastMap!: Float32Array;
    let lastNoise!: Float32Array;
    const unetBreakdownMs: Record<string, number> = {};
    const stepHistory: DiffusionStepInternals[] = [];

    // Step 0: Decode initial pure Gaussian noise z_T (unit-variance scaled) so the trajectory starts from pure static!
    if (steps > 1) {
      const initSigma = sched.sigmas[0]!;
      const initInv = 1.0 / Math.sqrt(initSigma * initSigma + 1.0);
      for (let i = 0; i < latent.length; i++) scaledIn[i] = latent[i]! * initInv;
      const noiseDec = await this.decodeTaesd(scaledIn, false);
      const initLatentCopy = scaledIn.slice();
      const initStep: DiffusionStepInternals = {
        stepIndex: 0,
        totalSteps: steps,
        isInitNoise: true,
        timestep: 1000,
        sigma: initSigma,
        unetMs: 0,
        unetGpuMs: 0,
        decodeMs: noiseDec.ms,
        latentX0: initLatentCopy,
        latentZt: initLatentCopy,
        predNoise: new Float32Array(64 * 64 * 4),
        rgba: noiseDec.rgba,
        rgbaZt: noiseDec.rgba,
        crossAttnMap16: new Float32Array(77 * 256),
      };
      stepHistory.push(initStep);
      opts.onStep?.(initStep);
    }

    for (let s = 0; s < steps; s++) {
      const sigma = sched.sigmas[s]!;
      const sigmaNext = sched.sigmas[s + 1]!;
      const invScale = 1.0 / Math.sqrt(sigma * sigma + 1.0);
      for (let i = 0; i < latent.length; i++) {
        scaledIn[i] = latent[i]! * invScale;
      }

      const uRes = await this.runUnetStep(scaledIn, sched.timesteps[s]!, profileGpu);
      unetTotalMs += uRes.ms;
      if (uRes.gpuMs != null) {
        unetTotalGpuMs += uRes.gpuMs;
        hasGpuTs = true;
      }
      for (const [k, v] of Object.entries(uRes.breakdown)) {
        unetBreakdownMs[k] = (unetBreakdownMs[k] ?? 0) + v;
      }

      // Euler step: pred_x0 = z - sigma * eps; z_next = z + eps * (sigmaNext - sigma)
      const dt = sigmaNext - sigma;
      const nextZtScaled = new Float32Array(64 * 64 * 4);
      const nextInv = 1.0 / Math.sqrt(sigmaNext * sigmaNext + 1.0);
      for (let i = 0; i < latent.length; i++) {
        const eps = uRes.eps[i]!;
        predX0[i] = latent[i]! - sigma * eps;
        latent[i] = latent[i]! + eps * dt;
        nextZtScaled[i] = latent[i]! * nextInv;
      }
      lastNoise = uRes.eps;
      lastMap = uRes.crossAttnMap16;

      // Live decode: on final step z_next === pred_x0 (1 decode!); on intermediate steps decode z_next + pred_x0
      const isFinal = s === steps - 1;
      const useFull = decoder === "vae" && isFinal && this.vaeDecoder !== null;
      const decX0 = useFull
        ? await this.decodeFullVae(predX0, profileGpu)
        : await this.decodeTaesd(predX0, profileGpu && isFinal);
      const decZt = isFinal ? decX0 : await this.decodeTaesd(nextZtScaled, false);

      lastDecodeMs = decX0.ms;
      lastDecodeGpuMs = decX0.gpuMs;
      lastRgba = decX0.rgba;

      const stepInfo: DiffusionStepInternals = {
        stepIndex: s + 1,
        totalSteps: steps,
        timestep: sched.timesteps[s]!,
        sigma: sigmaNext,
        unetMs: uRes.ms,
        unetGpuMs: uRes.gpuMs,
        decodeMs: decX0.ms,
        latentX0: predX0.slice(),
        latentZt: nextZtScaled,
        predNoise: uRes.eps,
        rgba: decX0.rgba,
        rgbaZt: decZt.rgba,
        crossAttnMap16: uRes.crossAttnMap16,
      };
      stepHistory.push(stepInfo);
      opts.onStep?.(stepInfo);
    }

    return {
      prompt,
      seed,
      steps,
      decoder,
      tokenized: clipRes.tokenized,
      rgba: lastRgba,
      width: 512,
      height: 512,
      clipMs: clipRes.ms,
      clipGpuMs: clipRes.gpuMs,
      unetTotalMs,
      unetTotalGpuMs: hasGpuTs ? unetTotalGpuMs : null,
      unetBreakdownMs: profileGpu ? unetBreakdownMs : undefined,
      decodeMs: lastDecodeMs,
      decodeGpuMs: lastDecodeGpuMs,
      totalMs: performance.now() - tAll,
      stepHistory,
      crossAttnMap16: lastMap,
      finalLatent: latent,
      finalNoise: lastNoise,
    };
  }

  dispose(): void {
    for (const b of this.ownedBufs) {
      this.ctx.bufferPool.release(b);
    }
    this.ownedBufs.length = 0;
  }
}
