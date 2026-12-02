/**
 * TensorScript v2 WebGPU protein folding engine: SimpleFold-100M (apple/ml-simplefold), a
 * flow-matching DiT that turns Gaussian noise into all-atom protein coordinates.
 *
 *   atoms [N]  --fourier/proj--> atom encoder (1 windowed-attention DiT block, dim 256)
 *              --mean pool-----> residues [M] + ESM2 embedding
 *              --trunk---------> 8 DiT blocks (dim 768, 12 heads, axial RoPE, QK-norm, SwiGLU)
 *              --broadcast-----> atom decoder (1 windowed DiT block) --> velocity [N, 3]
 *
 * Everything that does not depend on the noisy coordinates is hoisted out of the sampling loop:
 *   - per sequence: atom feature projection, ESM projection, RoPE tables
 *   - per schedule: the timestep MLP and every block's adaLN modulation, precomputed for all
 *     sampler steps into `[steps, modDim]` tables and indexed on the GPU by a step counter
 */
import {
  compileF16LinearIR,
  compileLayerNormIR,
  compileLinearSplitReduceIR,
  type LinearAct,
  type LinearGate,
  planLinear,
  type Rows,
} from "../diffusion/kernels.js";
import {
  decodeSafetensorF32,
  f16ViewOf,
  packLinearTiledF16U32,
  readSafetensorBytes,
  type SafetensorInfo,
  type SafetensorsFile,
} from "../diffusion/safetensors.js";
import type { CompiledKernelIR, KPassName } from "../ir/kernelIr.js";
import type { GgufSource } from "../llm/gguf.js";
import type { ManagedBuffer } from "../runtime/bufferPool.js";
import type { RuntimeContext } from "../runtime/device.js";
import { type DispatchSpec, grid1DWrap } from "../runtime/executor.js";
import { parseWeightsFromSource } from "../runtime/torchCheckpoint.js";
import {
  ATOM_FEAT_DIM,
  ATOM_KEY_WINDOW,
  ATOM_QUERY_WINDOW,
  atomRopePositions,
  buildAtomFeatureMatrix,
  buildAxialRopeTable,
  type FoldFeatures,
  FOURIER_DIM,
  FOURIER_NUM_FREQS,
  fourierFreqBands,
  tokenRopePositions,
} from "./features.js";
import {
  compileAdaLayerNormIR,
  compileAddF32IR,
  compileAddRowIR,
  compileAtomGroupMeanIR,
  compileAttnProbsIR,
  compileFourierIR,
  compileHeadMeanIR,
  compileRopeQkNormIR,
  compileSelfAttnIR,
  compileSiluIR,
  compileSwiGluIR,
  compileUngroupAddIR,
} from "./kernels.js";
import { centerCoords, emStep, gaussianSource, logTimesteps, predictX1, timestepEmbedding } from "./sampler.js";

export type FoldStage = "prep" | "atom_enc" | "trunk" | "atom_dec";

export interface FoldKernelEntry {
  readonly id: string;
  readonly name: string;
  readonly stage: FoldStage;
  readonly workgroups: [number, number, number];
  readonly wgsl: string;
  readonly irText: string;
  readonly passes: readonly KPassName[];
}

export interface FoldStepInfo {
  /** 1-based index of the step just taken (0 = the initial Gaussian noise, before any step). */
  readonly step: number;
  readonly totalSteps: number;
  readonly t: number;
  readonly tNext: number;
  /** Atom coordinates after this step, model units, `[N, 3]`. */
  readonly coords: Float32Array;
  /** Model's clean-structure estimate at this step, model units, `[N, 3]`. */
  readonly x1: Float32Array;
  readonly velocity: Float32Array;
  readonly wallMs: number;
  readonly gpuMs: number | null;
}

export interface FoldOptions {
  readonly steps?: number;
  /** Stochasticity of the Euler-Maruyama sampler (0 = deterministic probability-flow ODE drift + score). */
  readonly tau?: number;
  readonly seed?: number;
  /** Cap on `w * dt` per step (see `emStep`). `Infinity` = reference sampler. */
  readonly maxGain?: number;
  readonly profileGpu?: boolean;
  readonly onStep?: (info: FoldStepInfo) => void | Promise<void>;
  readonly shouldStop?: () => boolean;
}

export interface FoldResult {
  /** Final heavy-atom coordinates in Angstrom, centered, `[nAtoms, 3]` (pad atoms removed). */
  readonly coords: Float32Array;
  readonly steps: number;
  readonly totalMs: number;
  /** Wall time per step including the caller's `onStep` work. */
  readonly stepMs: number;
  /** Wall time per step spent inside the engine (upload, dispatch, velocity readback, update). */
  readonly engineStepMs: number;
  readonly gpuMsPerStep: number | null;
}

interface GpuLinear {
  readonly w: ManagedBuffer;
  readonly b: ManagedBuffer | null;
  readonly inDim: number;
  readonly outDim: number;
}

interface GpuNorm {
  readonly w: ManagedBuffer;
  readonly b: ManagedBuffer;
}

interface DitBlockW {
  readonly dim: number;
  readonly heads: number;
  readonly mlpHidden: number;
  readonly qkv: GpuLinear;
  readonly proj: GpuLinear;
  /** RMS QK-norm scales: `q[64] | k[64]`. */
  readonly qkScale: ManagedBuffer;
  /** `[w1; w3]` stacked so one GEMM feeds the fused SwiGLU gate. */
  readonly w13: GpuLinear;
  readonly w2: GpuLinear;
  readonly ada: GpuLinear;
}

interface FoldWeights {
  timeL1: GpuLinear;
  timeL2: GpuLinear;
  lenLin: GpuLinear;
  lenLn: GpuNorm;
  atomFeatLin: GpuLinear;
  atomFeatLn: GpuNorm;
  atomPosProj: GpuLinear;
  atomInFeat: GpuLinear;
  atomInCoord: GpuLinear;
  esmProj: GpuLinear;
  esmLn: GpuNorm;
  esmCatLatent: GpuLinear;
  esmCatEsm: GpuLinear;
  ctx2atom: GpuLinear;
  ctx2atomLn: GpuNorm;
  atom2latent: GpuLinear;
  atom2latentLn: GpuNorm;
  encCond: GpuLinear;
  encCondLn: GpuNorm;
  decCond: GpuLinear;
  decCondLn: GpuNorm;
  lat2atom0: GpuLinear;
  lat2atomLn: GpuNorm;
  lat2atom3: GpuLinear;
  finalLin: GpuLinear;
  finalAda: GpuLinear;
  enc: DitBlockW;
  dec: DitBlockW;
  trunk: DitBlockW[];
}

interface Tap {
  readonly name: string;
  readonly afterDispatch: number;
  readonly buf: ManagedBuffer;
  readonly floats: number;
}

interface SequenceState {
  readonly feats: FoldFeatures;
  readonly bufs: ManagedBuffer[];
  readonly posBuf: ManagedBuffer;
  readonly velBuf: ManagedBuffer;
  /** `[schedule row, residues, atoms]` as u32: step counter for the adaLN tables + runtime row counts. */
  readonly stepState: ManagedBuffer;
  readonly lenEmb: ManagedBuffer;
  readonly constAtomIn: ManagedBuffer;
  readonly esmConst: ManagedBuffer;
  readonly atomRope: ManagedBuffer;
  readonly tokRope: ManagedBuffer;
  readonly ranges: ManagedBuffer;
  readonly atomToTok: ManagedBuffer;
  readonly freqs: ManagedBuffer;
  readonly attnProbs: ManagedBuffer | null;
  readonly attnMean: ManagedBuffer | null;
}

interface ScheduleState {
  readonly bufs: ManagedBuffer[];
  readonly trunkTables: ManagedBuffer[];
  readonly encTable: ManagedBuffer;
  readonly decTable: ManagedBuffer;
  readonly finalTable: ManagedBuffer;
}

/**
 * Row count of a tensor in the dispatch graph. Sequence-sized tensors read their row count on
 * the GPU from the per-sequence `dims` buffer (`[step, residues, atoms]`), so the compiled
 * pipelines are shared by every sequence length; `count` is only used to size dispatch grids.
 */
interface RowCtx {
  readonly count: number;
  readonly rows: Rows;
  readonly dims: ManagedBuffer | null;
}

/** Slots of the per-sequence dims buffer `[step, residues, atoms]`. */
const DIM_RESIDUES = 1;
const DIM_ATOMS = 2;
/** Row slot of a single-tensor dims buffer `[0, rows]` (the schedule's step count). */
const DIM_ROWS = 1;

function staticRows(count: number): RowCtx {
  return { count, rows: count, dims: null };
}

function rowsKey(r: RowCtx): string {
  return r.dims ? `d${(r.rows as { dim: number }).dim}` : String(r.count);
}

/** Buffers to append for kernels that take a trailing `dims` binding. */
function dimsTail(r: RowCtx): ManagedBuffer[] {
  return r.dims ? [r.dims] : [];
}

/** Columns `[c0, c0 + cn)` of a row-major f16 weight `[rows, cols]`, row-major. */
function sliceCols(src: Uint16Array, rows: number, cols: number, c0: number, cn: number): Uint16Array {
  const out = new Uint16Array(rows * cn);
  for (let r = 0; r < rows; r++) out.set(src.subarray(r * cols + c0, r * cols + c0 + cn), r * cn);
  return out;
}

export class FoldEngine {
  readonly hidden = 768;
  readonly atomHidden = 256;
  /** softmax(esm_s_combine): how SimpleFold mixes the 37 ESM2 layer outputs. */
  readonly esmLayerWeights: Float32Array;

  private readonly ctx: RuntimeContext;
  private readonly w: FoldWeights;
  private readonly ownedBufs: ManagedBuffer[];
  private _vramBytes: number;
  private readonly irCache = new Map<string, CompiledKernelIR>();
  private readonly inspectorEntries = new Map<string, FoldKernelEntry>();

  private seq: SequenceState | null = null;
  private sched: ScheduleState | null = null;
  private stepDispatches: DispatchSpec[] | null = null;
  private stepStages: FoldStage[] = [];
  private taps: Tap[] = [];
  private workBufs: ManagedBuffer[] = [];
  private attnProbsBlock: number | null = null;

  private constructor(ctx: RuntimeContext, w: FoldWeights, owned: ManagedBuffer[], vram: number, esmW: Float32Array) {
    this.ctx = ctx;
    this.w = w;
    this.ownedBufs = owned;
    this._vramBytes = vram;
    this.esmLayerWeights = esmW;
  }

  get vramBytes(): number {
    return this._vramBytes;
  }

  get features(): FoldFeatures | null {
    return this.seq?.feats ?? null;
  }

  static async load(
    source: GgufSource,
    ctx: RuntimeContext,
    onProgress?: (pct: number, msg: string) => void,
  ): Promise<FoldEngine> {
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
      const st: SafetensorsFile = await parseWeightsFromSource(source);
      const need = (key: string): SafetensorInfo => {
        const info = st.tensors.get(key);
        if (!info) throw new Error(`[FoldEngine] missing tensor: ${key}`);
        return info;
      };
      const readF32 = async (key: string): Promise<Float32Array> => {
        const info = need(key);
        return decodeSafetensorF32(await readSafetensorBytes(st, info), info);
      };
      const loadF32 = async (key: string): Promise<ManagedBuffer> => allocUpload(await readF32(key));
      const loadLinear = async (prefix: string): Promise<GpuLinear> => {
        const info = need(`${prefix}.weight`);
        // Every GEMM weight is stored in the tiled layout the kernel reads directly (see `LinearWeightLayout`)
        const [outDim, inDim] = [info.shape[0]!, info.shape[1]!];
        const w = allocUpload(packLinearTiledF16U32(f16ViewOf(await readSafetensorBytes(st, info), info), outDim, inDim));
        const b = st.tensors.has(`${prefix}.bias`) ? await loadF32(`${prefix}.bias`) : null;
        return { w, b, outDim, inDim };
      };
      /** Split `[out, 2 * half]` into two linears over the first / second half of the input. */
      const loadSplit = async (prefix: string, half: number): Promise<[GpuLinear, GpuLinear]> => {
        const info = need(`${prefix}.weight`);
        const raw = await readSafetensorBytes(st, info);
        const b = st.tensors.has(`${prefix}.bias`) ? await loadF32(`${prefix}.bias`) : null;
        const [outDim, cols] = [info.shape[0]!, info.shape[1]!];
        const f16 = f16ViewOf(raw, info);
        const tile = (c0: number, cn: number): ManagedBuffer =>
          allocUpload(packLinearTiledF16U32(sliceCols(f16, outDim, cols, c0, cn), outDim, cn));
        return [
          { w: tile(0, half), b: null, inDim: half, outDim },
          { w: tile(half, cols - half), b, inDim: cols - half, outDim },
        ];
      };
      const loadNorm = async (prefix: string): Promise<GpuNorm> => ({
        w: await loadF32(`${prefix}.weight`),
        b: await loadF32(`${prefix}.bias`),
      });
      const loadBlock = async (prefix: string, heads: number): Promise<DitBlockW> => {
        const qkv = await loadLinear(`${prefix}.attn.qkv`);
        const w1Info = need(`${prefix}.mlp.w1.weight`);
        const w3Info = need(`${prefix}.mlp.w3.weight`);
        const w1 = f16ViewOf(await readSafetensorBytes(st, w1Info), w1Info);
        const w3 = f16ViewOf(await readSafetensorBytes(st, w3Info), w3Info);
        const rows13 = new Uint16Array(w1.length + w3.length);
        rows13.set(w1, 0);
        rows13.set(w3, w1.length);
        const mlpHidden = w1Info.shape[0]!;
        const stacked = packLinearTiledF16U32(rows13, mlpHidden * 2, w1Info.shape[1]!);
        return {
          dim: qkv.inDim,
          heads,
          mlpHidden,
          qkv,
          proj: await loadLinear(`${prefix}.attn.proj`),
          qkScale: allocUpload(
            Float32Array.of(...(await readF32(`${prefix}.attn.q_norm.scale`)), ...(await readF32(`${prefix}.attn.k_norm.scale`))),
          ),
          w13: { w: allocUpload(stacked), b: null, inDim: w1Info.shape[1]!, outDim: mlpHidden * 2 },
          w2: await loadLinear(`${prefix}.mlp.w2`),
          ada: await loadLinear(`${prefix}.adaLN_modulation.1`),
        };
      };

      onProgress?.(5, "STREAMING SIMPLEFOLD-100M EMBEDDERS...");
      const [atomInFeat, atomInCoord] = await loadSplit("atom_in_proj", 768);
      const [esmCatLatent, esmCatEsm] = await loadSplit("esm_cat_proj", 768);
      const w: FoldWeights = {
        timeL1: await loadLinear("time_embedder.mlp.0"),
        timeL2: await loadLinear("time_embedder.mlp.2"),
        lenLin: await loadLinear("length_embedder.0"),
        lenLn: await loadNorm("length_embedder.1"),
        atomFeatLin: await loadLinear("atom_feat_proj.0"),
        atomFeatLn: await loadNorm("atom_feat_proj.1"),
        atomPosProj: await loadLinear("atom_pos_proj"),
        atomInFeat,
        atomInCoord,
        esmProj: await loadLinear("esm_s_proj.proj.0"),
        esmLn: await loadNorm("esm_s_proj.proj.1"),
        esmCatLatent,
        esmCatEsm,
        ctx2atom: await loadLinear("context2atom_proj.0"),
        ctx2atomLn: await loadNorm("context2atom_proj.1"),
        atom2latent: await loadLinear("atom2latent_proj.0"),
        atom2latentLn: await loadNorm("atom2latent_proj.1"),
        encCond: await loadLinear("atom_enc_cond_proj.0"),
        encCondLn: await loadNorm("atom_enc_cond_proj.1"),
        decCond: await loadLinear("atom_dec_cond_proj.0"),
        decCondLn: await loadNorm("atom_dec_cond_proj.1"),
        lat2atom0: await loadLinear("latent2atom_proj.0"),
        lat2atomLn: await loadNorm("latent2atom_proj.2"),
        lat2atom3: await loadLinear("latent2atom_proj.3"),
        finalLin: await loadLinear("final_layer.linear"),
        finalAda: await loadLinear("final_layer.adaLN_modulation.1"),
        enc: await loadBlock("atom_encoder_transformer.blocks.0", 4),
        dec: await loadBlock("atom_decoder_transformer.blocks.0", 4),
        trunk: [],
      };
      let depth = 0;
      while (st.tensors.has(`trunk.blocks.${depth}.attn.qkv.weight`)) depth++;
      for (let i = 0; i < depth; i++) {
        onProgress?.(15 + (i / depth) * 80, `STREAMING TRUNK BLOCK ${i + 1}/${depth} (${(vram / 1048576).toFixed(0)} MiB)...`);
        w.trunk.push(await loadBlock(`trunk.blocks.${i}`, 12));
      }

      // softmax(esm_s_combine)
      const combine = await readF32("esm_s_combine");
      let mx = -Infinity;
      for (const v of combine) mx = Math.max(mx, v);
      let sum = 0;
      const esmW = new Float32Array(combine.length);
      for (let i = 0; i < combine.length; i++) {
        esmW[i] = Math.exp(combine[i]! - mx);
        sum += esmW[i]!;
      }
      for (let i = 0; i < esmW.length; i++) esmW[i] = esmW[i]! / sum;

      onProgress?.(100, "SIMPLEFOLD-100M READY");
      return new FoldEngine(ctx, w, owned, vram, esmW);
    } catch (err) {
      for (const b of owned) ctx.bufferPool.release(b);
      throw err;
    }
  }

  // ------------------------------------------------------------------------------------------
  // Kernel cache + dispatch helpers
  // ------------------------------------------------------------------------------------------

  private getIR(
    key: string,
    inspectId: string,
    stage: FoldStage,
    workgroups: [number, number, number],
    make: () => CompiledKernelIR,
  ): CompiledKernelIR {
    let ir = this.irCache.get(key);
    if (!ir) {
      ir = make();
      this.irCache.set(key, ir);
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

  getKernelInspection(): FoldKernelEntry[] {
    return Array.from(this.inspectorEntries.values());
  }

  private push(
    out: DispatchSpec[],
    stages: FoldStage[],
    stage: FoldStage,
    label: string,
    ir: CompiledKernelIR,
    buffers: ManagedBuffer[],
    workgroups: [number, number, number],
  ): void {
    out.push({ key: ir.wgsl, wgsl: ir.wgsl, buffers, workgroups, label });
    stages.push(stage);
  }

  /**
   * `out = epilogue(x @ W^T)`. Short-and-deep products are split over K (see `planLinear`), in
   * which case `scratch` supplies the buffer for the partial sums and a reduce kernel applies
   * the bias / activation / gated residual.
   */
  private pushLinear(
    d: DispatchSpec[],
    s: FoldStage[],
    stage: FoldStage,
    label: string,
    out: ManagedBuffer,
    x: ManagedBuffer,
    lin: GpuLinear,
    r: RowCtx,
    act: LinearAct = "none",
    gate?: { table: ManagedBuffer; stepState: ManagedBuffer; spec: LinearGate },
    scratch?: (floats: number) => ManagedBuffer,
  ): void {
    const plan = planLinear(r.count, lin.inDim, lin.outDim);
    const kSplit = scratch ? plan.kSplit : 1;
    const wg: [number, number, number] = [plan.workgroups[0], plan.workgroups[1], kSplit];
    const hasB = lin.b !== null;
    const gateKey = gate ? `_g${gate.spec.modDim}_${gate.spec.offset}` : "";
    const family = label.replace(/^(trunk)\d+_/, "$1_");
    // Epilogue bindings: bias, then either the gate (whose step buffer doubles as dims) or dims.
    const tail: ManagedBuffer[] = [];
    if (lin.b) tail.push(lin.b);
    if (gate) tail.push(gate.table, gate.stepState);
    else tail.push(...dimsTail(r));

    if (kSplit === 1) {
      const ir = this.getIR(
        `lin_${rowsKey(r)}_${lin.inDim}_${lin.outDim}_${hasB}_${act}${gateKey}_t${plan.rowThreads}`,
        `${stage}_${family}`,
        stage,
        wg,
        () => compileF16LinearIR(r.rows, lin.inDim, lin.outDim, hasB, act, gate?.spec, 1, plan.rowThreads, "tiled"),
      );
      this.push(d, s, stage, label, ir, [out, x, lin.w, ...tail], wg);
      return;
    }
    const part = scratch!(kSplit * r.count * lin.outDim);
    const ir = this.getIR(
      `linsplit_${rowsKey(r)}_${lin.inDim}_${lin.outDim}_k${kSplit}_t${plan.rowThreads}`,
      `${stage}_${family}`,
      stage,
      wg,
      () => compileF16LinearIR(r.rows, lin.inDim, lin.outDim, false, "none", undefined, kSplit, plan.rowThreads, "tiled"),
    );
    this.push(d, s, stage, label, ir, [part, x, lin.w, ...dimsTail(r)], wg);
    const rWg = grid1DWrap(r.count * lin.outDim);
    const red = this.getIR(
      `linred_${rowsKey(r)}_${lin.outDim}_k${kSplit}_${hasB}_${act}${gateKey}`,
      `${stage}_${family}_reduce`,
      stage,
      rWg,
      () => compileLinearSplitReduceIR(r.rows, lin.outDim, kSplit, hasB, act, gate?.spec),
    );
    this.push(d, s, stage, `${label}_reduce`, red, [out, part, ...tail], rWg);
  }

  private pushLayerNorm(
    d: DispatchSpec[],
    s: FoldStage[],
    stage: FoldStage,
    label: string,
    out: ManagedBuffer,
    x: ManagedBuffer,
    norm: GpuNorm,
    r: RowCtx,
    C: number,
  ): void {
    const wg: [number, number, number] = [r.count, 1, 1];
    const ir = this.getIR(`ln_${rowsKey(r)}_${C}`, `${stage}_${label}`, stage, wg, () => compileLayerNormIR(r.rows, C, 1e-5));
    this.push(d, s, stage, label, ir, [out, x, norm.w, norm.b], wg);
  }

  private pushSilu(d: DispatchSpec[], s: FoldStage[], stage: FoldStage, out: ManagedBuffer, x: ManagedBuffer, r: RowCtx, C: number): void {
    const wg = grid1DWrap(r.count * C);
    const ir = this.getIR(`silu_${rowsKey(r)}_${C}`, `${stage}_silu`, stage, wg, () => compileSiluIR(r.rows, C));
    this.push(d, s, stage, "silu", ir, [out, x, ...dimsTail(r)], wg);
  }

  /** One adaLN-Zero DiT block updating `x` (`[rows, dim]`) in place. */
  private pushDitBlock(
    d: DispatchSpec[],
    s: FoldStage[],
    stage: FoldStage,
    tag: string,
    blk: DitBlockW,
    x: ManagedBuffer,
    r: RowCtx,
    table: ManagedBuffer,
    stepState: ManagedBuffer,
    rope: ManagedBuffer,
    local: boolean,
    tmp: (floats: number) => ManagedBuffer,
    scratch: (floats: number) => ManagedBuffer,
    probsOut: ManagedBuffer | null = null,
    probsMean: ManagedBuffer | null = null,
  ): void {
    const C = blk.dim;
    const rows = r.count;
    const rk = rowsKey(r);
    const modDim = 6 * C;
    const sg = this.ctx.hasSubgroups;
    const h = tmp(rows * C);
    const qkv = tmp(rows * 3 * C);
    const q = tmp(rows * C);
    const k = tmp(rows * C);
    const v = tmp(rows * C);
    const a = tmp(rows * C);
    const g = tmp(rows * 2 * blk.mlpHidden);
    const sw = tmp(rows * blk.mlpHidden);

    const adaWg: [number, number, number] = [rows, 1, 1];
    const ada1 = this.getIR(`ada_${C}_${modDim}_0_${C}`, `${stage}_adaln_attn`, stage, adaWg, () =>
      compileAdaLayerNormIR(r.rows, C, modDim, 0, C),
    );
    this.push(d, s, stage, `${tag}_adaln1`, ada1, [h, x, table, stepState], adaWg);
    this.pushLinear(d, s, stage, `${tag}_qkv`, qkv, h, blk.qkv, r, "none", undefined, scratch);

    const rqWg = grid1DWrap(rows * blk.heads, 64);
    const rq = this.getIR(`ropeqk_${rk}_${blk.heads}`, `${stage}_rope_qknorm`, stage, rqWg, () =>
      compileRopeQkNormIR(r.rows, blk.heads),
    );
    this.push(d, s, stage, `${tag}_rope_qknorm`, rq, [q, k, v, qkv, rope, blk.qkScale, ...dimsTail(r)], rqWg);

    if (probsOut && probsMean) {
      const pWg: [number, number, number] = [Math.ceil(rows / 64), blk.heads, 1];
      const pIr = this.getIR(`probs_${rk}_${blk.heads}`, `${stage}_attn_probs`, stage, pWg, () =>
        compileAttnProbsIR(r.rows, blk.heads),
      );
      this.push(d, s, stage, `${tag}_attn_probs`, pIr, [probsOut, q, k, ...dimsTail(r)], pWg);
      const mWg = grid1DWrap(rows * rows);
      const mIr = this.getIR(`headmean_${rk}_${blk.heads}`, `${stage}_attn_head_mean`, stage, mWg, () =>
        compileHeadMeanIR(r.rows, blk.heads),
      );
      this.push(d, s, stage, `${tag}_attn_head_mean`, mIr, [probsMean, probsOut, ...dimsTail(r)], mWg);
    }

    const attnWg: [number, number, number] = sg ? [Math.ceil(rows / 4), blk.heads, 1] : [Math.ceil(rows / 64), blk.heads, 1];
    const window = local ? { nQ: ATOM_QUERY_WINDOW, nK: ATOM_KEY_WINDOW } : null;
    const attn = this.getIR(
      `attn_${rk}_${blk.heads}_${local}_${sg}`,
      local ? `${stage}_local_attn` : `${stage}_self_attn`,
      stage,
      attnWg,
      () => compileSelfAttnIR(r.rows, blk.heads, window, sg),
    );
    this.push(d, s, stage, `${tag}_attn`, attn, [a, q, k, v, ...dimsTail(r)], attnWg);
    this.pushLinear(
      d, s, stage, `${tag}_attn_proj`, x, a, blk.proj, r, "add_residual_gated",
      { table, stepState, spec: { modDim, offset: 2 * C } },
      scratch,
    );

    const ada2 = this.getIR(`ada_${C}_${modDim}_${3 * C}_${4 * C}`, `${stage}_adaln_mlp`, stage, adaWg, () =>
      compileAdaLayerNormIR(r.rows, C, modDim, 3 * C, 4 * C),
    );
    this.push(d, s, stage, `${tag}_adaln2`, ada2, [h, x, table, stepState], adaWg);
    this.pushLinear(d, s, stage, `${tag}_mlp_w13`, g, h, blk.w13, r, "none", undefined, scratch);
    const swWg = grid1DWrap(rows * blk.mlpHidden);
    const swIr = this.getIR(`swiglu_${rk}_${blk.mlpHidden}`, `${stage}_swiglu`, stage, swWg, () =>
      compileSwiGluIR(r.rows, blk.mlpHidden),
    );
    this.push(d, s, stage, `${tag}_swiglu`, swIr, [sw, g, ...dimsTail(r)], swWg);
    this.pushLinear(
      d, s, stage, `${tag}_mlp_w2`, x, sw, blk.w2, r, "add_residual_gated",
      { table, stepState, spec: { modDim, offset: 5 * C } },
      scratch,
    );
  }

  // ------------------------------------------------------------------------------------------
  // Per-sequence constants
  // ------------------------------------------------------------------------------------------

  /**
   * Bind a sequence: uploads features and precomputes everything that is constant across
   * sampler steps. `esmCombined` is the `[M, 2560]` layer-mixed ESM2-3B embedding.
   */
  async setSequence(
    feats: FoldFeatures,
    esmCombined: Float32Array,
    opts: { attnProbsBlock?: number | null } = {},
  ): Promise<void> {
    this.releaseSequence();
    const { N, M } = feats;
    if (esmCombined.length !== M * 2560) {
      throw new Error(`[FoldEngine] ESM embedding has ${esmCombined.length} floats, expected ${M} x 2560`);
    }
    const pool = this.ctx.bufferPool;
    const bufs: ManagedBuffer[] = [];
    const alloc = (bytes: number): ManagedBuffer => {
      const b = pool.acquire(Math.max(4, bytes));
      bufs.push(b);
      return b;
    };
    const allocUpload = (data: Float32Array | Uint32Array): ManagedBuffer => {
      const b = alloc(data.byteLength);
      pool.upload(b, data);
      return b;
    };
    const temps: ManagedBuffer[] = [];
    const tmp = (floats: number): ManagedBuffer => {
      const b = pool.acquire(floats * 4);
      temps.push(b);
      return b;
    };

    try {
      const C = this.hidden;
      const atomToTok = new Uint32Array(N);
      for (let n = 0; n < N; n++) atomToTok[n] = feats.atomPadMask[n]! > 0 ? feats.atomToToken[n]! : 0xffffffff;
      this.attnProbsBlock = opts.attnProbsBlock ?? null;
      const seq: SequenceState = {
        feats,
        bufs,
        posBuf: alloc(N * 3 * 4),
        velBuf: alloc(N * 3 * 4),
        stepState: allocUpload(new Uint32Array([0, M, N])),
        lenEmb: alloc(C * 4),
        constAtomIn: alloc(N * C * 4),
        esmConst: alloc(M * C * 4),
        atomRope: allocUpload(buildAxialRopeTable(atomRopePositions(feats), N)),
        tokRope: allocUpload(buildAxialRopeTable(tokenRopePositions(feats), M)),
        ranges: allocUpload(feats.residueAtomRange),
        atomToTok: allocUpload(atomToTok),
        freqs: allocUpload(fourierFreqBands()),
        attnProbs: this.attnProbsBlock !== null ? alloc(12 * M * M * 4) : null,
        attnMean: this.attnProbsBlock !== null ? alloc(M * M * 4) : null,
      };

      const d: DispatchSpec[] = [];
      const s: FoldStage[] = [];
      const rN: RowCtx = { count: N, rows: { dim: DIM_ATOMS }, dims: seq.stepState };
      const rM: RowCtx = { count: M, rows: { dim: DIM_RESIDUES }, dims: seq.stepState };
      // atom_feat_proj -> first half of atom_in_proj
      const featBuf = tmp(N * ATOM_FEAT_DIM);
      pool.upload(featBuf, buildAtomFeatureMatrix(feats));
      const f0 = tmp(N * C);
      const f1 = tmp(N * C);
      this.pushLinear(d, s, "prep", "atom_feat_proj", f0, featBuf, this.w.atomFeatLin, rN);
      this.pushLayerNorm(d, s, "prep", "atom_feat_ln", f1, f0, this.w.atomFeatLn, rN, C);
      this.pushSilu(d, s, "prep", f0, f1, rN, C);
      this.pushLinear(d, s, "prep", "atom_in_feat", seq.constAtomIn, f0, this.w.atomInFeat, rN);
      // esm_s_proj -> second half of esm_cat_proj (+ bias)
      const esmBuf = tmp(M * 2560);
      pool.upload(esmBuf, esmCombined);
      const e0 = tmp(M * C);
      const e1 = tmp(M * C);
      this.pushLinear(d, s, "prep", "esm_proj", e0, esmBuf, this.w.esmProj, rM);
      this.pushLayerNorm(d, s, "prep", "esm_ln", e1, e0, this.w.esmLn, rM, C);
      this.pushSilu(d, s, "prep", e0, e1, rM, C);
      this.pushLinear(d, s, "prep", "esm_cat_esm", seq.esmConst, e0, this.w.esmCatEsm, rM);
      // length embedding
      const lenIn = tmp(1);
      pool.upload(lenIn, new Float32Array([Math.log(M)]));
      const l0 = tmp(C);
      this.pushLinear(d, s, "prep", "length_proj", l0, lenIn, this.w.lenLin, staticRows(1));
      this.pushLayerNorm(d, s, "prep", "length_ln", seq.lenEmb, l0, this.w.lenLn, staticRows(1), C);

      await this.ctx.executor.runBatch(d);
      await this.ctx.executor.sync();
      this.seq = seq;
      this.stepDispatches = null;
    } catch (err) {
      for (const b of bufs) pool.release(b);
      throw err;
    } finally {
      for (const b of temps) pool.release(b);
    }
  }

  // ------------------------------------------------------------------------------------------
  // Per-schedule adaLN tables
  // ------------------------------------------------------------------------------------------

  /** Precompute the timestep conditioning for every model evaluation time in `times`. */
  async setSchedule(times: Float32Array): Promise<void> {
    const seq = this.requireSeq();
    this.releaseSchedule();
    const pool = this.ctx.bufferPool;
    const S = times.length;
    const C = this.hidden;
    const A = this.atomHidden;
    const bufs: ManagedBuffer[] = [];
    const alloc = (floats: number): ManagedBuffer => {
      const b = pool.acquire(floats * 4);
      bufs.push(b);
      return b;
    };
    const temps: ManagedBuffer[] = [];
    const tmp = (floats: number): ManagedBuffer => {
      const b = pool.acquire(floats * 4);
      temps.push(b);
      return b;
    };

    try {
      const d: DispatchSpec[] = [];
      const s: FoldStage[] = [];
      // Step count is a runtime row count too, so changing the number of steps compiles nothing.
      const schedDims = tmp(2);
      pool.upload(schedDims, new Uint32Array([0, S]));
      const rS: RowCtx = { count: S, rows: { dim: DIM_ROWS }, dims: schedDims };
      const tFreq = new Float32Array(S * 256);
      for (let i = 0; i < S; i++) tFreq.set(timestepEmbedding(times[i]!, 256), i * 256);
      const tIn = tmp(S * 256);
      pool.upload(tIn, tFreq);
      const tH = tmp(S * C);
      const cT = tmp(S * C);
      const c = tmp(S * C);
      const cS = tmp(S * C);
      this.pushLinear(d, s, "prep", "time_mlp0", tH, tIn, this.w.timeL1, rS, "silu");
      this.pushLinear(d, s, "prep", "time_mlp2", cT, tH, this.w.timeL2, rS);
      const arWg = grid1DWrap(S * C);
      const arIr = this.getIR(`addrow_${rowsKey(rS)}_${C}`, "prep_add_length", "prep", arWg, () => compileAddRowIR(rS.rows, C));
      this.push(d, s, "prep", "add_length", arIr, [c, cT, seq.lenEmb, schedDims], arWg);
      this.pushSilu(d, s, "prep", cS, c, rS, C);

      const trunkTables = this.w.trunk.map((blk, i) => {
        const table = alloc(S * 6 * C);
        this.pushLinear(d, s, "prep", `trunk${i}_adaln_table`, table, cS, blk.ada, rS);
        return table;
      });
      const atomTable = (cond: GpuLinear, ln: GpuNorm, blk: DitBlockW, label: string): ManagedBuffer => {
        const p0 = tmp(S * A);
        const p1 = tmp(S * A);
        this.pushLinear(d, s, "prep", `${label}_cond_proj`, p0, c, cond, rS);
        this.pushLayerNorm(d, s, "prep", `${label}_cond_ln`, p1, p0, ln, rS, A);
        this.pushSilu(d, s, "prep", p0, p1, rS, A);
        const table = alloc(S * 6 * A);
        this.pushLinear(d, s, "prep", `${label}_adaln_table`, table, p0, blk.ada, rS);
        return table;
      };
      const encTable = atomTable(this.w.encCond, this.w.encCondLn, this.w.enc, "enc");
      const decTable = atomTable(this.w.decCond, this.w.decCondLn, this.w.dec, "dec");
      const finalTable = alloc(S * 2 * A);
      this.pushLinear(d, s, "prep", "final_adaln_table", finalTable, cS, this.w.finalAda, rS);

      await this.ctx.executor.runBatch(d);
      await this.ctx.executor.sync();
      this.sched = { bufs, trunkTables, encTable, decTable, finalTable };
      this.stepDispatches = null;
    } catch (err) {
      for (const b of bufs) pool.release(b);
      throw err;
    } finally {
      for (const b of temps) pool.release(b);
    }
  }

  // ------------------------------------------------------------------------------------------
  // One model evaluation
  // ------------------------------------------------------------------------------------------

  private ensureStepDispatches(): DispatchSpec[] {
    if (this.stepDispatches) return this.stepDispatches;
    const seq = this.requireSeq();
    const sched = this.sched;
    if (!sched) throw new Error("[FoldEngine] setSchedule() must be called before step()");
    const pool = this.ctx.bufferPool;
    for (const b of this.workBufs) pool.release(b);
    this.workBufs = [];
    this.taps = [];
    const tmp = (floats: number): ManagedBuffer => {
      const b = pool.acquire(floats * 4);
      this.workBufs.push(b);
      return b;
    };

    const { N, M } = seq.feats;
    const C = this.hidden;
    const A = this.atomHidden;
    const d: DispatchSpec[] = [];
    const s: FoldStage[] = [];
    // One scratch buffer per size for split-K partial sums; each is consumed by the reduce
    // kernel right after it is written, so every GEMM of the same shape can share it.
    const scratchBySize = new Map<number, ManagedBuffer>();
    const scratch = (floats: number): ManagedBuffer => {
      let b = scratchBySize.get(floats);
      if (!b) {
        b = tmp(floats);
        scratchBySize.set(floats, b);
      }
      return b;
    };
    const tap = (name: string, buf: ManagedBuffer, floats: number) =>
      this.taps.push({ name, afterDispatch: d.length - 1, buf, floats });

    const rN: RowCtx = { count: N, rows: { dim: DIM_ATOMS }, dims: seq.stepState };
    const rM: RowCtx = { count: M, rows: { dim: DIM_RESIDUES }, dims: seq.stepState };
    const dims = seq.stepState;

    // Noisy coordinates -> atom tokens
    const four = tmp(N * FOURIER_DIM);
    const fWg = grid1DWrap(N * 3 * FOURIER_NUM_FREQS);
    const fIr = this.getIR("fourier", "atom_enc_fourier", "atom_enc", fWg, () => compileFourierIR(rN.rows));
    this.push(d, s, "atom_enc", "fourier", fIr, [four, seq.posBuf, seq.freqs, dims], fWg);
    const coord = tmp(N * C);
    this.pushLinear(d, s, "atom_enc", "atom_pos_proj", coord, four, this.w.atomPosProj, rN, "none", undefined, scratch);
    tap("atom_coord", coord, N * C);
    const coordIn = tmp(N * C);
    this.pushLinear(d, s, "atom_enc", "atom_in_coord", coordIn, coord, this.w.atomInCoord, rN, "none", undefined, scratch);
    const atomIn = tmp(N * C);
    const addNWg = grid1DWrap(N * C);
    const addN = this.getIR(`add_d${DIM_ATOMS}_${C}`, "atom_enc_add_feat", "atom_enc", addNWg, () => compileAddF32IR(rN.rows, C));
    this.push(d, s, "atom_enc", "atom_in_add", addN, [atomIn, coordIn, seq.constAtomIn, dims], addNWg);
    tap("atom_in", atomIn, N * C);

    // Atom encoder
    const e0 = tmp(N * A);
    const x = tmp(N * A);
    this.pushLinear(d, s, "atom_enc", "context2atom", e0, atomIn, this.w.ctx2atom, rN, "none", undefined, scratch);
    this.pushLayerNorm(d, s, "atom_enc", "context2atom_ln", x, e0, this.w.ctx2atomLn, rN, A);
    tap("enc_in", x, N * A);
    this.pushDitBlock(d, s, "atom_enc", "enc", this.w.enc, x, rN, sched.encTable, dims, seq.atomRope, true, tmp, scratch);
    tap("enc_out", x, N * A);
    const al0 = tmp(N * C);
    const atomLatent = tmp(N * C);
    this.pushLinear(d, s, "atom_enc", "atom2latent", al0, x, this.w.atom2latent, rN, "none", undefined, scratch);
    this.pushLayerNorm(d, s, "atom_enc", "atom2latent_ln", atomLatent, al0, this.w.atom2latentLn, rN, C);
    tap("atom_latent", atomLatent, N * C);

    // Atoms -> residues, fuse the ESM embedding
    const pooled = tmp(M * C);
    const gWg = grid1DWrap(M * C);
    const gIr = this.getIR(`group_${C}`, "trunk_group_mean", "trunk", gWg, () => compileAtomGroupMeanIR(rM.rows, C));
    this.push(d, s, "trunk", "group_mean", gIr, [pooled, atomLatent, seq.ranges, dims], gWg);
    const z0 = tmp(M * C);
    const z = tmp(M * C);
    this.pushLinear(d, s, "trunk", "esm_cat_latent", z0, pooled, this.w.esmCatLatent, rM, "none", undefined, scratch);
    const addMWg = grid1DWrap(M * C);
    const addM = this.getIR(`add_d${DIM_RESIDUES}_${C}`, "trunk_add_esm", "trunk", addMWg, () => compileAddF32IR(rM.rows, C));
    this.push(d, s, "trunk", "esm_cat_add", addM, [z, z0, seq.esmConst, dims], addMWg);
    tap("trunk_in", z, M * C);

    // Residue trunk
    for (let i = 0; i < this.w.trunk.length; i++) {
      const capture = this.attnProbsBlock === i;
      this.pushDitBlock(
        d, s, "trunk", `trunk${i}`, this.w.trunk[i]!, z, rM, sched.trunkTables[i]!, dims, seq.tokRope, false, tmp, scratch,
        capture ? seq.attnProbs : null,
        capture ? seq.attnMean : null,
      );
      tap(`trunk${i}`, z, M * C);
    }

    // Residues -> atoms, atom decoder
    const u = tmp(N * C);
    const uWg = grid1DWrap(N * C);
    const uIr = this.getIR(`ungroup_${C}`, "atom_dec_ungroup", "atom_dec", uWg, () => compileUngroupAddIR(rN.rows, C));
    this.push(d, s, "atom_dec", "ungroup_add", uIr, [u, z, atomLatent, seq.atomToTok, dims], uWg);
    const d0 = tmp(N * C);
    const d1 = tmp(N * C);
    const y = tmp(N * A);
    this.pushLinear(d, s, "atom_dec", "latent2atom0", d0, u, this.w.lat2atom0, rN, "silu", undefined, scratch);
    this.pushLayerNorm(d, s, "atom_dec", "latent2atom_ln", d1, d0, this.w.lat2atomLn, rN, C);
    this.pushLinear(d, s, "atom_dec", "latent2atom3", y, d1, this.w.lat2atom3, rN, "none", undefined, scratch);
    tap("dec_in", y, N * A);
    this.pushDitBlock(d, s, "atom_dec", "dec", this.w.dec, y, rN, sched.decTable, dims, seq.atomRope, true, tmp, scratch);
    tap("dec_out", y, N * A);

    const fin = tmp(N * A);
    const finWg: [number, number, number] = [N, 1, 1];
    const finIr = this.getIR(`ada_${A}_${2 * A}_0_${A}`, "atom_dec_final_adaln", "atom_dec", finWg, () =>
      compileAdaLayerNormIR(rN.rows, A, 2 * A, 0, A),
    );
    this.push(d, s, "atom_dec", "final_adaln", finIr, [fin, y, sched.finalTable, dims], finWg);
    this.pushLinear(d, s, "atom_dec", "final_linear", seq.velBuf, fin, this.w.finalLin, rN, "none", undefined, scratch);

    this.stepDispatches = d;
    this.stepStages = s;
    return d;
  }

  /**
   * Evaluate the velocity field at `pos` (`[N, 3]`, model units) for schedule row `scheduleIndex`.
   * With `tapNames`, also returns the named intermediate activations (test / debugging path).
   */
  async velocity(
    pos: Float32Array,
    scheduleIndex: number,
    opts: { profileGpu?: boolean; tapNames?: readonly string[] } = {},
  ): Promise<{
    velocity: Float32Array;
    gpuMs: number | null;
    kernelGpuMs: { label: string; stage: FoldStage; ms: number }[] | null;
    taps: Map<string, Float32Array>;
  }> {
    const seq = this.requireSeq();
    const d = this.ensureStepDispatches();
    const pool = this.ctx.bufferPool;
    pool.upload(seq.posBuf, pos);
    pool.upload(seq.stepState, new Uint32Array([scheduleIndex]));

    const taps = new Map<string, Float32Array>();
    if (opts.tapNames && opts.tapNames.length > 0) {
      const wanted = this.taps
        .filter((t) => opts.tapNames!.includes(t.name))
        .sort((a, b) => a.afterDispatch - b.afterDispatch);
      let start = 0;
      for (const t of wanted) {
        if (t.afterDispatch + 1 > start) {
          await this.ctx.executor.runBatch(d.slice(start, t.afterDispatch + 1));
          start = t.afterDispatch + 1;
        }
        taps.set(t.name, await pool.readFloat32(t.buf, t.floats));
      }
      if (start < d.length) await this.ctx.executor.runBatch(d.slice(start));
      const velocity = await pool.readFloat32(seq.velBuf, seq.feats.N * 3);
      return { velocity, gpuMs: null, kernelGpuMs: null, taps };
    }

    const res = await this.ctx.executor.runBatch(d, opts.profileGpu === true);
    const velocity = await pool.readFloat32(seq.velBuf, seq.feats.N * 3);
    const kernelGpuMs = res.perKernelGpuMs
      ? d.map((spec, i) => ({ label: spec.label ?? "", stage: this.stepStages[i]!, ms: res.perKernelGpuMs![i]! }))
      : null;
    return { velocity, gpuMs: res.gpuTimeMs ?? null, kernelGpuMs, taps };
  }

  /** Head-averaged `[M, M]` attention probabilities of the trunk block chosen in `setSequence`. */
  async readAttnProbs(): Promise<Float32Array> {
    const seq = this.requireSeq();
    if (!seq.attnMean) throw new Error("[FoldEngine] setSequence() was not asked to capture attention");
    return this.ctx.bufferPool.readFloat32(seq.attnMean, seq.feats.M * seq.feats.M);
  }

  get trunkDepth(): number {
    return this.w.trunk.length;
  }

  /**
   * Re-run the last model evaluation with one timestamped pass per kernel and return the
   * hardware GPU time of every dispatch (requires `timestamp-query`).
   */
  async profileLastStep(): Promise<{ gpuMs: number; kernels: { label: string; stage: FoldStage; ms: number }[] } | null> {
    this.requireSeq();
    const d = this.ensureStepDispatches();
    const res = await this.ctx.executor.runBatch(d, true);
    if (!res.perKernelGpuMs) return null;
    return {
      gpuMs: res.gpuTimeMs ?? 0,
      kernels: d.map((spec, i) => ({ label: spec.label ?? "", stage: this.stepStages[i]!, ms: res.perKernelGpuMs![i]! })),
    };
  }

  /**
   * Wall-clock ms per model evaluation when `count` evaluations are encoded into a single
   * submission with no readback: the pure GPU cost, without per-step host round-trips.
   */
  async measureBatchedStepMs(count: number): Promise<number> {
    this.requireSeq();
    const d = this.ensureStepDispatches();
    const all: DispatchSpec[] = [];
    for (let i = 0; i < count; i++) all.push(...d);
    const t0 = performance.now();
    await this.ctx.executor.runBatch(all);
    await this.ctx.executor.sync();
    return (performance.now() - t0) / count;
  }

  get stepDispatchCount(): number {
    return this.stepDispatches?.length ?? 0;
  }

  // ------------------------------------------------------------------------------------------
  // Sampling
  // ------------------------------------------------------------------------------------------

  /** Run the full noise -> structure sampler for the bound sequence. */
  async fold(opts: FoldOptions = {}): Promise<FoldResult> {
    const seq = this.requireSeq();
    const { N, nAtoms, atomPadMask, coordScale } = seq.feats;
    const steps = opts.steps ?? 200;
    const tau = opts.tau ?? 0.01;
    const times = logTimesteps(steps);
    await this.setSchedule(times.subarray(0, steps));

    const gauss = gaussianSource(opts.seed ?? 0);
    let y = gauss(N * 3);
    const t0 = performance.now();
    let gpuTotal = 0;
    let gpuSamples = 0;
    let engineMs = 0;
    let done = 0;
    if (opts.onStep) {
      centerCoords(y, atomPadMask);
      await opts.onStep({
        step: 0,
        totalSteps: steps,
        t: times[0]!,
        tNext: times[0]!,
        coords: y,
        x1: y,
        velocity: new Float32Array(N * 3),
        wallMs: 0,
        gpuMs: null,
      });
    }
    for (let i = 0; i < steps; i++) {
      if (opts.shouldStop?.()) break;
      const ts = performance.now();
      const t = times[i]!;
      const tNext = times[i + 1]!;
      const eps = gauss(N * 3);
      centerCoords(y, atomPadMask);
      const res = await this.velocity(y, i, { profileGpu: opts.profileGpu });
      const yNext = emStep(y, res.velocity, eps, t, tNext, tau, opts.maxGain);
      if (res.gpuMs !== null) {
        gpuTotal += res.gpuMs;
        gpuSamples++;
      }
      done = i + 1;
      engineMs += performance.now() - ts;
      if (opts.onStep) {
        await opts.onStep({
          step: done,
          totalSteps: steps,
          t,
          tNext,
          coords: yNext,
          x1: predictX1(y, res.velocity, t),
          velocity: res.velocity,
          wallMs: performance.now() - ts,
          gpuMs: res.gpuMs,
        });
      }
      y = yNext;
    }
    centerCoords(y, atomPadMask);
    const coords = new Float32Array(nAtoms * 3);
    for (let i = 0; i < nAtoms * 3; i++) coords[i] = y[i]! * coordScale;
    const totalMs = performance.now() - t0;
    return {
      coords,
      steps: done,
      totalMs,
      stepMs: totalMs / Math.max(1, done),
      engineStepMs: engineMs / Math.max(1, done),
      gpuMsPerStep: gpuSamples > 0 ? gpuTotal / gpuSamples : null,
    };
  }

  // ------------------------------------------------------------------------------------------
  // Lifetime
  // ------------------------------------------------------------------------------------------

  private requireSeq(): SequenceState {
    if (!this.seq) throw new Error("[FoldEngine] setSequence() must be called first");
    return this.seq;
  }

  private releaseSchedule(): void {
    const pool = this.ctx.bufferPool;
    for (const b of this.workBufs) pool.release(b);
    this.workBufs = [];
    this.taps = [];
    this.stepDispatches = null;
    if (this.sched) for (const b of this.sched.bufs) pool.release(b);
    this.sched = null;
  }

  private releaseSequence(): void {
    this.releaseSchedule();
    if (this.seq) for (const b of this.seq.bufs) this.ctx.bufferPool.release(b);
    this.seq = null;
  }

  dispose(): void {
    this.releaseSequence();
    for (const b of this.ownedBufs) this.ctx.bufferPool.release(b);
    this.ownedBufs.length = 0;
    this._vramBytes = 0;
  }
}
