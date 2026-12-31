/**
 * High-throughput WebGPU Diffusion kernels for SD-Turbo (OpenCLIP ViT-H + UNet2D + AutoencoderKL + TAESD).
 *
 * All spatial tensors use NHWC layout (`[H, W, C]`, channels contiguous) so Conv2D, Linear,
 * GroupNorm, LayerNorm, Self-Attention, Cross-Attention, and GEGLU compose with ZERO transposes.
 * All Linear and Conv2D weights stay f16-packed (`array<u32>` decoded via `unpack2x16float`).
 * Every kernel is wrapped as `CompiledKernelIR` for the live Mission Control IR/WGSL inspector.
 */
import type { CompiledKernelIR, KPassName } from "../ir/kernelIr.js";
import { wrapCustomIR } from "../llm/kernels.js";

const UNPACK_F16_FN = `
fn unpackF16At(packed: u32, idx: u32) -> f32 {
  let pair = unpack2x16float(packed);
  return select(pair.x, pair.y, (idx & 1u) != 0u);
}`;

const GELU_FN = `
fn geluExact(x: f32) -> f32 {
  let c = 0.7978845608 * (x + 0.044715 * x * x * x);
  return 0.5 * x * (1.0 + tanh(clamp(c, -10.0, 10.0)));
}`;

const SILU_FN = `
fn silu(x: f32) -> f32 {
  return select(0.0, x / (1.0 + exp(-max(x, -40.0))), x > -40.0);
}`;

const GELU_ERF_FN = `
fn geluErf(x: f32) -> f32 {
  // erf via Abramowitz & Stegun 7.1.26 (|err| < 1.5e-7)
  let z: f32 = abs(x) * 0.70710678;
  let t: f32 = 1.0 / (1.0 + 0.3275911 * z);
  let poly: f32 = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  let e: f32 = 1.0 - poly * exp(-min(z * z, 80.0));
  return 0.5 * x * (1.0 + select(e, -e, x < 0.0));
}`;

export type LinearAct = "none" | "silu" | "gelu" | "gelu_erf" | "add_residual" | "add_residual_gated";

/**
 * Per-channel gate for `act = "add_residual_gated"`: `out[m, n] += gate[n] * y[m, n]` where
 * `gate[n] = modTable[stepState[0] * modDim + offset + n]` (adaLN-Zero gates, one table row per step).
 */
export interface LinearGate {
  readonly modDim: number;
  readonly offset: number;
}

/**
 * Row count of a kernel: a number bakes it into the shader; `{ dim }` reads it at run time from
 * element `dim` of a `dims: array<u32>` binding (appended after the kernel's other bindings).
 * Runtime rows let one compiled pipeline serve every sequence length, so changing the length
 * costs zero shader compiles.
 */
export type Rows = number | { readonly dim: number };

export function rowsIsDynamic(rows: Rows): rows is { readonly dim: number } {
  return typeof rows !== "number";
}

/** WGSL u32 expression for the row count (`buffer` is the name of the bound dims array). */
export function rowsExpr(rows: Rows, buffer = "dims"): string {
  return rowsIsDynamic(rows) ? `${buffer}[${rows.dim}u]` : `${rows}u`;
}

/** Row count for kernel summaries: the number, or `n` when it is read at run time. */
export function rowsLabel(rows: Rows): string {
  return rowsIsDynamic(rows) ? "n" : String(rows);
}

/** `dims` binding declaration (empty when rows are baked). */
export function dimsBinding(rows: Rows, binding: number): string {
  return rowsIsDynamic(rows) ? `@group(0) @binding(${binding}) var<storage, read> dims: array<u32>;` : ``;
}

/**
 * Storage order of an f16 GEMM weight:
 *  - "rows": row-major `[N, K]` f16 pairs (`packLinearF16U32`). The kernel gathers each
 *    128-column x 16-k tile from 128 separate rows into workgroup memory.
 *  - "tiled": pre-arranged in the order the kernel consumes it, `[ceil(N/128)][K padded to 16][128]`
 *    (`packLinearTiledF16U32`). Every thread reads its 8 columns for one k as a single 16-byte
 *    vector straight from the buffer: sequential, coalesced, and no shared-memory weight tile.
 *    Measured 1.1-1.25x on every shape (more on small ones), bit-for-bit the same result.
 */
export type LinearWeightLayout = "rows" | "tiled";

/** Dispatch plan for one `[M, K] @ [N, K]^T` f16 GEMM (see `planLinear`). */
export interface LinearPlan {
  /** Workgroup height in threads; one workgroup covers `8 * rowThreads` rows x 128 output columns. */
  readonly rowThreads: number;
  /** Number of K-slices run in parallel on the dispatch z-axis (1 = plain GEMM). */
  readonly kSplit: number;
  readonly workgroups: [number, number, number];
}

const ROW_THREAD_CHOICES = [10, 8, 6, 5, 4] as const;
/** Below this many workgroups the GPU is under-occupied and GEMM time is set by K-loop depth. */
const SPLIT_TARGET_WORKGROUPS = 48;

/**
 * Shape-aware plan for the tiled f16 GEMM, from measured behaviour on Apple GPUs:
 *
 *  - Row tile: once enough workgroups are running, time tracks the rows *computed*, so pick the
 *    workgroup height that pads `M` the least (76 rows -> one 80-row tile instead of two 64-row
 *    tiles, 1.4x on 76 x 768 x 4096).
 *  - Split-K: the kernel walks K sequentially inside each workgroup, so a short-and-deep product
 *    (76 x 2048 x 768 launches 12 workgroups) is bound by the depth of that loop while most of
 *    the GPU idles. Slicing K over dispatch z makes the work wide instead of deep (2.6x there);
 *    `compileLinearSplitReduceIR` then sums the slices and applies bias / activation.
 */
export function planLinear(M: number, K: number, N: number): LinearPlan {
  // Leave the default 64-row tile unless another height removes at least 20% of the padded rows:
  // small savings (240 vs 256 rows) measured as noise or a slight loss.
  let rowThreads = 8;
  let bestRows = Math.ceil(M / 64) * 64 * 0.8;
  for (const ty of ROW_THREAD_CHOICES) {
    const rows = Math.ceil(M / (8 * ty)) * 8 * ty;
    if (rows <= bestRows) {
      bestRows = rows - 1;
      rowThreads = ty;
    }
  }
  const rowTiles = Math.ceil(M / (8 * rowThreads));
  const colTiles = Math.ceil(N / 128);
  let kSplit = 1;
  while (rowTiles * colTiles * kSplit < SPLIT_TARGET_WORKGROUPS && kSplit < 8 && K / (kSplit * 2) >= 64) kSplit *= 2;
  return { rowThreads, kSplit, workgroups: [colTiles, rowTiles, kSplit] };
}

/**
 * Tiled shared-memory GEMM with f16-packed weights (`vec4<f32>` 8x8 register upcast):
 *   Y[m, n] = X[m, :] @ W[n, :]^T (+ bias[n]), then the `act` epilogue.
 * Tile: `8 * rowThreads` rows x 128 columns x 16 K per workgroup (`@workgroup_size(16, rowThreads)`,
 * default 64 x 128 x 16 with 128 threads); see `planLinear` for choosing `rowThreads` / `kSplit`.
 *
 * `weightLayout` selects how the weight buffer is stored (see `LinearWeightLayout`).
 * Bindings: out, x, weight, [bias], then `[modTable, stepState]` for a gated residual, else
 * `[dims]` when `M` is a runtime row count (with a gate, `stepState` doubles as dims).
 * `kSplit > 1` computes only K-slice `wg_id.z` and writes raw partial sums `[kSplit, M, N]`;
 * pair it with `compileLinearSplitReduceIR`.
 */
export function compileF16LinearIR(
  M: Rows,
  K: number,
  N: number,
  hasBias: boolean,
  act: LinearAct = "none",
  gate?: LinearGate,
  kSplit = 1,
  rowThreads = 8,
  weightLayout: LinearWeightLayout = "rows",
): CompiledKernelIR {
  const kPairs = Math.ceil(K / 2);
  const tiled = weightLayout === "tiled";
  const kPadded = Math.ceil(K / 16) * 16;
  // Workgroup = 16 x rowThreads threads, each owning an 8-row x 8-column register tile.
  const BM = 8 * rowThreads;
  const nThreads = 16 * rowThreads;
  const aStride = BM + 4; // bank-conflict padding
  const gated = act === "add_residual_gated";
  if (gated && !gate) throw new Error("[F16_LINEAR] add_residual_gated requires a gate");
  if (kSplit > 1 && (hasBias || act !== "none")) {
    throw new Error("[F16_LINEAR] split-K slices are raw partial sums; apply bias/activation in the reduce kernel");
  }
  // K range of one slice (a multiple of the 16-wide K tile); slice index = dispatch z
  const kSlice = kSplit > 1 ? Math.ceil(K / kSplit / 16) * 16 : K;
  const gateBinding = hasBias ? 4 : 3;
  // With a gate, `stepState` doubles as the dims buffer; otherwise dims is appended last.
  const mExpr = rowsExpr(M, gated ? "stepState" : "dims");
  const biasBinding =
    (hasBias ? `@group(0) @binding(3) var<storage, read> bias: array<f32>;` : ``) +
    (gated
      ? `\n@group(0) @binding(${gateBinding}) var<storage, read> modTable: array<f32>;\n@group(0) @binding(${gateBinding + 1}) var<storage, read> stepState: array<u32>;`
      : `\n${dimsBinding(M, gateBinding)}`);
  const gatePrelude = gated ? `\n  let gateBase: u32 = stepState[0] * ${gate!.modDim}u + ${gate!.offset}u;` : ``;
  const rowExpr = (gmExpr: string) => (kSplit > 1 ? `(wg_id.z * numRows + ${gmExpr})` : gmExpr);
  const biasExpr = (gnExpr: string) => (hasBias ? ` + bias[${gnExpr}]` : ``);
  const storeStmt = (gmExpr: string, gnExpr: string, valExpr: string) => {
    if (act === "silu") return `outY[${gmExpr} * ${N}u + ${gnExpr}] = silu(${valExpr});`;
    if (act === "gelu") return `outY[${gmExpr} * ${N}u + ${gnExpr}] = geluExact(${valExpr});`;
    if (act === "gelu_erf") return `outY[${gmExpr} * ${N}u + ${gnExpr}] = geluErf(${valExpr});`;
    if (act === "add_residual") return `outY[${gmExpr} * ${N}u + ${gnExpr}] += ${valExpr};`;
    if (gated) return `outY[${gmExpr} * ${N}u + ${gnExpr}] += modTable[gateBase + ${gnExpr}] * ${valExpr};`;
    return `outY[${rowExpr(gmExpr)} * ${N}u + ${gnExpr}] = ${valExpr};`;
  };
  const actHelper = act === "silu" ? SILU_FN : act === "gelu" ? GELU_FN : act === "gelu_erf" ? GELU_ERF_FN : "";

  // Tile: BM=64, BN=128, BK=16, wgX=16, wgY=8 (128 threads)
  // tileA: transposed [BK=16][BM+4=68] f32 (4,352 bytes)
  // tileB: [BK=16][BN/4+1=33] vec4<f32> (8,448 bytes) -> total 12,800 bytes (<16KB limit!)
  const accDecls: string[] = [];
  for (let tm = 0; tm < 8; tm++) {
    accDecls.push(`  var acc_${tm}_0: vec4<f32> = vec4<f32>(0.0); var acc_${tm}_1: vec4<f32> = vec4<f32>(0.0);`);
  }
  const fmaLines: string[] = [];
  for (let tm = 0; tm < 8; tm++) {
    fmaLines.push(`      let a_${tm}: f32 = tileA[kk * ${aStride}u + lid.y * 8u + ${tm}u];`);
  }
  if (tiled) {
    // One coalesced 16-byte load gives this thread's 8 output columns for k; the 16 x-threads of
    // a row read adjacent vectors, so each k is one sequential 256-byte line of the weight tile.
    fmaLines.push(`      let wv: vec4<u32> = weightF16[wBase + (kt + kk) * 16u];`);
    fmaLines.push(`      let b_0: vec4<f32> = vec4<f32>(unpack2x16float(wv.x), unpack2x16float(wv.y));`);
    fmaLines.push(`      let b_1: vec4<f32> = vec4<f32>(unpack2x16float(wv.z), unpack2x16float(wv.w));`);
  } else {
    fmaLines.push(`      let b_0: vec4<f32> = tileB[kk * 33u + lid.x * 2u];`);
    fmaLines.push(`      let b_1: vec4<f32> = tileB[kk * 33u + lid.x * 2u + 1u];`);
  }
  for (let tm = 0; tm < 8; tm++) {
    fmaLines.push(`      acc_${tm}_0 = fma(vec4<f32>(a_${tm}), b_0, acc_${tm}_0);`);
    fmaLines.push(`      acc_${tm}_1 = fma(vec4<f32>(a_${tm}), b_1, acc_${tm}_1);`);
  }

  const comps = ["x", "y", "z", "w"] as const;
  const storeLines: string[] = [];
  for (let tm = 0; tm < 8; tm++) {
    storeLines.push(`  { let gm: u32 = wgRow + lid.y * 8u + ${tm}u;`);
    storeLines.push(`    if (gm < numRows) {`);
    for (let t4 = 0; t4 < 2; t4++) {
      storeLines.push(`      let gnBase_${t4}: u32 = wgCol + (lid.x * 2u + ${t4}u) * 4u;`);
      for (let q = 0; q < 4; q++) {
        const gn = `(gnBase_${t4} + ${q}u)`;
        storeLines.push(
          `      if (${gn} < ${N}u) { let val: f32 = acc_${tm}_${t4}.${comps[q]}${biasExpr(gn)}; ${storeStmt("gm", gn, "val")} }`,
        );
      }
    }
    storeLines.push(`    } }`);
  }

  const tileBLoad = `    // Cooperative load tileB [16 x 32 vec4] from f16x2 weightF16[N, K/2]:
    // 32 n-groups * 8 k-pairs = 256 pairs of (4 n x 2 k)
    for (var i: u32 = tid; i < 256u; i += ${nThreads}u) {
      let n4: u32 = i >> 3u;     // 0..31 (4 consecutive output rows)
      let kp: u32 = i & 7u;      // 0..7 (2 consecutive k cols)
      let gn0: u32 = wgCol + n4 * 4u;
      let gk0: u32 = kt + kp * 2u;
      let kIdx: u32 = gk0 >> 1u;
      var v0 = vec2<f32>(0.0); var v1 = vec2<f32>(0.0);
      var v2 = vec2<f32>(0.0); var v3 = vec2<f32>(0.0);
      if (kIdx < ${kPairs}u) {
        if (gn0 + 0u < ${N}u) { v0 = unpack2x16float(weightF16[(gn0 + 0u) * ${kPairs}u + kIdx]); }
        if (gn0 + 1u < ${N}u) { v1 = unpack2x16float(weightF16[(gn0 + 1u) * ${kPairs}u + kIdx]); }
        if (gn0 + 2u < ${N}u) { v2 = unpack2x16float(weightF16[(gn0 + 2u) * ${kPairs}u + kIdx]); }
        if (gn0 + 3u < ${N}u) { v3 = unpack2x16float(weightF16[(gn0 + 3u) * ${kPairs}u + kIdx]); }
        if (gk0 + 1u >= ${K}u) { v0.y = 0.0; v1.y = 0.0; v2.y = 0.0; v3.y = 0.0; }
      }
      tileB[(kp * 2u) * 33u + n4] = vec4<f32>(v0.x, v1.x, v2.x, v3.x);
      tileB[(kp * 2u + 1u) * 33u + n4] = vec4<f32>(v0.y, v1.y, v2.y, v3.y);
    }
`;

  const wgsl = `
@group(0) @binding(0) var<storage, read_write> outY: array<f32>;
@group(0) @binding(1) var<storage, read> inX: array<f32>;
@group(0) @binding(2) var<storage, read> weightF16: ${tiled ? `array<vec4<u32>>` : `array<u32>`};
${biasBinding}

var<workgroup> tileA: array<f32, ${16 * aStride}>;
${tiled ? `` : `var<workgroup> tileB: array<vec4<f32>, 528>; // 16 * 33`}
${actHelper}

@compute @workgroup_size(16, ${rowThreads})
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let wgRow: u32 = wg_id.y * ${BM}u;
  let wgCol: u32 = wg_id.x * 128u;
  let tid: u32 = lid.y * 16u + lid.x;
  let numRows: u32 = ${mExpr};${tiled ? `\n  let wBase: u32 = wg_id.x * ${kPadded * 16}u + lid.x;` : ``}${gatePrelude}
${accDecls.join("\n")}

  ${kSplit > 1 ? `let kStart: u32 = wg_id.z * ${kSlice}u;\n  let kEnd: u32 = min(kStart + ${kSlice}u, ${K}u);\n  for (var kt: u32 = kStart; kt < kEnd; kt += 16u) {` : `for (var kt: u32 = 0u; kt < ${K}u; kt += 16u) {`}
    // Cooperative load tileA [16 x BM] transposed from inX[M, K]
    for (var i: u32 = tid; i < ${16 * BM}u; i += ${nThreads}u) {
      let r: u32 = i >> 4u;
      let c: u32 = i & 15u;
      let gm: u32 = wgRow + r;
      let gk: u32 = kt + c;
      var v: f32 = 0.0;
      if (gm < numRows && gk < ${K}u) { v = inX[gm * ${K}u + gk]; }
      tileA[c * ${aStride}u + r] = v;
    }
${tiled ? `` : tileBLoad}    workgroupBarrier();

    for (var kk: u32 = 0u; kk < 16u; kk++) {
${fmaLines.join("\n")}
    }
    workgroupBarrier();
  }
${storeLines.join("\n")}
}`;
  const passes: KPassName[] = ["PACK_F16_WEIGHTS", "VECTORIZE_VEC4", "REGISTER_BLOCK_2ROWS"];
  if (tiled) passes.push("COALESCED_WEIGHT_TILES");
  if (act === "add_residual" || gated) passes.push("FUSE_RESIDUAL_ADD");
  if (kSplit > 1) {
    passes.push("SPLIT_K_PARALLEL");
    return wrapCustomIR(`F16_LINEAR_SPLIT_K${kSplit}`, [16, rowThreads, 1], wgsl, passes, [
      `GEMM.f16x2.vec4 part[${kSplit}, ${rowsLabel(M)}, ${N}] = X[${rowsLabel(M)}, k-slice] @ W_f16[${N}, k-slice]^T`,
      `SPLIT-K: ${kSplit} slices of ${kSlice} on dispatch z (wide instead of deep), UPCAST TILE ${BM}x128x16`,
    ]);
  }
  return wrapCustomIR(`F16_LINEAR_${act.toUpperCase()}`, [16, rowThreads, 1], wgsl, passes, [
    `GEMM.f16x2.vec4 out[${rowsLabel(M)}, ${N}] = X[${rowsLabel(M)}, ${K}] @ W_f16[${N}, ${K}]^T`,
    `UPCAST TILE ${BM}x128x16 (8x8 vec4 reg tile, bank-pad), bias=${hasBias}, act=${act}`,
  ]);
}

/**
 * Sum the `kSplit` partial products of a split-K GEMM and apply the epilogue:
 *   y = sum_s part[s, m, n] (+ bias[n]) ; out = act(y) | out += y | out += gate[n] * y
 * Bindings: out, part, [bias], [modTable, stepState].
 */
export function compileLinearSplitReduceIR(
  M: Rows,
  N: number,
  kSplit: number,
  hasBias: boolean,
  act: LinearAct = "none",
  gate?: LinearGate,
): CompiledKernelIR {
  const gated = act === "add_residual_gated";
  if (gated && !gate) throw new Error("[SPLIT_REDUCE] add_residual_gated requires a gate");
  const gateBinding = hasBias ? 3 : 2;
  const mExpr = rowsExpr(M, gated ? "stepState" : "dims");
  const sumTerms = Array.from({ length: kSplit }, (_, sIdx) => (sIdx === 0 ? `part[i]` : `part[${sIdx}u * total + i]`)).join(" + ");
  const store =
    act === "silu" ? `outY[i] = silu(y);`
    : act === "gelu" ? `outY[i] = geluExact(y);`
    : act === "gelu_erf" ? `outY[i] = geluErf(y);`
    : act === "add_residual" ? `outY[i] += y;`
    : gated ? `outY[i] += modTable[stepState[0] * ${gate!.modDim}u + ${gate!.offset}u + n] * y;`
    : `outY[i] = y;`;
  const helper = act === "silu" ? SILU_FN : act === "gelu" ? GELU_FN : act === "gelu_erf" ? GELU_ERF_FN : "";
  const wgsl = `
@group(0) @binding(0) var<storage, read_write> outY: array<f32>;
@group(0) @binding(1) var<storage, read> part: array<f32>;
${hasBias ? `@group(0) @binding(2) var<storage, read> bias: array<f32>;` : ``}
${gated ? `@group(0) @binding(${gateBinding}) var<storage, read> modTable: array<f32>;\n@group(0) @binding(${gateBinding + 1}) var<storage, read> stepState: array<u32>;` : dimsBinding(M, gateBinding)}
${helper}

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let i: u32 = (wg_id.y * 32768u + wg_id.x) * 256u + lid.x;
  let total: u32 = ${mExpr} * ${N}u;
  if (i >= total) { return; }
  let n: u32 = i % ${N}u;
  let y: f32 = ${sumTerms}${hasBias ? ` + bias[n]` : ``};
  ${store}
}`;
  const passes: KPassName[] = ["SPLIT_K_PARALLEL"];
  if (act === "add_residual" || gated) passes.push("FUSE_RESIDUAL_ADD");
  return wrapCustomIR(`SPLIT_K_REDUCE_${act.toUpperCase()}`, [256, 1, 1], wgsl, passes, [
    `REDUCE out[${rowsLabel(M)}, ${N}] = epilogue(sum of ${kSplit} K-slices), bias=${hasBias}, act=${act}`,
  ]);
}

/**
 * Fused GEGLU activation over packed `[M, 2*D]` projection output:
 *   out[m, d] = x[m, d] * gelu(x[m, d + D])
 */
export function compileGeGluIR(M: number, D: number): CompiledKernelIR {
  const total = M * D;
  const wgsl = `
@group(0) @binding(0) var<storage, read_write> outY: array<f32>;
@group(0) @binding(1) var<storage, read> inX: array<f32>;
${GELU_FN}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx: u32 = gid.x;
  if (idx >= ${total}u) { return; }
  let m: u32 = idx / ${D}u;
  let d: u32 = idx % ${D}u;
  let base: u32 = m * ${2 * D}u;
  let a: f32 = inX[base + d];
  let g: f32 = inX[base + ${D}u + d];
  outY[idx] = a * geluExact(g);
}`;
  return wrapCustomIR("FUSED_GEGLU", [256, 1, 1], wgsl, ["FUSE_GEGLU"], [
    `GEGLU out[${M}, ${D}] = X[:, 0:${D}] * gelu(X[:, ${D}:${2 * D}])`,
  ]);
}

/**
 * Implicit-GEMM Tiled 3×3 Conv2D in NHWC layout with f16-packed OHWI weights (`vec4<f32>` `8×8` upcast!):
 *   Input:  `inX` [H, W, C_in]
 *   Weight: `weightF16` [C_out, ceil(9*C_in/2)] (OHWI f16x2 packed)
 *   Bias:   `bias` [C_out] (optional)
 *   Skip:   `skipIn` [H_out, W_out, C_out] (optional, for fused residual + ReLU in TAESD/ResNet!)
 *   Output: `outY` [H_out, W_out, C_out]
 *
 * Tile: 64 spatial pixels × 128 output channels × 16 K (`@workgroup_size(16, 8)`, `8×2` `vec4<f32>` reg tile).
 */
export function compileF16Conv2d3x3IR(
  H: number,
  W: number,
  cIn: number,
  cOut: number,
  stride = 1,
  hasBias = true,
  reluOut = false,
  hasSkip = false,
): CompiledKernelIR {
  const hOut = stride === 1 ? H : Math.floor((H + 1) / 2);
  const wOut = stride === 1 ? W : Math.floor((W + 1) / 2);
  const M = hOut * wOut;
  const K = 9 * cIn;
  const kPairs = Math.ceil(K / 2);

  let nextBind = 3;
  const biasBind = hasBias
    ? `@group(0) @binding(${nextBind++}) var<storage, read> bias: array<f32>;`
    : ``;
  const skipBind = hasSkip
    ? `@group(0) @binding(${nextBind++}) var<storage, read> skipIn: array<f32>;`
    : ``;

  const biasExpr = (gn: string) => (hasBias ? ` + bias[${gn}]` : ``);
  const skipExpr = (gm: string, gn: string) => (hasSkip ? ` + skipIn[${gm} * ${cOut}u + ${gn}]` : ``);
  const actExpr = (v: string) => (reluOut ? `max(${v}, 0.0)` : v);

  const bn = cOut <= 64 ? 64 : 128;
  const wgX = bn === 64 ? 8 : 16;
  const numThreads = wgX * 8;
  const bn4 = bn / 4;
  const strideB4 = bn4 + 1; // 17 for BN=64, 33 for BN=128
  const bLoadPairs = bn4 * 8; // 128 for BN=64, 256 for BN=128

  const accDecls: string[] = [];
  for (let tm = 0; tm < 8; tm++) {
    accDecls.push(`  var acc_${tm}_0: vec4<f32> = vec4<f32>(0.0); var acc_${tm}_1: vec4<f32> = vec4<f32>(0.0);`);
  }
  const fmaLines: string[] = [];
  for (let tm = 0; tm < 8; tm++) {
    fmaLines.push(`      let a_${tm}: f32 = tileA[kk * 68u + lid.y * 8u + ${tm}u];`);
  }
  fmaLines.push(`      let b_0: vec4<f32> = tileB[kk * ${strideB4}u + lid.x * 2u];`);
  fmaLines.push(`      let b_1: vec4<f32> = tileB[kk * ${strideB4}u + lid.x * 2u + 1u];`);
  for (let tm = 0; tm < 8; tm++) {
    fmaLines.push(`      acc_${tm}_0 = fma(vec4<f32>(a_${tm}), b_0, acc_${tm}_0);`);
    fmaLines.push(`      acc_${tm}_1 = fma(vec4<f32>(a_${tm}), b_1, acc_${tm}_1);`);
  }

  const comps = ["x", "y", "z", "w"] as const;
  const storeLines: string[] = [];
  for (let tm = 0; tm < 8; tm++) {
    storeLines.push(`  { let gm: u32 = wgRow + lid.y * 8u + ${tm}u;`);
    storeLines.push(`    if (gm < ${M}u) {`);
    for (let t4 = 0; t4 < 2; t4++) {
      storeLines.push(`      let gnBase_${t4}: u32 = wgCol + (lid.x * 2u + ${t4}u) * 4u;`);
      for (let q = 0; q < 4; q++) {
        const gn = `(gnBase_${t4} + ${q}u)`;
        storeLines.push(
          `      if (${gn} < ${cOut}u) { let val: f32 = acc_${tm}_${t4}.${comps[q]}${biasExpr(gn)}${skipExpr("gm", gn)}; outY[gm * ${cOut}u + ${gn}] = ${actExpr("val")}; }`,
        );
      }
    }
    storeLines.push(`    } }`);
  }

  const wgsl = `
@group(0) @binding(0) var<storage, read_write> outY: array<f32>;
@group(0) @binding(1) var<storage, read> inX: array<f32>;
@group(0) @binding(2) var<storage, read> weightF16: array<u32>;
${biasBind}
${skipBind}

var<workgroup> tileA: array<f32, 1088>;                 // 16 * 68
var<workgroup> tileB: array<vec4<f32>, ${16 * strideB4}>; // 16 * ${strideB4}

@compute @workgroup_size(${wgX}, 8)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let wgRow: u32 = wg_id.y * 64u;
  let wgCol: u32 = wg_id.x * ${bn}u;
  let tid: u32 = lid.y * ${wgX}u + lid.x;
${accDecls.join("\n")}

  for (var kt: u32 = 0u; kt < ${K}u; kt += 16u) {
    // Cooperative implicit-im2col load tileA [16 x 64] transposed
    for (var i: u32 = tid; i < 1024u; i += ${numThreads}u) {
      let r: u32 = i >> 4u;
      let c: u32 = i & 15u;
      let gm: u32 = wgRow + r;
      let gk: u32 = kt + c;
      var v: f32 = 0.0;
      if (gm < ${M}u && gk < ${K}u) {
        let oy: i32 = i32(gm / ${wOut}u);
        let ox: i32 = i32(gm % ${wOut}u);
        let kPos: u32 = gk / ${cIn}u;
        let ci: u32 = gk % ${cIn}u;
        let ky: i32 = i32(kPos / 3u);
        let kx: i32 = i32(kPos % 3u);
        let iy: i32 = oy * ${stride} + ky - 1;
        let ix: i32 = ox * ${stride} + kx - 1;
        if (iy >= 0 && iy < ${H} && ix >= 0 && ix < ${W}) {
          v = inX[(u32(iy) * ${W}u + u32(ix)) * ${cIn}u + ci];
        }
      }
      tileA[c * 68u + r] = v;
    }

    // Cooperative load tileB [16 x ${bn4} vec4] from f16x2 packed OHWI weights
    for (var i: u32 = tid; i < ${bLoadPairs}u; i += ${numThreads}u) {
      let n4: u32 = i >> 3u;
      let kp: u32 = i & 7u;
      let gn0: u32 = wgCol + n4 * 4u;
      let gk0: u32 = kt + kp * 2u;
      let kIdx: u32 = gk0 >> 1u;
      var v0 = vec2<f32>(0.0); var v1 = vec2<f32>(0.0);
      var v2 = vec2<f32>(0.0); var v3 = vec2<f32>(0.0);
      if (kIdx < ${kPairs}u) {
        if (gn0 + 0u < ${cOut}u) { v0 = unpack2x16float(weightF16[(gn0 + 0u) * ${kPairs}u + kIdx]); }
        if (gn0 + 1u < ${cOut}u) { v1 = unpack2x16float(weightF16[(gn0 + 1u) * ${kPairs}u + kIdx]); }
        if (gn0 + 2u < ${cOut}u) { v2 = unpack2x16float(weightF16[(gn0 + 2u) * ${kPairs}u + kIdx]); }
        if (gn0 + 3u < ${cOut}u) { v3 = unpack2x16float(weightF16[(gn0 + 3u) * ${kPairs}u + kIdx]); }
        if (gk0 + 1u >= ${K}u) { v0.y = 0.0; v1.y = 0.0; v2.y = 0.0; v3.y = 0.0; }
      }
      tileB[(kp * 2u) * ${strideB4}u + n4] = vec4<f32>(v0.x, v1.x, v2.x, v3.x);
      tileB[(kp * 2u + 1u) * ${strideB4}u + n4] = vec4<f32>(v0.y, v1.y, v2.y, v3.y);
    }
    workgroupBarrier();

    for (var kk: u32 = 0u; kk < 16u; kk++) {
${fmaLines.join("\n")}
    }
    workgroupBarrier();
  }
${storeLines.join("\n")}
}`;
  const passes: KPassName[] = ["IMPLICIT_GEMM_CONV2D", "PACK_F16_WEIGHTS", "VECTORIZE_VEC4", "REGISTER_BLOCK_2ROWS"];
  if (hasSkip) passes.push("FUSE_RESIDUAL_ADD");
  return wrapCustomIR(`CONV2D_3X3_S${stride}`, [wgX, 8, 1], wgsl, passes, [
    `IMPLICIT_GEMM.vec4 CONV2D [${H}x${W}x${cIn}] -> [${hOut}x${wOut}x${cOut}] (k=3, s=${stride}, p=1)`,
    `UPCAST TILE 64x${bn}x16 OHWI f16x2, bias=${hasBias}, skip=${hasSkip}, relu=${reluOut}`,
  ]);
}

/**
 * Fused NHWC GroupNorm(numGroups=32) + optional SiLU activation!
 * Dispatch: [numGroups, 1, 1], @workgroup_size(256).
 */
export function compileGroupNormIR(
  HW: number,
  C: number,
  numGroups = 32,
  eps = 1e-5,
  applySilu = false,
): CompiledKernelIR {
  const cPerG = C / numGroups;
  const elemsPerG = HW * cPerG;
  const outExpr = applySilu ? `silu(y)` : `y`;
  const wgsl = `
@group(0) @binding(0) var<storage, read_write> outY: array<f32>;
@group(0) @binding(1) var<storage, read> inX: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;

var<workgroup> smemSum: array<f32, 256>;
var<workgroup> smemSq: array<f32, 256>;
${applySilu ? SILU_FN : ""}

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let g: u32 = wg_id.x;
  let tid: u32 = lid.x;
  let cStart: u32 = g * ${cPerG}u;

  var s1: f32 = 0.0;
  var s2: f32 = 0.0;
  for (var i: u32 = tid; i < ${elemsPerG}u; i += 256u) {
    let p: u32 = i / ${cPerG}u;
    let cLoc: u32 = i % ${cPerG}u;
    let v: f32 = inX[p * ${C}u + cStart + cLoc];
    s1 += v;
    s2 += v * v;
  }
  smemSum[tid] = s1;
  smemSq[tid] = s2;
  workgroupBarrier();
  for (var st: u32 = 128u; st > 0u; st >>= 1u) {
    if (tid < st) {
      smemSum[tid] += smemSum[tid + st];
      smemSq[tid] += smemSq[tid + st];
    }
    workgroupBarrier();
  }
  let mean: f32 = smemSum[0] / ${elemsPerG}.0;
  let variance: f32 = max(smemSq[0] / ${elemsPerG}.0 - mean * mean, 0.0);
  let invStd: f32 = inverseSqrt(variance + ${eps});

  for (var i: u32 = tid; i < ${elemsPerG}u; i += 256u) {
    let p: u32 = i / ${cPerG}u;
    let cLoc: u32 = i % ${cPerG}u;
    let ch: u32 = cStart + cLoc;
    let idx: u32 = p * ${C}u + ch;
    let y: f32 = (inX[idx] - mean) * invStd * weight[ch] + bias[ch];
    outY[idx] = ${outExpr};
  }
}`;
  const passes: KPassName[] = applySilu
    ? ["FUSE_GROUPNORM_SILU", "PARALLEL_TREE_REDUCE"]
    : ["PARALLEL_TREE_REDUCE"];
  return wrapCustomIR(applySilu ? "GROUPNORM_SILU" : "GROUPNORM", [256, 1, 1], wgsl, passes, [
    `GROUPNORM(G=${numGroups}) [${HW}, ${C}] eps=${eps}, silu=${applySilu}`,
  ]);
}

/**
 * Vectorized LayerNorm over last axis `[M, C]`.
 * Dispatch: [M, 1, 1], @workgroup_size(256).
 */
export function compileLayerNormIR(M: Rows, C: number, eps = 1e-5): CompiledKernelIR {
  const wgsl = `
@group(0) @binding(0) var<storage, read_write> outY: array<f32>;
@group(0) @binding(1) var<storage, read> inX: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;

var<workgroup> smemSum: array<f32, 256>;
var<workgroup> smemSq: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let row: u32 = wg_id.x;
${rowsIsDynamic(M) ? `` : `  if (row >= ${M}u) { return; }\n`}  let tid: u32 = lid.x;
  let base: u32 = row * ${C}u;

  var s1: f32 = 0.0;
  var s2: f32 = 0.0;
  for (var c: u32 = tid; c < ${C}u; c += 256u) {
    let v: f32 = inX[base + c];
    s1 += v;
    s2 += v * v;
  }
  smemSum[tid] = s1;
  smemSq[tid] = s2;
  workgroupBarrier();
  for (var st: u32 = 128u; st > 0u; st >>= 1u) {
    if (tid < st) {
      smemSum[tid] += smemSum[tid + st];
      smemSq[tid] += smemSq[tid + st];
    }
    workgroupBarrier();
  }
  let mean: f32 = smemSum[0] / ${C}.0;
  let variance: f32 = max(smemSq[0] / ${C}.0 - mean * mean, 0.0);
  let invStd: f32 = inverseSqrt(variance + ${eps});

  for (var c: u32 = tid; c < ${C}u; c += 256u) {
    outY[base + c] = (inX[base + c] - mean) * invStd * weight[c] + bias[c];
  }
}`;
  return wrapCustomIR("LAYERNORM", [256, 1, 1], wgsl, ["PARALLEL_TREE_REDUCE"], [
    `LAYERNORM [${rowsLabel(M)}, ${C}] eps=${eps}`,
  ]);
}

/**
 * Online FlashAttention-style Multi-Head Attention (Self-Attn, Causal CLIP Attn, Cross-Attn)!
 * - `Q: [M_q, D]`, `K: [M_kv, D]`, `V: [M_kv, D]`, `out: [M_q, D]` (where `D = nHeads * headDim`).
 * - Never materializes `[M_q, M_kv]` score matrices!
 * - When `captureHeatmap = true` (Cross-Attn with `M_kv = 77`), writes mean-over-heads
 *   per-token attention probabilities into binding 4 (`attnMap[tok * M_q + q]`)!
 * - Dispatch: [ceil(M_q / 64), nHeads, 1], @workgroup_size(64).
 */
export function compileMultiHeadAttnIR(
  mQ: number,
  mKv: number,
  nHeads: number,
  headDim: number,
  causal = false,
  captureHeatmap = false,
  hasSubgroups = false,
): CompiledKernelIR {
  const D = nHeads * headDim;
  const scale = 1.0 / Math.sqrt(headDim);
  const headDim4 = headDim / 4;
  const mapBinding = captureHeatmap
    ? `@group(0) @binding(4) var<storage, read_write> attnMap: array<f32>;`
    : ``;

  // Fast-path: 16-lane Subgroup FlashAttention when headDim == 64 (headDim4 == 16) and !captureHeatmap!
  // Each thread holds ONLY 1 vec4<f32> of Q and 1 vec4<f32> of acc (8 regs total, ZERO register spills!),
  // 16 lanes read 100% coalesced K/V vectors, and subgroupShuffleXor reduces+broadcasts dot(q,k) in 4 cycles
  // with ZERO workgroupBarrier()s!
  if (!captureHeatmap && headDim4 === 16 && hasSubgroups) {
    const wgsl = `
enable subgroups;

@group(0) @binding(0) var<storage, read_write> outY: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> qBuf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> kBuf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> vBuf: array<vec4<f32>>;

@compute @workgroup_size(16, 4)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let lane: u32 = lid.x; // 0..15 (each lane owns 1 vec4 = 4 dims of headDim=64)
  let qIdx: u32 = wg_id.x * 4u + lid.y;
  let h: u32 = wg_id.y;
  let validQ: bool = qIdx < ${mQ}u;

  let d4: u32 = ${D / 4}u;
  let hOff4: u32 = h * 16u;
  let qBase: u32 = min(qIdx, ${mQ - 1}u) * d4 + hOff4;

  let qVal: vec4<f32> = qBuf[qBase + lane];
  var acc: vec4<f32> = vec4<f32>(0.0);
  var maxS: f32 = -1e30;
  var sumE: f32 = 0.0;

${!causal && mKv >= 512 ? `  // Combine four keys per online softmax update. Clamp tail loads, then
  // mask the padded scores before the max and their weights before the sum.
  for (var kv = 0u; kv < ${mKv}u; kv += 4u) {
    let ix = kv + vec4u(0, 1, 2, 3);
    let base = min(ix, vec4u(${mKv - 1}u)) * d4 + (hOff4 + lane);
    var scores = vec4f(dot(qVal, kBuf[base.x]), dot(qVal, kBuf[base.y]),
                       dot(qVal, kBuf[base.z]), dot(qVal, kBuf[base.w]));
    scores += subgroupShuffleXor(scores, 8u);
    scores += subgroupShuffleXor(scores, 4u);
    scores += subgroupShuffleXor(scores, 2u);
    scores += subgroupShuffleXor(scores, 1u);
    let valid = ix < vec4u(${mKv}u);
    scores = select(vec4f(-1e30), scores * ${scale}, valid);
    let newMax = max(maxS, max(max(scores.x, scores.y), max(scores.z, scores.w)));
    let rescale = exp(maxS - newMax);
    let p = select(vec4f(0), exp(scores - newMax), valid);
    sumE = sumE * rescale + dot(p, vec4f(1));
    maxS = newMax;
    acc = acc * rescale + p.x * vBuf[base.x] + p.y * vBuf[base.y]
                        + p.z * vBuf[base.z] + p.w * vBuf[base.w];
  }` : `  for (var kv: u32 = 0u; kv < ${mKv}u; kv++) {
    let kBase: u32 = kv * d4 + hOff4;
    var pDot: f32 = dot(qVal, kBuf[kBase + lane]);
    // 16-lane butterfly reduction (reduces AND broadcasts exact dot to all 16 lanes in 4 instructions!)
    pDot += subgroupShuffleXor(pDot, 8u);
    pDot += subgroupShuffleXor(pDot, 4u);
    pDot += subgroupShuffleXor(pDot, 2u);
    pDot += subgroupShuffleXor(pDot, 1u);

    let sc: f32 = ${causal ? `select(-1e30, pDot * ${scale}, kv <= qIdx)` : `pDot * ${scale}`};
    let newMax: f32 = max(maxS, sc);
    let rescale: f32 = exp(maxS - newMax);
    let p: f32 = ${causal ? `select(0.0, exp(sc - newMax), kv <= qIdx)` : `exp(sc - newMax)`};
    sumE = sumE * rescale + p;
    maxS = newMax;
    acc = acc * rescale + p * vBuf[kBase + lane];
  }`}

  if (validQ) {
    outY[qBase + lane] = acc * (1.0 / max(sumE, 1e-12));
  }
}`;
    const kind = causal ? "CAUSAL_SELF_ATTN" : "ONLINE_SELF_ATTN";
    return wrapCustomIR(kind, [16, 4, 1], wgsl, ["ONLINE_FLASH_ATTN", "SUBGROUP_REDUCE", "VECTORIZE_VEC4"], [
      `${kind}.subgroup16 Q[${mQ}, ${D}] @ K[${mKv}, ${D}]^T (heads=${nHeads}, headDim=${headDim})`,
      `16-lane subgroupShuffleXor dot + coalesced vec4 K/V`,
    ]);
  }

  // When capturing heatmap (M_kv = 77, small!), 2-pass exact softmax lets us write exact
  // normalized probabilities `exp(s - max) / sum` for head 0..nHeads directly!
  // For general self-attention (M_kv up to 4096), single-pass online softmax (FlashAttention)!
  const wgsl = captureHeatmap
    ? `
@group(0) @binding(0) var<storage, read_write> outY: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> qBuf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> kBuf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> vBuf: array<vec4<f32>>;
${mapBinding}

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let qIdx: u32 = wg_id.x * 64u + lid.x;
  let h: u32 = wg_id.y;
  if (qIdx >= ${mQ}u) { return; }

  let d4: u32 = ${D / 4}u;
  let hOff4: u32 = h * ${headDim4}u;
  let qBase: u32 = qIdx * d4 + hOff4;

  var qReg: array<vec4<f32>, ${headDim4}>;
  for (var d: u32 = 0u; d < ${headDim4}u; d++) { qReg[d] = qBuf[qBase + d]; }

  var scores: array<f32, ${mKv}>;
  var maxS: f32 = -1e30;
  for (var kv: u32 = 0u; kv < ${mKv}u; kv++) {
    let kBase: u32 = kv * d4 + hOff4;
    var dotV: f32 = 0.0;
    for (var d: u32 = 0u; d < ${headDim4}u; d++) { dotV += dot(qReg[d], kBuf[kBase + d]); }
    let sc: f32 = dotV * ${scale};
    scores[kv] = sc;
    maxS = max(maxS, sc);
  }
  var sumE: f32 = 0.0;
  for (var kv: u32 = 0u; kv < ${mKv}u; kv++) {
    let e: f32 = exp(scores[kv] - maxS);
    scores[kv] = e;
    sumE += e;
  }
  let invS: f32 = 1.0 / max(sumE, 1e-12);
  var acc: array<vec4<f32>, ${headDim4}>;
  for (var d: u32 = 0u; d < ${headDim4}u; d++) { acc[d] = vec4<f32>(0.0); }
  for (var kv: u32 = 0u; kv < ${mKv}u; kv++) {
    let p: f32 = scores[kv] * invS;
    // Race-free per-head storage [nHeads, mKv, mQ] -> averaged across all heads!
    attnMap[(h * ${mKv}u + kv) * ${mQ}u + qIdx] = p;
    let vBase: u32 = kv * d4 + hOff4;
    for (var d: u32 = 0u; d < ${headDim4}u; d++) {
      acc[d] += p * vBuf[vBase + d];
    }
  }
  for (var d: u32 = 0u; d < ${headDim4}u; d++) {
    outY[qBase + d] = acc[d];
  }
}`
    : `
@group(0) @binding(0) var<storage, read_write> outY: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> qBuf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> kBuf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> vBuf: array<vec4<f32>>;

// Shared-memory tiled FlashAttention (capped <= 16 KB for any headDim)
var<workgroup> kSmem: array<vec4<f32>, ${(headDim <= 64 ? 32 : 16) * headDim4}>;
var<workgroup> vSmem: array<vec4<f32>, ${(headDim <= 64 ? 32 : 16) * headDim4}>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tid: u32 = lid.x;
  let qIdx: u32 = wg_id.x * 64u + tid;
  let h: u32 = wg_id.y;
  let validQ: bool = qIdx < ${mQ}u;

  let d4: u32 = ${D / 4}u;
  let hOff4: u32 = h * ${headDim4}u;
  let qBase: u32 = min(qIdx, ${mQ - 1}u) * d4 + hOff4;

  var qReg: array<vec4<f32>, ${headDim4}>;
  var acc: array<vec4<f32>, ${headDim4}>;
  for (var d: u32 = 0u; d < ${headDim4}u; d++) {
    qReg[d] = qBuf[qBase + d];
    acc[d] = vec4<f32>(0.0);
  }

  let kvLimit: u32 = ${causal ? `qIdx + 1u` : `${mKv}u`};
  var maxS: f32 = -1e30;
  var sumE: f32 = 0.0;

  for (var kvTile: u32 = 0u; kvTile < ${mKv}u; kvTile += ${headDim <= 64 ? 32 : 16}u) {
    // Cooperative load K and V tile into shared memory
    for (var i: u32 = tid; i < ${(headDim <= 64 ? 32 : 16) * headDim4}u; i += 64u) {
      let rowLoc: u32 = i / ${headDim4}u;
      let d: u32 = i % ${headDim4}u;
      let kv: u32 = kvTile + rowLoc;
      if (kv < ${mKv}u) {
        let base: u32 = kv * d4 + hOff4 + d;
        kSmem[i] = kBuf[base];
        vSmem[i] = vBuf[base];
      } else {
        kSmem[i] = vec4<f32>(0.0);
        vSmem[i] = vec4<f32>(0.0);
      }
    }
    workgroupBarrier();

    if (validQ) {
      let tileEnd: u32 = min(${headDim <= 64 ? 32 : 16}u, ${mKv}u - kvTile);
      for (var t: u32 = 0u; t < tileEnd; t++) {
        let kv: u32 = kvTile + t;
        if (kv < kvLimit) {
          let sBase: u32 = t * ${headDim4}u;
          var dotV: f32 = 0.0;
          for (var d: u32 = 0u; d < ${headDim4}u; d++) { dotV += dot(qReg[d], kSmem[sBase + d]); }
          let sc: f32 = dotV * ${scale};
          let newMax: f32 = max(maxS, sc);
          let rescale: f32 = exp(maxS - newMax);
          let p: f32 = exp(sc - newMax);
          sumE = sumE * rescale + p;
          maxS = newMax;
          for (var d: u32 = 0u; d < ${headDim4}u; d++) {
            acc[d] = acc[d] * rescale + p * vSmem[sBase + d];
          }
        }
      }
    }
    workgroupBarrier();
  }

  if (validQ) {
    let invS: f32 = 1.0 / max(sumE, 1e-12);
    for (var d: u32 = 0u; d < ${headDim4}u; d++) {
      outY[qBase + d] = acc[d] * invS;
    }
  }
}`;

  const kind = captureHeatmap ? "CROSS_ATTN_HEATMAP" : causal ? "CAUSAL_SELF_ATTN" : "ONLINE_SELF_ATTN";
  return wrapCustomIR(kind, [64, 1, 1], wgsl, ["ONLINE_FLASH_ATTN", "VECTORIZE_VEC4"], [
    `${kind} Q[${mQ}, ${D}] @ K[${mKv}, ${D}]^T (heads=${nHeads}, headDim=${headDim})`,
  ]);
}

/** Add broadcast time embedding `[C]` to NHWC tensor `[HW, C]` in-place (or into out). */
export function compileAddTimeEmbIR(HW: number, C: number): CompiledKernelIR {
  const total = HW * C;
  const wgsl = `
@group(0) @binding(0) var<storage, read_write> outY: array<f32>;
@group(0) @binding(1) var<storage, read> inX: array<f32>;
@group(0) @binding(2) var<storage, read> tEmb: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i: u32 = gid.x;
  if (i >= ${total}u) { return; }
  outY[i] = inX[i] + tEmb[i % ${C}u];
}`;
  return wrapCustomIR("ADD_TIME_EMB", [256, 1, 1], wgsl, ["FUSE_RESIDUAL_ADD"], [
    `BROADCAST_ADD out[${HW}, ${C}] = inX + timeEmb[0..${C - 1}]`,
  ]);
}

/** Elementwise residual add: out[i] = a[i] + b[i]. Supports 2D grid wrapping for >16M elements! */
export function compileAddIR(total: number): CompiledKernelIR {
  const isV4 = total % 4 === 0;
  const count = isV4 ? total / 4 : total;
  const elemT = isV4 ? "vec4<f32>" : "f32";
  const wgsl = `
@group(0) @binding(0) var<storage, read_write> outY: array<${elemT}>;
@group(0) @binding(1) var<storage, read> a: array<${elemT}>;
@group(0) @binding(2) var<storage, read> b: array<${elemT}>;

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let i: u32 = (wg_id.y * 32768u + wg_id.x) * 256u + lid.x;
  if (i >= ${count}u) { return; }
  outY[i] = a[i] + b[i];
}`;
  return wrapCustomIR("RESIDUAL_ADD", [256, 1, 1], wgsl, ["VECTORIZE_VEC4", "FUSE_RESIDUAL_ADD"], [
    `ADD out[${total}] = a + b`,
  ]);
}

/** Concatenate two NHWC tensors `[HW, C1]` and `[HW, C2]` along channels -> `[HW, C1 + C2]`. */
export function compileConcatChannelsIR(HW: number, c1: number, c2: number): CompiledKernelIR {
  const cOut = c1 + c2;
  const total = HW * cOut;
  const wgsl = `
@group(0) @binding(0) var<storage, read_write> outY: array<f32>;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx: u32 = gid.x;
  if (idx >= ${total}u) { return; }
  let p: u32 = idx / ${cOut}u;
  let c: u32 = idx % ${cOut}u;
  if (c < ${c1}u) {
    outY[idx] = a[p * ${c1}u + c];
  } else {
    outY[idx] = b[p * ${c2}u + (c - ${c1}u)];
  }
}`;
  return wrapCustomIR("CONCAT_SKIP", [256, 1, 1], wgsl, [], [
    `CONCAT_C [${HW}, ${c1}] ++ [${HW}, ${c2}] -> [${HW}, ${cOut}]`,
  ]);
}

/** Nearest-neighbor 2× spatial upsample in NHWC using vec4<f32>: `[H, W, C] -> [2H, 2W, C]` (2D grid wrap!). */
export function compileUpsample2xIR(H: number, W: number, C: number): CompiledKernelIR {
  const H2 = H * 2;
  const W2 = W * 2;
  const C4 = C / 4;
  const total4 = H2 * W2 * C4;
  const wgsl = `
@group(0) @binding(0) var<storage, read_write> outY: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> inX: array<vec4<f32>>;

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let idx: u32 = (wg_id.y * 32768u + wg_id.x) * 256u + lid.x;
  if (idx >= ${total4}u) { return; }
  let c4: u32 = idx % ${C4}u;
  let p: u32 = idx / ${C4}u;
  let oy: u32 = p / ${W2}u;
  let ox: u32 = p % ${W2}u;
  let iy: u32 = oy >> 1u;
  let ix: u32 = ox >> 1u;
  outY[idx] = inX[(iy * ${W}u + ix) * ${C4}u + c4];
}`;
  return wrapCustomIR("UPSAMPLE_2X", [256, 1, 1], wgsl, ["VECTORIZE_VEC4"], [
    `NEAREST_2X.vec4 [${H}x${W}x${C}] -> [${H2}x${W2}x${C}]`,
  ]);
}

/**
 * Single-head 512-dim Self-Attention for AutoencoderKL VAE mid_block (`64×64 = 4096` tokens, `D = 512`).
 * Uses 1 workgroup per query pixel (`@workgroup_size(128)` -> 128 `vec4<f32>` = 512 dims)
 * so Q fits in registers (`1 vec4` per thread!) with zero register spilling!
 */
export function compileVaeMidAttnIR(mQ = 4096, D = 512, hasSubgroups = false): CompiledKernelIR {
  const D4 = D / 4; // 128
  const scale = 1.0 / Math.sqrt(D);
  if (hasSubgroups) {
    // Ping-pong 2×8-float smem + subgroupAdd -> drops from 9 barriers/iter to 1 barrier/iter!
    const wgsl = `
enable subgroups;

@group(0) @binding(0) var<storage, read_write> outY: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> qBuf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> kBuf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> vBuf: array<vec4<f32>>;

var<workgroup> sgPart: array<f32, 16>; // 2 ping-pong slots of up to 8 subgroups

@compute @workgroup_size(128)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(subgroup_invocation_id) sgLane: u32,
  @builtin(subgroup_size) sgSize: u32
) {
  let qIdx: u32 = wg_id.x;
  let tid: u32 = lid.x;
  if (qIdx >= ${mQ}u) { return; }

  let sgId: u32 = tid / sgSize;
  let numSg: u32 = 128u / sgSize;
  let qVal: vec4<f32> = qBuf[qIdx * ${D4}u + tid];
  var acc: vec4<f32> = vec4<f32>(0.0);
  var maxS: f32 = -1e30;
  var sumE: f32 = 0.0;

  for (var kv: u32 = 0u; kv < ${mQ}u; kv++) {
    let kBase: u32 = kv * ${D4}u;
    let sgSum: f32 = subgroupAdd(dot(qVal, kBuf[kBase + tid]));
    let slot: u32 = (kv & 1u) * 8u;
    if (sgLane == 0u) { sgPart[slot + sgId] = sgSum; }
    workgroupBarrier();
    var totalDot: f32 = 0.0;
    for (var s: u32 = 0u; s < numSg; s++) { totalDot += sgPart[slot + s]; }
    let sc: f32 = totalDot * ${scale};
    let newMax: f32 = max(maxS, sc);
    let rescale: f32 = exp(maxS - newMax);
    let p: f32 = exp(sc - newMax);
    sumE = sumE * rescale + p;
    maxS = newMax;
    acc = acc * rescale + p * vBuf[kBase + tid];
  }
  outY[qIdx * ${D4}u + tid] = acc * (1.0 / max(sumE, 1e-12));
}`;
    return wrapCustomIR("VAE_MID_ATTN", [128, 1, 1], wgsl, ["ONLINE_FLASH_ATTN", "SUBGROUP_REDUCE", "VECTORIZE_VEC4"], [
      `ONLINE_ATTN.1head.subgroupAdd Q[${mQ}, ${D}] @ K[${mQ}, ${D}]^T (1 barrier/iter)`,
    ]);
  }
  const wgsl = `
@group(0) @binding(0) var<storage, read_write> outY: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> qBuf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> kBuf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> vBuf: array<vec4<f32>>;

var<workgroup> smem: array<f32, 128>;

@compute @workgroup_size(128)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let qIdx: u32 = wg_id.x;
  let tid: u32 = lid.x;
  if (qIdx >= ${mQ}u) { return; }

  let qVal: vec4<f32> = qBuf[qIdx * ${D4}u + tid];
  var acc: vec4<f32> = vec4<f32>(0.0);
  var maxS: f32 = -1e30;
  var sumE: f32 = 0.0;

  for (var kv: u32 = 0u; kv < ${mQ}u; kv++) {
    let kBase: u32 = kv * ${D4}u;
    smem[tid] = dot(qVal, kBuf[kBase + tid]);
    workgroupBarrier();
    for (var st: u32 = 64u; st > 0u; st >>= 1u) {
      if (tid < st) { smem[tid] += smem[tid + st]; }
      workgroupBarrier();
    }
    let sc: f32 = smem[0] * ${scale};
    let newMax: f32 = max(maxS, sc);
    let rescale: f32 = exp(maxS - newMax);
    let p: f32 = exp(sc - newMax);
    sumE = sumE * rescale + p;
    maxS = newMax;
    acc = acc * rescale + p * vBuf[kBase + tid];
    workgroupBarrier();
  }
  outY[qIdx * ${D4}u + tid] = acc * (1.0 / max(sumE, 1e-12));
}`;
  return wrapCustomIR("VAE_MID_ATTN", [128, 1, 1], wgsl, ["ONLINE_FLASH_ATTN", "VECTORIZE_VEC4"], [
    `ONLINE_ATTN.1head Q[${mQ}, ${D}] @ K[${mQ}, ${D}]^T`,
  ]);
}

/** TAESD latent clamp: `out[i] = 3.0 * tanh(x[i] / 3.0)` (matches madebyollin/taesd). */
export function compileTaesdClampIR(total: number): CompiledKernelIR {
  const wgsl = `
@group(0) @binding(0) var<storage, read_write> outY: array<f32>;
@group(0) @binding(1) var<storage, read> inX: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i: u32 = gid.x;
  if (i >= ${total}u) { return; }
  outY[i] = 3.0 * tanh(clamp(inX[i] / 3.0, -10.0, 10.0));
}`;
  return wrapCustomIR("TAESD_CLAMP", [256, 1, 1], wgsl, [], [`CLAMP 3*tanh(z/3) [${total}]`]);
}

/** Scale a buffer by a scalar constant (e.g. `1 / 0.18215` for VAE decode). */
export function compileScaleIR(total: number, scale: number): CompiledKernelIR {
  const wgsl = `
@group(0) @binding(0) var<storage, read_write> outY: array<f32>;
@group(0) @binding(1) var<storage, read> inX: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i: u32 = gid.x;
  if (i >= ${total}u) { return; }
  outY[i] = inX[i] * ${scale};
}`;
  return wrapCustomIR("SCALE_LATENT", [256, 1, 1], wgsl, [], [`MUL [${total}] * ${scale}`]);
}

/** CLIP token + position embedding lookup on GPU (`[77, 1024]`). */
export function compileClipEmbedIR(seqLen = 77, dim = 1024): CompiledKernelIR {
  const total = seqLen * dim;
  const wgsl = `
@group(0) @binding(0) var<storage, read_write> outY: array<f32>;
@group(0) @binding(1) var<storage, read> tokenIds: array<u32>;
@group(0) @binding(2) var<storage, read> tokEmbF16: array<u32>;
@group(0) @binding(3) var<storage, read> posEmbF16: array<u32>;
${UNPACK_F16_FN}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx: u32 = gid.x;
  if (idx >= ${total}u) { return; }
  let pos: u32 = idx / ${dim}u;
  let d: u32 = idx % ${dim}u;
  let tokId: u32 = tokenIds[pos];
  let tIdx: u32 = tokId * ${dim}u + d;
  let pIdx: u32 = pos * ${dim}u + d;
  outY[idx] = unpackF16At(tokEmbF16[tIdx >> 1u], tIdx) + unpackF16At(posEmbF16[pIdx >> 1u], pIdx);
}`;
  return wrapCustomIR("CLIP_EMBED", [256, 1, 1], wgsl, ["PACK_F16_WEIGHTS"], [
    `EMBED [${seqLen}, ${dim}] = tokEmb[ids] + posEmb[0..${seqLen - 1}]`,
  ]);
}
