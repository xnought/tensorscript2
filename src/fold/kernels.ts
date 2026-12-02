/**
 * WebGPU kernels for SimpleFold (flow-matching protein folding DiT) and the ESM2 protein language model.
 *
 * Token tensors are row-major `[rows, C]` f32. Dense layers reuse the f16-packed tiled GEMM
 * (`compileF16LinearIR`) and LayerNorm from the diffusion kernels; this file adds what a DiT
 * over atoms + residues needs on top:
 *
 *   - adaLN-Zero modulation read from a per-step table (one row per sampler step, selected by a
 *     GPU-side step counter, so conditioning costs zero dispatches inside the sampling loop)
 *   - axial RoPE + RMS QK-norm
 *   - global and windowed (32 queries x 128 keys) online-softmax attention
 *   - atom <-> residue pooling and Fourier position features
 *
 * Every row count is a `Rows`: pass `{ dim }` to read it from a `dims: array<u32>` binding
 * (the last binding of these kernels) instead of baking it into the shader, so one pipeline
 * serves every sequence length.
 */
import { dimsBinding, type Rows, rowsExpr, rowsLabel } from "../diffusion/kernels.js";
import type { CompiledKernelIR } from "../ir/kernelIr.js";
import { wrapCustomIR } from "../llm/kernels.js";

const SILU_FN = `
fn silu(x: f32) -> f32 {
  return select(0.0, x / (1.0 + exp(-max(x, -40.0))), x > -40.0);
}`;

/**
 * LayerNorm without affine weights followed by adaLN modulation:
 *   out = LN(x) * (1 + scale) + shift, with `scale`/`shift` read from row `stepState[0]` of `modTable`.
 * Dispatch: exactly [M, 1, 1] (one workgroup per row, so no row bound is needed).
 */
export function compileAdaLayerNormIR(
  M: Rows,
  C: number,
  modDim: number,
  shiftOffset: number,
  scaleOffset: number,
  eps = 1e-6,
): CompiledKernelIR {
  const wgsl = `
@group(0) @binding(0) var<storage, read_write> outY: array<f32>;
@group(0) @binding(1) var<storage, read> inX: array<f32>;
@group(0) @binding(2) var<storage, read> modTable: array<f32>;
@group(0) @binding(3) var<storage, read> stepState: array<u32>;

var<workgroup> smemSum: array<f32, 256>;
var<workgroup> smemSq: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let row: u32 = wg_id.x;
  let tid: u32 = lid.x;
  let base: u32 = row * ${C}u;
  let modBase: u32 = stepState[0] * ${modDim}u;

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
    let n: f32 = (inX[base + c] - mean) * invStd;
    outY[base + c] = n * (1.0 + modTable[modBase + ${scaleOffset}u + c]) + modTable[modBase + ${shiftOffset}u + c];
  }
}`;
  return wrapCustomIR("ADA_LAYERNORM", [256, 1, 1], wgsl, ["PARALLEL_TREE_REDUCE"], [
    `ADA_LN out[${rowsLabel(M)}, ${C}] = LN(x) * (1 + mod[step, ${scaleOffset}:+${C}]) + mod[step, ${shiftOffset}:+${C}]`,
  ]);
}

/**
 * Axial RoPE + RMS QK-norm over a packed `[M, 3C]` qkv projection (`C = nHeads * 64`):
 *   q, k: rotate 32 complex pairs by the per-row table (`cos[32] | sin[32]`), then
 *         x / (rms(x) + 1e-8) * scale[64]
 *   v:    copied through
 * Dispatch: grid over `M * nHeads` threads, @workgroup_size(64).
 */
export function compileRopeQkNormIR(M: Rows, nHeads: number): CompiledKernelIR {
  const C = nHeads * 64;
  const wgsl = `
@group(0) @binding(0) var<storage, read_write> outQ: array<f32>;
@group(0) @binding(1) var<storage, read_write> outK: array<f32>;
@group(0) @binding(2) var<storage, read_write> outV: array<f32>;
@group(0) @binding(3) var<storage, read> qkv: array<f32>;
@group(0) @binding(4) var<storage, read> rope: array<f32>;
@group(0) @binding(5) var<storage, read> qkScale: array<f32>; // q scale[64] | k scale[64]
${dimsBinding(M, 6)}

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let idx: u32 = (wg_id.y * 32768u + wg_id.x) * 64u + lid.x;
  if (idx >= ${rowsExpr(M)} * ${nHeads}u) { return; }
  let m: u32 = idx / ${nHeads}u;
  let h: u32 = idx % ${nHeads}u;
  let qb: u32 = m * ${3 * C}u + h * 64u;
  let kb: u32 = qb + ${C}u;
  let vb: u32 = qb + ${2 * C}u;
  let ob: u32 = m * ${C}u + h * 64u;
  let rb: u32 = m * 64u;

  var qr: array<f32, 64>;
  var kr: array<f32, 64>;
  var qs: f32 = 0.0;
  var ks: f32 = 0.0;
  for (var p: u32 = 0u; p < 32u; p++) {
    let c: f32 = rope[rb + p];
    let s: f32 = rope[rb + 32u + p];
    let qa: f32 = qkv[qb + 2u * p];
    let qi: f32 = qkv[qb + 2u * p + 1u];
    let ka: f32 = qkv[kb + 2u * p];
    let ki: f32 = qkv[kb + 2u * p + 1u];
    let q0: f32 = qa * c - qi * s;
    let q1: f32 = qa * s + qi * c;
    let k0: f32 = ka * c - ki * s;
    let k1: f32 = ka * s + ki * c;
    qr[2u * p] = q0; qr[2u * p + 1u] = q1;
    kr[2u * p] = k0; kr[2u * p + 1u] = k1;
    qs += q0 * q0 + q1 * q1;
    ks += k0 * k0 + k1 * k1;
  }
  let qInv: f32 = 1.0 / (sqrt(qs) * 0.125 + 1e-8);
  let kInv: f32 = 1.0 / (sqrt(ks) * 0.125 + 1e-8);
  for (var d: u32 = 0u; d < 64u; d++) {
    outQ[ob + d] = qr[d] * qInv * qkScale[d];
    outK[ob + d] = kr[d] * kInv * qkScale[64u + d];
    outV[ob + d] = qkv[vb + d];
  }
}`;
  return wrapCustomIR("ROPE_QK_NORM", [64, 1, 1], wgsl, [], [
    `AXIAL_ROPE(4 axes x 8 freqs) + RMS_QK_NORM over qkv[${rowsLabel(M)}, 3 x ${C}] (heads=${nHeads}, headDim=64)`,
    `q, k = rot(x) / (rms + 1e-8) * scale ; v = copy`,
  ]);
}

/** Sliding key window of the atom attention: queries in blocks of `nQ` see `nK` keys around their block. */
export interface AttnWindow {
  readonly nQ: number;
  readonly nK: number;
}

/**
 * Multi-head self-attention over `[N, nHeads * 64]` q / k / v with online softmax (scores are
 * never materialized). `headDim` is fixed at 64.
 *
 * `window = null`: every query attends to every key (residue trunk, ESM2).
 * `window = { nQ, nK }`: AlphaFold3-style sequence-local atom attention; block `b` of `nQ`
 * queries attends to keys `[b*nQ - (nK-nQ)/2, b*nQ + (nQ+nK)/2)`.
 *
 * Dispatch (subgroups): [ceil(N / 4), nHeads, 1], @workgroup_size(16, 4).
 * Dispatch (fallback):  [ceil(N / 64), nHeads, 1], @workgroup_size(64).
 */
export function compileSelfAttnIR(
  N: Rows,
  nHeads: number,
  window: AttnWindow | null,
  hasSubgroups: boolean,
): CompiledKernelIR {
  const D = nHeads * 64;
  const range = (blockExpr: string): string => {
    if (!window) return `\n  let lo: u32 = 0u;\n  let hi: u32 = numRows;`;
    const before = (window.nK - window.nQ) / 2;
    const after = (window.nQ + window.nK) / 2;
    return `
  let blockStart: u32 = (${blockExpr}) * ${window.nQ}u;
  let lo: u32 = max(blockStart, ${before}u) - ${before}u;
  let hi: u32 = min(blockStart + ${after}u, numRows);`;
  };
  const kind = window ? "LOCAL_ATOM_ATTN" : "ONLINE_SELF_ATTN";
  const scope = window ? `a ${window.nQ}-query x ${window.nK}-key sliding window` : `all keys`;

  if (hasSubgroups) {
    if (window && window.nQ % 4 !== 0) throw new Error("[SELF_ATTN] query window must be a multiple of 4");
    const wgsl = `
enable subgroups;

@group(0) @binding(0) var<storage, read_write> outY: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> qBuf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> kBuf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> vBuf: array<vec4<f32>>;
${dimsBinding(N, 4)}

@compute @workgroup_size(16, 4)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let lane: u32 = lid.x; // each lane owns 1 vec4 = 4 of the 64 head dims
  let qIdx: u32 = wg_id.x * 4u + lid.y;
  let h: u32 = wg_id.y;
  let numRows: u32 = ${rowsExpr(N)};
  let validQ: bool = qIdx < numRows;
${range(window ? `(wg_id.x * 4u) / ${window.nQ}u` : ``)}

  let d4: u32 = ${D / 4}u;
  let hOff4: u32 = h * 16u;
  let qBase: u32 = min(qIdx, numRows - 1u) * d4 + hOff4;

  let qVal: vec4<f32> = qBuf[qBase + lane];
  var acc: vec4<f32> = vec4<f32>(0.0);
  var maxS: f32 = -1e30;
  var sumE: f32 = 0.0;

  for (var kv: u32 = lo; kv < hi; kv++) {
    let kBase: u32 = kv * d4 + hOff4;
    var pDot: f32 = dot(qVal, kBuf[kBase + lane]);
    // 16-lane butterfly: reduces and broadcasts the dot product to every lane, no barrier
    pDot += subgroupShuffleXor(pDot, 8u);
    pDot += subgroupShuffleXor(pDot, 4u);
    pDot += subgroupShuffleXor(pDot, 2u);
    pDot += subgroupShuffleXor(pDot, 1u);

    let sc: f32 = pDot * 0.125;
    let newMax: f32 = max(maxS, sc);
    let rescale: f32 = exp(maxS - newMax);
    let p: f32 = exp(sc - newMax);
    sumE = sumE * rescale + p;
    maxS = newMax;
    acc = acc * rescale + p * vBuf[kBase + lane];
  }

  if (validQ) {
    outY[qBase + lane] = acc * (1.0 / max(sumE, 1e-12));
  }
}`;
    return wrapCustomIR(kind, [16, 4, 1], wgsl, ["ONLINE_FLASH_ATTN", "SUBGROUP_REDUCE", "VECTORIZE_VEC4"], [
      `${kind}.subgroup16 Q[${rowsLabel(N)}, ${D}] over ${scope} (heads=${nHeads}, headDim=64)`,
      `ZERO-BARRIER 16-lane subgroupShuffleXor dot + coalesced vec4 K/V`,
    ]);
  }

  const wgsl = `
@group(0) @binding(0) var<storage, read_write> outY: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> qBuf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> kBuf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> vBuf: array<vec4<f32>>;
${dimsBinding(N, 4)}

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let qIdx: u32 = wg_id.x * 64u + lid.x;
  let h: u32 = wg_id.y;
  let numRows: u32 = ${rowsExpr(N)};
  if (qIdx >= numRows) { return; }
${range(window ? `qIdx / ${window.nQ}u` : ``)}

  let d4: u32 = ${D / 4}u;
  let hOff4: u32 = h * 16u;
  let qBase: u32 = qIdx * d4 + hOff4;

  var qReg: array<vec4<f32>, 16>;
  var acc: array<vec4<f32>, 16>;
  for (var d: u32 = 0u; d < 16u; d++) {
    qReg[d] = qBuf[qBase + d];
    acc[d] = vec4<f32>(0.0);
  }
  var maxS: f32 = -1e30;
  var sumE: f32 = 0.0;
  for (var kv: u32 = lo; kv < hi; kv++) {
    let kBase: u32 = kv * d4 + hOff4;
    var dotV: f32 = 0.0;
    for (var d: u32 = 0u; d < 16u; d++) { dotV += dot(qReg[d], kBuf[kBase + d]); }
    let sc: f32 = dotV * 0.125;
    let newMax: f32 = max(maxS, sc);
    let rescale: f32 = exp(maxS - newMax);
    let p: f32 = exp(sc - newMax);
    sumE = sumE * rescale + p;
    maxS = newMax;
    for (var d: u32 = 0u; d < 16u; d++) { acc[d] = acc[d] * rescale + p * vBuf[kBase + d]; }
  }
  let invS: f32 = 1.0 / max(sumE, 1e-12);
  for (var d: u32 = 0u; d < 16u; d++) { outY[qBase + d] = acc[d] * invS; }
}`;
  return wrapCustomIR(kind, [64, 1, 1], wgsl, ["ONLINE_FLASH_ATTN", "VECTORIZE_VEC4"], [
    `${kind} Q[${rowsLabel(N)}, ${D}] over ${scope} (heads=${nHeads}, headDim=64)`,
  ]);
}

/**
 * Residue self-attention probabilities for the internals viewer: `probs[h, q, k]` for all heads
 * of one layer (`headDim = 64`). Dispatch: [ceil(M / 64), nHeads, 1], @workgroup_size(64).
 */
export function compileAttnProbsIR(M: Rows, nHeads: number): CompiledKernelIR {
  const D = nHeads * 64;
  const wgsl = `
@group(0) @binding(0) var<storage, read_write> probs: array<f32>;
@group(0) @binding(1) var<storage, read> qBuf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> kBuf: array<vec4<f32>>;
${dimsBinding(M, 3)}

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let qIdx: u32 = wg_id.x * 64u + lid.x;
  let h: u32 = wg_id.y;
  let numRows: u32 = ${rowsExpr(M)};
  if (qIdx >= numRows) { return; }
  let d4: u32 = ${D / 4}u;
  let hOff4: u32 = h * 16u;
  var qReg: array<vec4<f32>, 16>;
  for (var d: u32 = 0u; d < 16u; d++) { qReg[d] = qBuf[qIdx * d4 + hOff4 + d]; }
  let outBase: u32 = (h * numRows + qIdx) * numRows;

  var maxS: f32 = -1e30;
  for (var kv: u32 = 0u; kv < numRows; kv++) {
    var dotV: f32 = 0.0;
    for (var d: u32 = 0u; d < 16u; d++) { dotV += dot(qReg[d], kBuf[kv * d4 + hOff4 + d]); }
    let sc: f32 = dotV * 0.125;
    probs[outBase + kv] = sc;
    maxS = max(maxS, sc);
  }
  var sumE: f32 = 0.0;
  for (var kv: u32 = 0u; kv < numRows; kv++) {
    let e: f32 = exp(probs[outBase + kv] - maxS);
    probs[outBase + kv] = e;
    sumE += e;
  }
  let invS: f32 = 1.0 / max(sumE, 1e-12);
  for (var kv: u32 = 0u; kv < numRows; kv++) { probs[outBase + kv] *= invS; }
}`;
  return wrapCustomIR("ATTN_PROBS", [64, 1, 1], wgsl, ["VECTORIZE_VEC4"], [
    `ATTN_PROBS probs[${nHeads}, ${rowsLabel(M)}, ${rowsLabel(M)}] = softmax(Q @ K^T / 8)`,
  ]);
}

/** Average `probs[h, q, k]` over heads into `out[q, k]`. */
export function compileHeadMeanIR(M: Rows, nHeads: number): CompiledKernelIR {
  const wgsl = `
@group(0) @binding(0) var<storage, read_write> outY: array<f32>;
@group(0) @binding(1) var<storage, read> probs: array<f32>;
${dimsBinding(M, 2)}

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let i: u32 = (wg_id.y * 32768u + wg_id.x) * 256u + lid.x;
  let total: u32 = ${rowsExpr(M)} * ${rowsExpr(M)};
  if (i >= total) { return; }
  var s: f32 = 0.0;
  for (var h: u32 = 0u; h < ${nHeads}u; h++) { s += probs[h * total + i]; }
  outY[i] = s * ${1 / nHeads};
}`;
  return wrapCustomIR("ATTN_HEAD_MEAN", [256, 1, 1], wgsl, [], [
    `HEAD_MEAN out[${rowsLabel(M)}, ${rowsLabel(M)}] = mean_h probs[h]`,
  ]);
}

/**
 * Shared shell for one-thread-per-element kernels over `rows * perRow` elements
 * (2D-wrapped dispatch, @workgroup_size(256)). `body` sees the flat index `i`.
 */
function elementwise(rows: Rows, perRow: number, bindings: readonly string[], helpers: string, body: string): string {
  const decls = bindings.map((b, idx) => `@group(0) @binding(${idx}) ${b}`);
  const dims = dimsBinding(rows, bindings.length);
  return `
${decls.join("\n")}
${dims}
${helpers}

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let i: u32 = (wg_id.y * 32768u + wg_id.x) * 256u + lid.x;
  if (i >= ${rowsExpr(rows)} * ${perRow}u) { return; }
${body}
}`;
}

/** Fused SwiGLU gate over a stacked `[M, 2D]` projection: out[m, d] = silu(x[m, d]) * x[m, D + d]. */
export function compileSwiGluIR(M: Rows, D: number): CompiledKernelIR {
  const wgsl = elementwise(
    M,
    D,
    [`var<storage, read_write> outY: array<f32>;`, `var<storage, read> inX: array<f32>;`],
    SILU_FN,
    `  let base: u32 = (i / ${D}u) * ${2 * D}u;
  let d: u32 = i % ${D}u;
  outY[i] = silu(inX[base + d]) * inX[base + ${D}u + d];`,
  );
  return wrapCustomIR("FUSED_SWIGLU", [256, 1, 1], wgsl, ["FUSE_GATE_UP_SWIGLU"], [
    `SWIGLU out[${rowsLabel(M)}, ${D}] = silu(X[:, 0:${D}]) * X[:, ${D}:${2 * D}]`,
  ]);
}

/** Elementwise SiLU over `[rows, C]`. */
export function compileSiluIR(rows: Rows, C: number): CompiledKernelIR {
  const wgsl = elementwise(
    rows,
    C,
    [`var<storage, read_write> outY: array<f32>;`, `var<storage, read> inX: array<f32>;`],
    SILU_FN,
    `  outY[i] = silu(inX[i]);`,
  );
  return wrapCustomIR("SILU", [256, 1, 1], wgsl, [], [`SILU out[${rowsLabel(rows)}, ${C}]`]);
}

/**
 * Fourier position features `[N, 771]` = `xyz[3] | sin(xyz * f)[3 x 128] | cos(xyz * f)[3 x 128]`.
 * One thread per (atom, axis, frequency).
 */
export function compileFourierIR(N: Rows, numFreqs = 128): CompiledKernelIR {
  const dim = 3 + 6 * numFreqs;
  const wgsl = elementwise(
    N,
    3 * numFreqs,
    [
      `var<storage, read_write> outY: array<f32>;`,
      `var<storage, read> pos: array<f32>;`,
      `var<storage, read> freqs: array<f32>;`,
    ],
    ``,
    `  let n: u32 = i / ${3 * numFreqs}u;
  let rem: u32 = i % ${3 * numFreqs}u;
  let d: u32 = rem / ${numFreqs}u;
  let k: u32 = rem % ${numFreqs}u;
  let p: f32 = pos[n * 3u + d];
  let arg: f32 = p * freqs[k];
  let row: u32 = n * ${dim}u;
  if (k == 0u) { outY[row + d] = p; }
  outY[row + 3u + rem] = sin(arg);
  outY[row + ${3 + 3 * numFreqs}u + rem] = cos(arg);`,
  );
  return wrapCustomIR("FOURIER_POS", [256, 1, 1], wgsl, [], [
    `FOURIER out[${rowsLabel(N)}, ${dim}] = xyz | sin(xyz * 2^linspace(0, 12, ${numFreqs})) | cos(...)`,
  ]);
}

/** Mean-pool atom latents into residue tokens: out[m] = sum(atoms of m) / (count + 1e-6). */
export function compileAtomGroupMeanIR(M: Rows, C: number): CompiledKernelIR {
  const wgsl = elementwise(
    M,
    C,
    [
      `var<storage, read_write> outY: array<f32>;`,
      `var<storage, read> atoms: array<f32>;`,
      `var<storage, read> ranges: array<u32>;`,
    ],
    ``,
    `  let m: u32 = i / ${C}u;
  let c: u32 = i % ${C}u;
  let start: u32 = ranges[m * 2u];
  let count: u32 = ranges[m * 2u + 1u];
  var s: f32 = 0.0;
  for (var a: u32 = 0u; a < count; a++) { s += atoms[(start + a) * ${C}u + c]; }
  outY[i] = s / (f32(count) + 1e-6);`,
  );
  return wrapCustomIR("ATOM_GROUP_MEAN", [256, 1, 1], wgsl, [], [
    `GROUP out[${rowsLabel(M)}, ${C}] = mean over each residue's atoms`,
  ]);
}

/**
 * Broadcast residue tokens back to atoms and add the atom skip connection:
 *   out[n] = token[atomToToken[n]] (0 for pad atoms) + skip[n]
 */
export function compileUngroupAddIR(N: Rows, C: number): CompiledKernelIR {
  const wgsl = elementwise(
    N,
    C,
    [
      `var<storage, read_write> outY: array<f32>;`,
      `var<storage, read> tokens: array<f32>;`,
      `var<storage, read> skip: array<f32>;`,
      `var<storage, read> atomToToken: array<u32>;`,
    ],
    ``,
    `  let tok: u32 = atomToToken[i / ${C}u];
  var v: f32 = skip[i];
  if (tok != 0xffffffffu) { v += tokens[tok * ${C}u + i % ${C}u]; }
  outY[i] = v;`,
  );
  return wrapCustomIR("UNGROUP_ADD", [256, 1, 1], wgsl, ["FUSE_RESIDUAL_ADD"], [
    `UNGROUP out[${rowsLabel(N)}, ${C}] = tokens[atomToToken] + atomSkip`,
  ]);
}

/** Broadcast add of one `[C]` row to every row of `[rows, C]`. */
export function compileAddRowIR(rows: Rows, C: number): CompiledKernelIR {
  const wgsl = elementwise(
    rows,
    C,
    [
      `var<storage, read_write> outY: array<f32>;`,
      `var<storage, read> inX: array<f32>;`,
      `var<storage, read> rowVec: array<f32>;`,
    ],
    ``,
    `  outY[i] = inX[i] + rowVec[i % ${C}u];`,
  );
  return wrapCustomIR("ADD_ROW", [256, 1, 1], wgsl, [], [`ADD_ROW out[${rowsLabel(rows)}, ${C}] = x + row[${C}]`]);
}

/** Elementwise add of two `[rows, C]` buffers. */
export function compileAddF32IR(rows: Rows, C: number): CompiledKernelIR {
  const wgsl = elementwise(
    rows,
    C,
    [
      `var<storage, read_write> outY: array<f32>;`,
      `var<storage, read> a: array<f32>;`,
      `var<storage, read> b: array<f32>;`,
    ],
    ``,
    `  outY[i] = a[i] + b[i];`,
  );
  return wrapCustomIR("ADD", [256, 1, 1], wgsl, [], [`ADD out[${rowsLabel(rows)}, ${C}] = a + b`]);
}

// --------------------------------------------------------------------------------------------
// ESM2
// --------------------------------------------------------------------------------------------

/**
 * In-place ESM2 rotary embedding on `[M, nHeads * 64]` q and k:
 *   x' = x * cos + rotate_half(x) * sin  (halves are dims [0, 32) and [32, 64) of each head)
 * `rope` is `[M, 64]` = `cos[32] | sin[32]`.
 */
export function compileEsmRopeIR(M: Rows, nHeads: number): CompiledKernelIR {
  const C = nHeads * 64;
  const wgsl = elementwise(
    M,
    nHeads * 32,
    [
      `var<storage, read_write> q: array<f32>;`,
      `var<storage, read_write> k: array<f32>;`,
      `var<storage, read> rope: array<f32>;`,
    ],
    ``,
    `  let j: u32 = i % 32u;
  let mh: u32 = i / 32u;
  let m: u32 = mh / ${nHeads}u;
  let base: u32 = m * ${C}u + (mh % ${nHeads}u) * 64u + j;
  let c: f32 = rope[m * 64u + j];
  let s: f32 = rope[m * 64u + 32u + j];
  let q1: f32 = q[base];
  let q2: f32 = q[base + 32u];
  q[base] = q1 * c - q2 * s;
  q[base + 32u] = q2 * c + q1 * s;
  let k1: f32 = k[base];
  let k2: f32 = k[base + 32u];
  k[base] = k1 * c - k2 * s;
  k[base + 32u] = k2 * c + k1 * s;`,
  );
  return wrapCustomIR("ESM_ROPE", [256, 1, 1], wgsl, [], [
    `ROPE(q, k)[${rowsLabel(M)}, ${C}] in place (heads=${nHeads}, headDim=64, base 10000)`,
  ]);
}

/** acc[i] += w[0] * x[i] over `[rows, C]` (softmax-weighted mix of ESM layer outputs). */
export function compileAxpyIR(rows: Rows, C: number): CompiledKernelIR {
  const wgsl = elementwise(
    rows,
    C,
    [
      `var<storage, read_write> acc: array<f32>;`,
      `var<storage, read> x: array<f32>;`,
      `var<storage, read> w: array<f32>;`,
    ],
    ``,
    `  acc[i] += w[0] * x[i];`,
  );
  return wrapCustomIR("LAYER_MIX_AXPY", [256, 1, 1], wgsl, [], [`AXPY acc[${rowsLabel(rows)}, ${C}] += w * x`]);
}
