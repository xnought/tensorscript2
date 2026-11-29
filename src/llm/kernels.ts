/**
 * High-throughput WebGPU WGSL kernels for Q4_0 / Q4_1 LLM & MoE autoregressive decode.
 *
 * Design principles:
 * - Zero intermediate CPU syncs during a token forward pass (posBuf lives on GPU).
 * - Coalesced 128-bit `vec4<u32>` Q4 weight loads + `vec4<f32>` activation loads.
 * - Indexed MoE GEMV computes ONLY the active top-K experts (8/32 = 25% of weights).
 * - GPU-side argmax reads back only 4 bytes (1 u32 token ID) per token.
 */

const Q4_DOT_SNIPPET = `
fn dotQ4Block(q: vec4<u32>, d: f32, m: f32, xBase: u32) -> f32 {
  var acc: f32 = 0.0;
  var xSum: f32 = 0.0;

  let w0 = q.x;
  let w1 = q.y;
  let w2 = q.z;
  let w3 = q.w;

  // Low nibbles -> weights [0..15]
  let lo0 = vec4<f32>(f32(w0 & 15u), f32((w0 >> 8u) & 15u), f32((w0 >> 16u) & 15u), f32((w0 >> 24u) & 15u));
  let lo1 = vec4<f32>(f32(w1 & 15u), f32((w1 >> 8u) & 15u), f32((w1 >> 16u) & 15u), f32((w1 >> 24u) & 15u));
  let lo2 = vec4<f32>(f32(w2 & 15u), f32((w2 >> 8u) & 15u), f32((w2 >> 16u) & 15u), f32((w2 >> 24u) & 15u));
  let lo3 = vec4<f32>(f32(w3 & 15u), f32((w3 >> 8u) & 15u), f32((w3 >> 16u) & 15u), f32((w3 >> 24u) & 15u));

  // High nibbles -> weights [16..31]
  let hi0 = vec4<f32>(f32((w0 >> 4u) & 15u), f32((w0 >> 12u) & 15u), f32((w0 >> 20u) & 15u), f32((w0 >> 28u) & 15u));
  let hi1 = vec4<f32>(f32((w1 >> 4u) & 15u), f32((w1 >> 12u) & 15u), f32((w1 >> 20u) & 15u), f32((w1 >> 28u) & 15u));
  let hi2 = vec4<f32>(f32((w2 >> 4u) & 15u), f32((w2 >> 12u) & 15u), f32((w2 >> 20u) & 15u), f32((w2 >> 28u) & 15u));
  let hi3 = vec4<f32>(f32((w3 >> 4u) & 15u), f32((w3 >> 12u) & 15u), f32((w3 >> 20u) & 15u), f32((w3 >> 28u) & 15u));

  let x0 = xVec[xBase + 0u];
  let x1 = xVec[xBase + 1u];
  let x2 = xVec[xBase + 2u];
  let x3 = xVec[xBase + 3u];
  let x4 = xVec[xBase + 4u];
  let x5 = xVec[xBase + 5u];
  let x6 = xVec[xBase + 6u];
  let x7 = xVec[xBase + 7u];

  acc += dot(lo0, x0) + dot(lo1, x1) + dot(lo2, x2) + dot(lo3, x3);
  acc += dot(hi0, x4) + dot(hi1, x5) + dot(hi2, x6) + dot(hi3, x7);

  let xs = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
  xSum = xs.x + xs.y + xs.z + xs.w;

  return d * acc + m * xSum;
}`;

/**
 * Dense Q4_0 / Q4_1 GEMV:
 * - If `addResidualScale === 0`: outY[row] = outScale * (W[row, :] @ x[:])
 * - If `addResidualScale !== 0`: outY[row] += addResidualScale * (W[row, :] @ x[:]) (fused residual add!)
 * Workgroup: (32, 4) -> 4 rows per workgroup, 32 threads cooperatively reducing K per row.
 * Supports 2D grid wrapping when ceil(outDim / 4) > 65535 (e.g. vocab=151,936!).
 */
export function buildQ4GemvWGSL(
  inDim: number,
  outDim: number,
  isQ4_1: boolean,
  outScale = 1.0,
  addResidualScale = 0.0,
): string {
  const numBlocks = inDim / 32;
  const minBinding = isQ4_1
    ? `@group(0) @binding(4) var<storage, read> mins: array<f32>;`
    : ``;
  const minExpr = isQ4_1 ? `mins[blkIdx]` : `(-8.0 * d)`;
  const writeExpr =
    addResidualScale !== 0.0
      ? `outY[row] += (smem[rowBase] + smem[rowBase + 1u]) * ${addResidualScale};`
      : outScale === 1.0
        ? `outY[row] = smem[rowBase] + smem[rowBase + 1u];`
        : `outY[row] = (smem[rowBase] + smem[rowBase + 1u]) * ${outScale};`;

  return `
@group(0) @binding(0) var<storage, read_write> outY: array<f32>;
@group(0) @binding(1) var<storage, read> xVec: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> quants: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
${minBinding}

var<workgroup> smem: array<f32, 128>;
${Q4_DOT_SNIPPET}

@compute @workgroup_size(32, 4)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let wgFlat: u32 = wg_id.y * 4096u + wg_id.x;
  let row: u32 = wgFlat * 4u + lid.y;
  let lane: u32 = lid.x;

  var sum: f32 = 0.0;
  if (row < ${outDim}u) {
    let rowBlkBase: u32 = row * ${numBlocks}u;
    for (var b: u32 = lane; b < ${numBlocks}u; b += 32u) {
      let blkIdx: u32 = rowBlkBase + b;
      let d: f32 = scales[blkIdx];
      sum += dotQ4Block(quants[blkIdx], d, ${minExpr}, b * 8u);
    }
  }

  let sIdx: u32 = lid.y * 32u + lane;
  smem[sIdx] = sum;
  workgroupBarrier();

  if (lane < 16u) { smem[sIdx] += smem[sIdx + 16u]; }
  workgroupBarrier();
  if (lane < 8u) { smem[sIdx] += smem[sIdx + 8u]; }
  workgroupBarrier();
  if (lane < 4u) { smem[sIdx] += smem[sIdx + 4u]; }
  workgroupBarrier();
  if (lane < 2u) { smem[sIdx] += smem[sIdx + 2u]; }
  workgroupBarrier();
  if (lane == 0u && row < ${outDim}u) {
    let rowBase: u32 = lid.y * 32u;
    ${writeExpr}
  }
}`;
}

/**
 * Fused Dense Gate + Up + SwiGLU Q4_0 GEMV:
 * Reads xVec ONCE and computes outY[row] = silu(W_gate[row] @ x) * (W_up[row] @ x).
 * Eliminates 2 dispatches and 2 intermediate buffers per layer!
 */
export function buildQ4GateUpSwiGluWGSL(inDim: number, outDim: number): string {
  const numBlocks = inDim / 32;
  return `
@group(0) @binding(0) var<storage, read_write> outY: array<f32>;
@group(0) @binding(1) var<storage, read> xVec: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> gQuants: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> gScales: array<f32>;
@group(0) @binding(4) var<storage, read> uQuants: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> uScales: array<f32>;

var<workgroup> smemG: array<f32, 128>;
var<workgroup> smemU: array<f32, 128>;
${Q4_DOT_SNIPPET}

@compute @workgroup_size(32, 4)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let wgFlat: u32 = wg_id.y * 4096u + wg_id.x;
  let row: u32 = wgFlat * 4u + lid.y;
  let lane: u32 = lid.x;

  var sumG: f32 = 0.0;
  var sumU: f32 = 0.0;
  if (row < ${outDim}u) {
    let rowBlkBase: u32 = row * ${numBlocks}u;
    for (var b: u32 = lane; b < ${numBlocks}u; b += 32u) {
      let blkIdx: u32 = rowBlkBase + b;
      let dg: f32 = gScales[blkIdx];
      let du: f32 = uScales[blkIdx];
      let xb: u32 = b * 8u;
      sumG += dotQ4Block(gQuants[blkIdx], dg, -8.0 * dg, xb);
      sumU += dotQ4Block(uQuants[blkIdx], du, -8.0 * du, xb);
    }
  }

  let sIdx: u32 = lid.y * 32u + lane;
  smemG[sIdx] = sumG;
  smemU[sIdx] = sumU;
  workgroupBarrier();

  if (lane < 16u) { smemG[sIdx] += smemG[sIdx + 16u]; smemU[sIdx] += smemU[sIdx + 16u]; }
  workgroupBarrier();
  if (lane < 8u) { smemG[sIdx] += smemG[sIdx + 8u]; smemU[sIdx] += smemU[sIdx + 8u]; }
  workgroupBarrier();
  if (lane < 4u) { smemG[sIdx] += smemG[sIdx + 4u]; smemU[sIdx] += smemU[sIdx + 4u]; }
  workgroupBarrier();
  if (lane < 2u) { smemG[sIdx] += smemG[sIdx + 2u]; smemU[sIdx] += smemU[sIdx + 2u]; }
  workgroupBarrier();
  if (lane == 0u && row < ${outDim}u) {
    let rowBase: u32 = lid.y * 32u;
    let g: f32 = smemG[rowBase] + smemG[rowBase + 1u];
    let u: f32 = smemU[rowBase] + smemU[rowBase + 1u];
    outY[row] = (g / (1.0 + exp(-g))) * u;
  }
}`;
}

/**
 * Fused Indexed MoE Gate + Up + SwiGLU Q4_0 GEMV:
 * Computes ONLY the `topK` selected experts, reading xVec ONCE and fusing SwiGLU!
 * Dispatch: [ceil(outDim / 4), topK, 1]
 */
export function buildQ4MoeGateUpSwiGluWGSL(inDim: number, outDim: number): string {
  const numBlocks = inDim / 32;
  const blocksPerExpert = outDim * numBlocks;
  return `
@group(0) @binding(0) var<storage, read_write> outY: array<f32>;
@group(0) @binding(1) var<storage, read> xVec: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> gQuants: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> gScales: array<f32>;
@group(0) @binding(4) var<storage, read> uQuants: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> uScales: array<f32>;
@group(0) @binding(6) var<storage, read> expertIds: array<u32>;

var<workgroup> smemG: array<f32, 128>;
var<workgroup> smemU: array<f32, 128>;
${Q4_DOT_SNIPPET}

@compute @workgroup_size(32, 4)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let row: u32 = wg_id.x * 4u + lid.y;
  let eSlot: u32 = wg_id.y;
  let lane: u32 = lid.x;

  var sumG: f32 = 0.0;
  var sumU: f32 = 0.0;
  if (row < ${outDim}u) {
    let eId: u32 = expertIds[eSlot];
    let rowBlkBase: u32 = eId * ${blocksPerExpert}u + row * ${numBlocks}u;
    for (var b: u32 = lane; b < ${numBlocks}u; b += 32u) {
      let blkIdx: u32 = rowBlkBase + b;
      let dg: f32 = gScales[blkIdx];
      let du: f32 = uScales[blkIdx];
      let xb: u32 = b * 8u;
      sumG += dotQ4Block(gQuants[blkIdx], dg, -8.0 * dg, xb);
      sumU += dotQ4Block(uQuants[blkIdx], du, -8.0 * du, xb);
    }
  }

  let sIdx: u32 = lid.y * 32u + lane;
  smemG[sIdx] = sumG;
  smemU[sIdx] = sumU;
  workgroupBarrier();

  if (lane < 16u) { smemG[sIdx] += smemG[sIdx + 16u]; smemU[sIdx] += smemU[sIdx + 16u]; }
  workgroupBarrier();
  if (lane < 8u) { smemG[sIdx] += smemG[sIdx + 8u]; smemU[sIdx] += smemU[sIdx + 8u]; }
  workgroupBarrier();
  if (lane < 4u) { smemG[sIdx] += smemG[sIdx + 4u]; smemU[sIdx] += smemU[sIdx + 4u]; }
  workgroupBarrier();
  if (lane < 2u) { smemG[sIdx] += smemG[sIdx + 2u]; smemU[sIdx] += smemU[sIdx + 2u]; }
  workgroupBarrier();
  if (lane == 0u && row < ${outDim}u) {
    let rowBase: u32 = lid.y * 32u;
    let g: f32 = smemG[rowBase] + smemG[rowBase + 1u];
    let u: f32 = smemU[rowBase] + smemU[rowBase + 1u];
    outY[eSlot * ${outDim}u + row] = (g / (1.0 + exp(-g))) * u;
  }
}`;
}

/**
 * Indexed MoE Gate/Up Q4 GEMV (standalone, kept for unit testing).
 */
export function buildQ4MoeGateUpWGSL(
  inDim: number,
  outDim: number,
  isQ4_1: boolean,
): string {
  const numBlocks = inDim / 32;
  const blocksPerExpert = outDim * numBlocks;
  const minBinding = isQ4_1
    ? `@group(0) @binding(5) var<storage, read> mins: array<f32>;`
    : ``;
  const minExpr = isQ4_1 ? `mins[blkIdx]` : `(-8.0 * d)`;

  return `
@group(0) @binding(0) var<storage, read_write> outY: array<f32>;
@group(0) @binding(1) var<storage, read> xVec: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> quants: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read> expertIds: array<u32>;
${minBinding}

var<workgroup> smem: array<f32, 128>;
${Q4_DOT_SNIPPET}

@compute @workgroup_size(32, 4)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let row: u32 = wg_id.x * 4u + lid.y;
  let eSlot: u32 = wg_id.y;
  let lane: u32 = lid.x;

  var sum: f32 = 0.0;
  if (row < ${outDim}u) {
    let eId: u32 = expertIds[eSlot];
    let rowBlkBase: u32 = eId * ${blocksPerExpert}u + row * ${numBlocks}u;
    for (var b: u32 = lane; b < ${numBlocks}u; b += 32u) {
      let blkIdx: u32 = rowBlkBase + b;
      let d: f32 = scales[blkIdx];
      sum += dotQ4Block(quants[blkIdx], d, ${minExpr}, b * 8u);
    }
  }

  let sIdx: u32 = lid.y * 32u + lane;
  smem[sIdx] = sum;
  workgroupBarrier();

  if (lane < 16u) { smem[sIdx] += smem[sIdx + 16u]; }
  workgroupBarrier();
  if (lane < 8u) { smem[sIdx] += smem[sIdx + 8u]; }
  workgroupBarrier();
  if (lane < 4u) { smem[sIdx] += smem[sIdx + 4u]; }
  workgroupBarrier();
  if (lane < 2u) { smem[sIdx] += smem[sIdx + 2u]; }
  workgroupBarrier();
  if (lane == 0u && row < ${outDim}u) {
    let rowBase: u32 = lid.y * 32u;
    outY[eSlot * ${outDim}u + row] = smem[rowBase] + smem[rowBase + 1u];
  }
}`;
}

/**
 * Fused MoE Down-Projection + Weighted Sum (+ optional Residual Add) Q4 GEMV:
 * Parallelizes ALL 32 lanes across flattened (eSlot, block) so 100% of lanes stay busy even when inDim=512 (16 blocks)!
 * Dispatch: [ceil(outDim / 4), 1, 1]
 */
export function buildQ4MoeDownWGSL(
  inDim: number,
  outDim: number,
  topK: number,
  isQ4_1: boolean,
  addResidualScale = 0.0,
): string {
  const numBlocks = inDim / 32;
  const totalBlks = topK * numBlocks;
  const blocksPerExpert = outDim * numBlocks;
  const xVecStride = inDim / 4;
  const minBinding = isQ4_1
    ? `@group(0) @binding(6) var<storage, read> mins: array<f32>;`
    : ``;
  const minExpr = isQ4_1 ? `mins[blkIdx]` : `(-8.0 * d)`;
  const writeExpr =
    addResidualScale !== 0.0
      ? `outY[row] += (smem[rowBase] + smem[rowBase + 1u]) * ${addResidualScale};`
      : `outY[row] = smem[rowBase] + smem[rowBase + 1u];`;

  return `
@group(0) @binding(0) var<storage, read_write> outY: array<f32>;
@group(0) @binding(1) var<storage, read> xVec: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> quants: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read> expertIds: array<u32>;
@group(0) @binding(5) var<storage, read> expertWeights: array<f32>;
${minBinding}

var<workgroup> smem: array<f32, 128>;
${Q4_DOT_SNIPPET}

@compute @workgroup_size(32, 4)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let row: u32 = wg_id.x * 4u + lid.y;
  let lane: u32 = lid.x;

  var sum: f32 = 0.0;
  if (row < ${outDim}u) {
    for (var flatB: u32 = lane; flatB < ${totalBlks}u; flatB += 32u) {
      let eSlot: u32 = flatB / ${numBlocks}u;
      let b: u32 = flatB - eSlot * ${numBlocks}u;
      let eId: u32 = expertIds[eSlot];
      let eW: f32 = expertWeights[eSlot];
      let blkIdx: u32 = eId * ${blocksPerExpert}u + row * ${numBlocks}u + b;
      let d: f32 = scales[blkIdx];
      sum += eW * dotQ4Block(quants[blkIdx], d, ${minExpr}, eSlot * ${xVecStride}u + b * 8u);
    }
  }

  let sIdx: u32 = lid.y * 32u + lane;
  smem[sIdx] = sum;
  workgroupBarrier();

  if (lane < 16u) { smem[sIdx] += smem[sIdx + 16u]; }
  workgroupBarrier();
  if (lane < 8u) { smem[sIdx] += smem[sIdx + 8u]; }
  workgroupBarrier();
  if (lane < 4u) { smem[sIdx] += smem[sIdx + 4u]; }
  workgroupBarrier();
  if (lane < 2u) { smem[sIdx] += smem[sIdx + 2u]; }
  workgroupBarrier();
  if (lane == 0u && row < ${outDim}u) {
    let rowBase: u32 = lid.y * 32u;
    ${writeExpr}
  }
}`;
}

/** Single-workgroup RMSNorm: out[i] = x[i] * rsqrt(mean(x^2) + eps) * w[i]. */
export function buildRmsNormWGSL(dim: number, eps: number): string {
  return `
@group(0) @binding(0) var<storage, read_write> outY: array<f32>;
@group(0) @binding(1) var<storage, read> xIn: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid: u32 = lid.x;
  var ss: f32 = 0.0;
  for (var i: u32 = tid; i < ${dim}u; i += 256u) {
    let v: f32 = xIn[i];
    ss += v * v;
  }
  smem[tid] = ss;
  workgroupBarrier();
  for (var st: u32 = 128u; st > 0u; st >>= 1u) {
    if (tid < st) { smem[tid] += smem[tid + st]; }
    workgroupBarrier();
  }
  let invRms: f32 = inverseSqrt(smem[0] / ${dim}.0 + ${eps});
  for (var i: u32 = tid; i < ${dim}u; i += 256u) {
    outY[i] = xIn[i] * invRms * weight[i];
  }
}`;
}

/**
 * Fused optional per-head QK-RMSNorm + NeoX split-half RoPE + KV-cache write!
 * Dispatch: [nHeads + nKvHeads, 1, 1] with @workgroup_size(headDim)
 * - wg_id.x in [0 .. nHeads-1]: transforms Q[h] in-place
 * - wg_id.x in [nHeads .. nHeads+nKvHeads-1]: transforms K[kvh] and writes K & V into KV cache at posBuf[0]
 */
export function buildQkRopeKvWriteWGSL(
  nHeads: number,
  nKvHeads: number,
  headDim: number,
  maxSeq: number,
  freqBase: number,
  eps: number,
  hasQkNorm: boolean,
  useNeoXRope: boolean,
): string {
  const half = headDim / 2;
  const normBindings = hasQkNorm
    ? `@group(0) @binding(6) var<storage, read> qNormW: array<f32>;
@group(0) @binding(7) var<storage, read> kNormW: array<f32>;`
    : ``;

  const qNormBlock = hasQkNorm
    ? `
    smem[d] = v * v;
    workgroupBarrier();
    for (var st: u32 = ${half}u; st > 0u; st >>= 1u) {
      if (d < st) { smem[d] += smem[d + st]; }
      workgroupBarrier();
    }
    let invRms: f32 = inverseSqrt(smem[0] / ${headDim}.0 + ${eps});
    v = v * invRms * select(kNormW[d], qNormW[d], isQ);
    smem[d] = v;
    workgroupBarrier();`
    : `
    smem[d] = v;
    workgroupBarrier();`;

  const ropeBlock = useNeoXRope
    ? `
  // NeoX split-half RoPE: pair (i, i + half)
  let i: u32 = select(d - ${half}u, d, d < ${half}u);
  let freq: f32 = 1.0 / pow(${freqBase}.0, f32(i * 2u) / ${headDim}.0);
  let angle: f32 = f32(pos) * freq;
  let c: f32 = cos(angle);
  let s: f32 = sin(angle);
  let x0: f32 = smem[i];
  let x1: f32 = smem[i + ${half}u];
  let rotVal: f32 = select(x0 * s + x1 * c, x0 * c - x1 * s, d < ${half}u);`
    : `
  // Normal interleaved RoPE (Llama / Granite): pair (2*p, 2*p + 1)
  let pairIdx: u32 = d >> 1u;
  let isEven: bool = (d & 1u) == 0u;
  let freq: f32 = 1.0 / pow(${freqBase}.0, f32(pairIdx * 2u) / ${headDim}.0);
  let angle: f32 = f32(pos) * freq;
  let c: f32 = cos(angle);
  let s: f32 = sin(angle);
  let x0: f32 = smem[pairIdx * 2u];
  let x1: f32 = smem[pairIdx * 2u + 1u];
  let rotVal: f32 = select(x0 * s + x1 * c, x0 * c - x1 * s, isEven);`;

  return `
@group(0) @binding(0) var<storage, read_write> qBuf: array<f32>;
@group(0) @binding(1) var<storage, read> kBuf: array<f32>;
@group(0) @binding(2) var<storage, read> vBuf: array<f32>;
@group(0) @binding(3) var<storage, read_write> kCache: array<f32>;
@group(0) @binding(4) var<storage, read_write> vCache: array<f32>;
@group(0) @binding(5) var<storage, read> posBuf: array<u32>;
${normBindings}

var<workgroup> smem: array<f32, ${headDim}>;

@compute @workgroup_size(${headDim})
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let headIdx: u32 = wg_id.x;
  let d: u32 = lid.x;
  let isQ: bool = headIdx < ${nHeads}u;
  let pos: u32 = posBuf[0];

  var v: f32 = select(kBuf[(headIdx - ${nHeads}u) * ${headDim}u + d], qBuf[headIdx * ${headDim}u + d], isQ);
  ${qNormBlock}
  ${ropeBlock}

  if (isQ) {
    qBuf[headIdx * ${headDim}u + d] = rotVal;
  } else {
    let kvH: u32 = headIdx - ${nHeads}u;
    let cacheOff: u32 = (kvH * ${maxSeq}u + pos) * ${headDim}u + d;
    kCache[cacheOff] = rotVal;
    vCache[cacheOff] = vBuf[kvH * ${headDim}u + d];
  }
}`;
}

/**
 * Fused M=1 Grouped-Query Attention (GQA) decode over static KV-cache.
 * Dispatch: [nHeads, 1, 1], @workgroup_size(64)
 * Uses 2-pass online-safe softmax in shared memory (supports up to maxSeq=2048).
 */
export function buildGqaDecodeWGSL(
  nHeads: number,
  nKvHeads: number,
  headDim: number,
  maxSeq: number,
  attnScale: number,
): string {
  const groupSize = nHeads / nKvHeads;
  return `
@group(0) @binding(0) var<storage, read_write> outAttn: array<f32>;
@group(0) @binding(1) var<storage, read> qBuf: array<f32>;
@group(0) @binding(2) var<storage, read> kCache: array<f32>;
@group(0) @binding(3) var<storage, read> vCache: array<f32>;
@group(0) @binding(4) var<storage, read> posBuf: array<u32>;

var<workgroup> scores: array<f32, ${maxSeq}>;
var<workgroup> smem: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let h: u32 = wg_id.x;
  let kvH: u32 = h / ${groupSize}u;
  let tid: u32 = lid.x;
  let seqLen: u32 = posBuf[0] + 1u;
  let qBase: u32 = h * ${headDim}u;
  let kvBase: u32 = kvH * ${maxSeq}u * ${headDim}u;

  // 1. Compute Q @ K^T * attnScale and track local max
  var localMax: f32 = -1e30;
  for (var t: u32 = tid; t < seqLen; t += 64u) {
    let kOff: u32 = kvBase + t * ${headDim}u;
    var dotVal: f32 = 0.0;
    for (var d: u32 = 0u; d < ${headDim}u; d++) {
      dotVal += qBuf[qBase + d] * kCache[kOff + d];
    }
    let sc: f32 = dotVal * ${attnScale};
    scores[t] = sc;
    localMax = max(localMax, sc);
  }
  smem[tid] = localMax;
  workgroupBarrier();
  for (var st: u32 = 32u; st > 0u; st >>= 1u) {
    if (tid < st) { smem[tid] = max(smem[tid], smem[tid + st]); }
    workgroupBarrier();
  }
  let maxScore: f32 = smem[0];

  // 2. Softmax exp & sum
  var localSum: f32 = 0.0;
  for (var t: u32 = tid; t < seqLen; t += 64u) {
    let e: f32 = exp(scores[t] - maxScore);
    scores[t] = e;
    localSum += e;
  }
  smem[tid] = localSum;
  workgroupBarrier();
  for (var st: u32 = 32u; st > 0u; st >>= 1u) {
    if (tid < st) { smem[tid] += smem[tid + st]; }
    workgroupBarrier();
  }
  let invSum: f32 = 1.0 / smem[0];

  // 3. Weighted V sum (each thread handles d = tid, tid+64...)
  for (var d: u32 = tid; d < ${headDim}u; d += 64u) {
    var acc: f32 = 0.0;
    for (var t: u32 = 0u; t < seqLen; t++) {
      acc += (scores[t] * invSum) * vCache[kvBase + t * ${headDim}u + d];
    }
    outAttn[qBase + d] = acc;
  }
}`;
}

/**
 * GPU MoE Router + Top-K Selection + Softmax Renormalization (zero CPU sync!).
 * Computes logits[e] = W_router[e, :] @ x[:], picks topK experts, renormalizes softmax weights.
 * Dispatch: [1, 1, 1], @workgroup_size(32)
 */
export function buildMoeRouterTopKWGSL(
  dim: number,
  numExperts: number,
  topK: number,
): string {
  return `
@group(0) @binding(0) var<storage, read_write> outIds: array<u32>;
@group(0) @binding(1) var<storage, read_write> outWeights: array<f32>;
@group(0) @binding(2) var<storage, read> xIn: array<f32>;
@group(0) @binding(3) var<storage, read> routerW: array<f32>;

var<workgroup> logits: array<f32, ${numExperts}>;
var<workgroup> probs: array<f32, ${numExperts}>;

@compute @workgroup_size(32)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let e: u32 = lid.x;
  if (e < ${numExperts}u) {
    var s: f32 = 0.0;
    let base: u32 = e * ${dim}u;
    for (var i: u32 = 0u; i < ${dim}u; i++) {
      s += routerW[base + i] * xIn[i];
    }
    logits[e] = s;
  }
  workgroupBarrier();

  if (e == 0u) {
    // Full softmax over all experts, then select top-K and renormalize (exact GraniteMoE spec)
    var maxL: f32 = -1e30;
    for (var i: u32 = 0u; i < ${numExperts}u; i++) {
      maxL = max(maxL, logits[i]);
    }
    var sumExp: f32 = 0.0;
    for (var i: u32 = 0u; i < ${numExperts}u; i++) {
      let p: f32 = exp(logits[i] - maxL);
      probs[i] = p;
      sumExp += p;
    }
    let invAll: f32 = 1.0 / sumExp;
    for (var i: u32 = 0u; i < ${numExperts}u; i++) {
      probs[i] *= invAll;
    }

    var topSum: f32 = 0.0;
    for (var k: u32 = 0u; k < ${topK}u; k++) {
      var bestIdx: u32 = 0u;
      var bestVal: f32 = -1.0;
      for (var i: u32 = 0u; i < ${numExperts}u; i++) {
        if (probs[i] > bestVal) {
          bestVal = probs[i];
          bestIdx = i;
        }
      }
      outIds[k] = bestIdx;
      outWeights[k] = bestVal;
      topSum += bestVal;
      probs[bestIdx] = -2.0;
    }
    let invTop: f32 = 1.0 / max(topSum, 1e-8);
    for (var k: u32 = 0u; k < ${topK}u; k++) {
      outWeights[k] *= invTop;
    }
  }
}`;
}

/** Fused SwiGLU: out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]. */
export function buildSwiGluWGSL(n: number): string {
  return `
@group(0) @binding(0) var<storage, read_write> outY: array<f32>;
@group(0) @binding(1) var<storage, read> gateIn: array<f32>;
@group(0) @binding(2) var<storage, read> upIn: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i: u32 = gid.x;
  if (i >= ${n}u) { return; }
  let g: f32 = gateIn[i];
  outY[i] = (g / (1.0 + exp(-g))) * upIn[i];
}`;
}

/** Scaled residual add in-place: x[i] += scale * delta[i]. */
export function buildResidualAddWGSL(dim: number, scale: number): string {
  return `
@group(0) @binding(0) var<storage, read_write> xInOut: array<f32>;
@group(0) @binding(1) var<storage, read> delta: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i: u32 = gid.x;
  if (i >= ${dim}u) { return; }
  xInOut[i] += delta[i] * ${scale};
}`;
}

/** Single-workgroup GPU argmax over vocabSize logits (reads back only 4 bytes per token!). */
export function buildArgmaxWGSL(vocabSize: number): string {
  return `
@group(0) @binding(0) var<storage, read_write> outToken: array<u32>;
@group(0) @binding(1) var<storage, read> logits: array<f32>;

var<workgroup> bestVals: array<f32, 256>;
var<workgroup> bestIdxs: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid: u32 = lid.x;
  var bv: f32 = -1e30;
  var bi: u32 = 0u;
  for (var i: u32 = tid; i < ${vocabSize}u; i += 256u) {
    let v: f32 = logits[i];
    if (v > bv) { bv = v; bi = i; }
  }
  bestVals[tid] = bv;
  bestIdxs[tid] = bi;
  workgroupBarrier();

  for (var st: u32 = 128u; st > 0u; st >>= 1u) {
    if (tid < st && bestVals[tid + st] > bestVals[tid]) {
      bestVals[tid] = bestVals[tid + st];
      bestIdxs[tid] = bestIdxs[tid + st];
    }
    workgroupBarrier();
  }
  if (tid == 0u) {
    outToken[0] = bestIdxs[0];
  }
}`;
}
