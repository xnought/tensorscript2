import {
  Idx,
  type IdxExpr,
  unravelIndex,
} from "../ir/indexExpr.js";
import { type MatmulArg, numel, type UOp } from "../ir/uop.js";
import type { KernelPlan } from "./scheduler.js";
import type { CompiledKernel } from "./wgsl.js";

export interface MatmulConfig {
  readonly wgX: number;
  readonly wgY: number;
  readonly tm: number;
  readonly tn: number;
  readonly bk: number;
  readonly padSmem: boolean;
}

export const DEFAULT_MATMUL_CONFIG: MatmulConfig = {
  wgX: 16,
  wgY: 16,
  tm: 4,
  tn: 4,
  bk: 16,
  padSmem: true,
};

export const MATMUL_CANDIDATE_CONFIGS: readonly MatmulConfig[] = [
  DEFAULT_MATMUL_CONFIG, // 64x64x16, 256t
  { wgX: 16, wgY: 16, tm: 4, tn: 4, bk: 8, padSmem: true }, // 64x64x8, 256t (half smem, 2x occupancy)
  { wgX: 8, wgY: 8, tm: 4, tn: 4, bk: 16, padSmem: true }, // 32x32x16, 64t
  { wgX: 8, wgY: 8, tm: 8, tn: 4, bk: 8, padSmem: true }, // 64x32x8, 64t (high reg reuse)
  { wgX: 8, wgY: 8, tm: 4, tn: 8, bk: 8, padSmem: true }, // 32x64x8, 64t
  { wgX: 16, wgY: 8, tm: 4, tn: 4, bk: 16, padSmem: true }, // 32x64x16, 128t
  { wgX: 8, wgY: 16, tm: 4, tn: 4, bk: 16, padSmem: true }, // 64x32x16, 128t
  { wgX: 16, wgY: 16, tm: 2, tn: 2, bk: 16, padSmem: true }, // 32x32x16, 256t (low reg pressure)
  { wgX: 16, wgY: 16, tm: 4, tn: 4, bk: 16, padSmem: false }, // 64x64x16 no bank pad
];

export type EpilogueEmitter = (
  u: UOp,
  dims: IdxExpr[],
  stmts: string[],
  memo: Map<string, string>,
  matmulNodeId: number,
  matmulVarName: string,
) => string;

function batchBaseOffsetWGSL(
  batchVar: string,
  outBatchShape: readonly number[],
  inBatchShape: readonly number[],
  matStride: number,
): string {
  if (outBatchShape.length === 0 || numel(inBatchShape) <= 1) {
    return "0u";
  }
  const rank = outBatchShape.length;
  const pad = rank - inBatchShape.length;
  const outBatchN = numel(outBatchShape);
  const outCoords = unravelIndex(Idx.var(batchVar, outBatchN), outBatchShape);

  const inStrides: number[] = new Array(inBatchShape.length);
  let s = matStride;
  for (let i = inBatchShape.length - 1; i >= 0; i--) {
    inStrides[i] = s;
    s *= inBatchShape[i]!;
  }

  const terms: string[] = [];
  for (let i = 0; i < inBatchShape.length; i++) {
    if (inBatchShape[i]! > 1) {
      const c = outCoords[pad + i]!;
      terms.push(`(${renderSimpleIdx(c)} * ${inStrides[i]}u)`);
    }
  }
  return terms.length === 0 ? "0u" : terms.join(" + ");
}

function renderSimpleIdx(e: IdxExpr): string {
  switch (e.kind) {
    case "const":
      return `${e.val}u`;
    case "var":
      return e.name;
    case "add":
      return `(${renderSimpleIdx(e.a)} + ${renderSimpleIdx(e.b)})`;
    case "mul":
      return `(${renderSimpleIdx(e.a)} * ${renderSimpleIdx(e.b)})`;
    case "div":
      return `(${renderSimpleIdx(e.a)} / ${e.b}u)`;
    case "mod":
      return `(${renderSimpleIdx(e.a)} % ${e.b}u)`;
  }
}

/**
 * Parallel-K skinny-output MATMUL kernel for `N <= 16 && K >= 256` (e.g. `[128, 4096] @ [4096, 3]`).
 * Instead of launching only 1-2 workgroups of 64x64 tiles, parallelizes K across workgroup threads
 * with coalesced loads along the contiguous dimension (K when !transA, M when transA).
 */
function compileSkinnyMatmulKernel(
  plan: KernelPlan,
  matmulNode: UOp,
  bindings: string[],
  idxA: number,
  idxB: number,
  emitEpilogue: EpilogueEmitter,
): CompiledKernel {
  const { transA, transB, M, K, N } = matmulNode.arg as MatmulArg;
  const srcA = matmulNode.src[0]!;
  const srcB = matmulNode.src[1]!;
  const outBatchShape = matmulNode.shape.slice(0, -2);
  const batchA = srcA.shape.slice(0, -2);
  const batchB = srcB.shape.slice(0, -2);
  const B = numel(outBatchShape);

  const baseAExpr = batchBaseOffsetWGSL("b_idx", outBatchShape, batchA, M * K);
  const baseBExpr = batchBaseOffsetWGSL("b_idx", outBatchShape, batchB, K * N);
  const hasEpilogue = plan.root.id !== matmulNode.id;
  const batchCoords =
    outBatchShape.length > 0 ? unravelIndex(Idx.var("b_idx", B), outBatchShape) : [];

  // Choose coalesced thread layout:
  // - transA=true (A is [K, M], M contiguous): WG_M=16 along M, WG_K=16 along K -> 100% coalesced A loads!
  // - transA=false (A is [M, K], K contiguous): WG_M=1 along M, WG_K=256 along K -> 100% coalesced A loads!
  const WG_M = transA ? 16 : 1;
  const WG_K = transA ? 16 : 256;
  const gridX = Math.ceil(M / WG_M);
  const gridY = 1;
  const gridZ = B;

  const loadA = transA ? `in_${idxA}[baseA + k * ${M}u + m]` : `in_${idxA}[baseA + m * ${K}u + k]`;
  const loadB = (n: number) =>
    transB ? `in_${idxB}[baseB + ${n}u * ${K}u + k]` : `in_${idxB}[baseB + k * ${N}u + ${n}u]`;

  const accDecls: string[] = [];
  const fmaLines: string[] = [];
  const reduceAndStore: string[] = [];

  for (let n = 0; n < N; n++) {
    accDecls.push(`  var acc_${n}: f32 = 0.0;`);
    fmaLines.push(`      acc_${n} = fma(aVal, ${loadB(n)}, acc_${n});`);

    reduceAndStore.push(`  smem[lid.y * ${WG_M}u + lid.x] = acc_${n};`);
    reduceAndStore.push(`  workgroupBarrier();`);
    reduceAndStore.push(`  for (var st: u32 = ${WG_K / 2}u; st > 0u; st >>= 1u) {`);
    reduceAndStore.push(`    if (lid.y < st) {`);
    reduceAndStore.push(
      `      smem[lid.y * ${WG_M}u + lid.x] += smem[(lid.y + st) * ${WG_M}u + lid.x];`,
    );
    reduceAndStore.push(`    }`);
    reduceAndStore.push(`    workgroupBarrier();`);
    reduceAndStore.push(`  }`);
    reduceAndStore.push(`  if (lid.y == 0u && m < ${M}u) {`);
    if (!hasEpilogue) {
      reduceAndStore.push(`    out[baseOut + m * ${N}u + ${n}u] = smem[lid.x];`);
    } else {
      const epStmts: string[] = [];
      const epMemo = new Map<string, string>();
      const dims: IdxExpr[] = [...batchCoords, Idx.var("m", M), Idx.const(n)];
      const res = emitEpilogue(plan.root, dims, epStmts, epMemo, matmulNode.id, "smem[lid.x]");
      for (const s of epStmts) reduceAndStore.push(`    ${s}`);
      reduceAndStore.push(`    out[baseOut + m * ${N}u + ${n}u] = ${res};`);
    }
    reduceAndStore.push(`  }`);
    reduceAndStore.push(`  workgroupBarrier();`);
  }

  const wgsl = [
    ...bindings,
    `var<workgroup> smem: array<f32, ${WG_M * WG_K}>;`,
    ``,
    `@compute @workgroup_size(${WG_M}, ${WG_K})`,
    `fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {`,
    `  let b_idx: u32 = wg_id.z;`,
    `  let m: u32 = wg_id.x * ${WG_M}u + lid.x;`,
    `  let baseA: u32 = ${baseAExpr};`,
    `  let baseB: u32 = ${baseBExpr};`,
    `  let baseOut: u32 = b_idx * ${M * N}u;`,
    ...accDecls,
    `  if (m < ${M}u) {`,
    `    for (var k: u32 = lid.y; k < ${K}u; k += ${WG_K}u) {`,
    `      let aVal: f32 = ${loadA};`,
    ...fmaLines,
    `    }`,
    `  }`,
    ...reduceAndStore,
    `}`,
  ].join("\n");

  const tag = hasEpilogue ? "mm_skinny_epi" : "mm_skinny";
  const bPrefix = B > 1 ? `${B}x` : "";
  const tTag = `${transA ? "T" : "N"}${transB ? "T" : "N"}`;
  return {
    key: wgsl,
    wgsl,
    workgroups: [gridX, gridY, gridZ],
    label: `${tag}_${tTag}_${bPrefix}${M}x${K}x${N}`,
  };
}

/**
 * Compile a parameterized tiled MATMUL kernel (with optional zero-copy transA/transB
 * and fused epilogue!) for any valid MatmulConfig.
 */
export function compileMatmulKernel(
  plan: KernelPlan,
  matmulNode: UOp,
  bindings: string[],
  inputIndexMap: Map<number, number>,
  emitEpilogue: EpilogueEmitter,
  cfg: MatmulConfig = DEFAULT_MATMUL_CONFIG,
): CompiledKernel {
  const arg = matmulNode.arg as MatmulArg;
  const { transA, transB, M, K, N } = arg;
  const srcA = matmulNode.src[0]!;
  const srcB = matmulNode.src[1]!;

  const idxA = inputIndexMap.get(srcA.id);
  const idxB = inputIndexMap.get(srcB.id);
  if (idxA === undefined || idxB === undefined) {
    throw new Error("MATMUL inputs must be realized buffers in KernelPlan");
  }

  // Fast-path for skinny-output high-K GEMMs (e.g. [128, 4096] @ [4096, 3]), respecting 65535 gridX limit
  const skinnyWgM = transA ? 16 : 1;
  if (N <= 16 && K >= 256 && Math.ceil(M / skinnyWgM) <= 65535 && cfg === DEFAULT_MATMUL_CONFIG) {
    return compileSkinnyMatmulKernel(plan, matmulNode, bindings, idxA, idxB, emitEpilogue);
  }

  const outBatchShape = matmulNode.shape.slice(0, -2);
  const batchA = srcA.shape.slice(0, -2);
  const batchB = srcB.shape.slice(0, -2);
  const B = numel(outBatchShape);

  const { wgX, wgY, tm: TM, tn: TN, bk: BK, padSmem } = cfg;
  const BM = wgY * TM;
  const BN = wgX * TN;
  const numThreads = wgX * wgY;
  const TILE_A_STRIDE = padSmem ? BK + 1 : BK;
  const TILE_B_STRIDE = padSmem ? BN + 1 : BN;

  const totalA = BM * BK;
  const totalB = BK * BN;

  const gridX = Math.ceil(N / BN);
  const gridY = Math.ceil(M / BM);
  const gridZ = B;

  const baseAExpr = batchBaseOffsetWGSL("b_idx", outBatchShape, batchA, M * K);
  const baseBExpr = batchBaseOffsetWGSL("b_idx", outBatchShape, batchB, K * N);

  const loadAIdx = transA
    ? `baseA + gk * ${M}u + gm`
    : `baseA + gm * ${K}u + gk`;
  const loadBIdx = transB
    ? `baseB + gn * ${K}u + gk`
    : `baseB + gk * ${N}u + gn`;

  const hasEpilogue = plan.root.id !== matmulNode.id;
  const batchCoords =
    outBatchShape.length > 0
      ? unravelIndex(Idx.var("b_idx", B), outBatchShape)
      : [];

  // Emit TM x TN epilogue & coalesced global stores
  const rowDecls: string[] = [];
  for (let tm = 0; tm < TM; tm++) {
    rowDecls.push(`  let r_${tm}: u32 = wgRow + lid.y + ${tm * wgY}u;`);
  }
  const colDecls: string[] = [];
  for (let tn = 0; tn < TN; tn++) {
    colDecls.push(`  let c_${tn}: u32 = wgCol + lid.x + ${tn * wgX}u;`);
  }

  const storeLines: string[] = [];
  for (let tm = 0; tm < TM; tm++) {
    for (let tn = 0; tn < TN; tn++) {
      const rVar = `r_${tm}`;
      const cVar = `c_${tn}`;
      const accVar = `acc_${tm}_${tn}`;
      storeLines.push(`  if (${rVar} < ${M}u && ${cVar} < ${N}u) {`);
      if (!hasEpilogue) {
        storeLines.push(`    out[baseOut + ${rVar} * ${N}u + ${cVar}] = ${accVar};`);
      } else {
        const epStmts: string[] = [];
        const epMemo = new Map<string, string>();
        const dims: IdxExpr[] = [
          ...batchCoords,
          Idx.var(rVar, M),
          Idx.var(cVar, N),
        ];
        const res = emitEpilogue(
          plan.root,
          dims,
          epStmts,
          epMemo,
          matmulNode.id,
          accVar,
        );
        for (const s of epStmts) storeLines.push(`    ${s}`);
        storeLines.push(`    out[baseOut + ${rVar} * ${N}u + ${cVar}] = ${res};`);
      }
      storeLines.push(`  }`);
    }
  }

  const accDecls: string[] = [];
  for (let tm = 0; tm < TM; tm++) {
    for (let tn = 0; tn < TN; tn++) {
      accDecls.push(`  var acc_${tm}_${tn}: f32 = 0.0;`);
    }
  }

  const fmaLines: string[] = [];
  for (let tm = 0; tm < TM; tm++) {
    fmaLines.push(
      `      let a_${tm} = tileA[(lid.y + ${tm * wgY}u) * ${TILE_A_STRIDE}u + kk];`,
    );
  }
  for (let tn = 0; tn < TN; tn++) {
    fmaLines.push(
      `      let b_${tn} = tileB[kk * ${TILE_B_STRIDE}u + (lid.x + ${tn * wgX}u)];`,
    );
  }
  for (let tm = 0; tm < TM; tm++) {
    for (let tn = 0; tn < TN; tn++) {
      fmaLines.push(`      acc_${tm}_${tn} = fma(a_${tm}, b_${tn}, acc_${tm}_${tn});`);
    }
  }

  const wgsl = [
    ...bindings,
    `var<workgroup> tileA: array<f32, ${BM * TILE_A_STRIDE}>;`,
    `var<workgroup> tileB: array<f32, ${BK * TILE_B_STRIDE}>;`,
    ``,
    `@compute @workgroup_size(${wgX}, ${wgY})`,
    `fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {`,
    `  let b_idx: u32 = wg_id.z;`,
    `  let wgRow: u32 = wg_id.y * ${BM}u;`,
    `  let wgCol: u32 = wg_id.x * ${BN}u;`,
    `  let baseA: u32 = ${baseAExpr};`,
    `  let baseB: u32 = ${baseBExpr};`,
    `  let baseOut: u32 = b_idx * ${M * N}u;`,
    `  let tid: u32 = lid.y * ${wgX}u + lid.x;`,
    ...accDecls,
    `  for (var kt: u32 = 0u; kt < ${K}u; kt += ${BK}u) {`,
    `    for (var idx: u32 = tid; idx < ${totalA}u; idx += ${numThreads}u) {`,
    `      let r: u32 = idx / ${BK}u;`,
    `      let c: u32 = idx % ${BK}u;`,
    `      let gm: u32 = wgRow + r;`,
    `      let gk: u32 = kt + c;`,
    `      var valA: f32 = 0.0;`,
    `      if (gm < ${M}u && gk < ${K}u) { valA = in_${idxA}[${loadAIdx}]; }`,
    `      tileA[r * ${TILE_A_STRIDE}u + c] = valA;`,
    `    }`,
    `    for (var idx: u32 = tid; idx < ${totalB}u; idx += ${numThreads}u) {`,
    `      let r: u32 = idx / ${BN}u;`,
    `      let c: u32 = idx % ${BN}u;`,
    `      let gk: u32 = kt + r;`,
    `      let gn: u32 = wgCol + c;`,
    `      var valB: f32 = 0.0;`,
    `      if (gk < ${K}u && gn < ${N}u) { valB = in_${idxB}[${loadBIdx}]; }`,
    `      tileB[r * ${TILE_B_STRIDE}u + c] = valB;`,
    `    }`,
    `    workgroupBarrier();`,
    `    for (var kk: u32 = 0u; kk < ${BK}u; kk++) {`,
    ...fmaLines,
    `    }`,
    `    workgroupBarrier();`,
    `  }`,
    ...rowDecls,
    ...colDecls,
    ...storeLines,
    `}`,
  ].join("\n");

  const tag = hasEpilogue ? "mm_epi" : "matmul";
  const bPrefix = B > 1 ? `${B}x` : "";
  const tTag = `${transA ? "T" : "N"}${transB ? "T" : "N"}`;
  const cfgTag = `${BM}x${BN}x${BK}`;
  return {
    key: wgsl,
    wgsl,
    workgroups: [gridX, gridY, gridZ],
    label: `${tag}_${tTag}_${bPrefix}${M}x${K}x${N}_${cfgTag}`,
  };
}
