import {
  applyMovementBackward,
  Bool,
  type BoolExpr,
  flattenIndices,
  Idx,
  type IdxExpr,
  renderBoolWGSL,
  renderIdxWGSL,
  unravelIndex,
} from "../ir/indexExpr.js";
import { MOVEMENT_OPS, numel, Op, REDUCE_OPS, type UOp } from "../ir/uop.js";
import {
  compileMatmulKernel,
  DEFAULT_MATMUL_CONFIG,
  type MatmulConfig,
} from "./matmul.js";
import type { KernelPlan } from "./scheduler.js";

export interface KernelConfig {
  readonly matmul?: MatmulConfig;
  readonly wgSize?: 64 | 128 | 256;
  readonly vec4?: boolean;
  readonly hasSubgroups?: boolean;
}

export interface CompiledKernel {
  readonly key: string;
  readonly wgsl: string;
  readonly workgroups: [number, number, number];
  readonly label: string;
}

const MAX_WG_PER_DIM = 65535;

function fmtF32(v: number): string {
  if (!Number.isFinite(v)) {
    return v > 0 ? "3.402823466e+38" : "-3.402823466e+38";
  }
  const s = String(v);
  return s.includes(".") || s.includes("e") || s.includes("E") ? s : `${s}.0`;
}

function computeGrid(totalWorkgroups: number): {
  workgroups: [number, number, number];
  wrapped: boolean;
} {
  if (totalWorkgroups <= MAX_WG_PER_DIM) {
    return { workgroups: [Math.max(1, totalWorkgroups), 1, 1], wrapped: false };
  }
  const gx = MAX_WG_PER_DIM;
  const gy = Math.ceil(totalWorkgroups / gx);
  return { workgroups: [gx, gy, 1], wrapped: true };
}

/**
 * Find the single REDUCE node (if any) inside a kernel's fused slice.
 */
function findReduceInKernel(root: UOp, inputIds: Set<number>): UOp | null {
  const seen = new Set<number>();
  let found: UOp | null = null;
  const walk = (u: UOp, isRoot: boolean) => {
    if (seen.has(u.id)) return;
    seen.add(u.id);
    if (!isRoot && inputIds.has(u.id)) return;
    if (REDUCE_OPS.has(u.op)) {
      found = u;
      return;
    }
    for (const s of u.src) walk(s, false);
  };
  walk(root, true);
  return found;
}

interface CoordState {
  /** If set, the node is accessed contiguously at this flat linear index (fast-path!). */
  flat: IdxExpr | null;
  /** Multi-dimensional coordinates (computed lazily from `flat` when a movement op needs them). */
  dims: IdxExpr[] | null;
  valid: BoolExpr;
}

function getDims(state: CoordState, shape: readonly number[]): IdxExpr[] {
  if (state.dims) return state.dims;
  return unravelIndex(state.flat!, shape);
}

function getFlat(state: CoordState, shape: readonly number[]): IdxExpr {
  if (state.flat) return state.flat;
  return flattenIndices(state.dims!, shape);
}

function findMatmulInKernel(root: UOp, inputIds: Set<number>): UOp | null {
  const seen = new Set<number>();
  let found: UOp | null = null;
  const walk = (u: UOp, isRoot: boolean) => {
    if (seen.has(u.id)) return;
    seen.add(u.id);
    if (!isRoot && inputIds.has(u.id)) return;
    if (u.op === Op.MATMUL) {
      found = u;
      return;
    }
    for (const s of u.src) walk(s, false);
  };
  walk(root, true);
  return found;
}

/**
 * Check if an elementwise kernel is 100% contiguous (no non-RESHAPE movement ops)
 * and eligible for 128-bit `vec4<f32>` storage bindings!
 */
export function isVec4Eligible(plan: KernelPlan): boolean {
  const N = numel(plan.root.shape);
  if (N < 4 || N % 4 !== 0) return false;
  const inputIds = new Set(plan.inputs.map((inp) => inp.id));
  const seen = new Set<number>();
  let eligible = true;
  const walk = (u: UOp, isRoot: boolean) => {
    if (!eligible || seen.has(u.id)) return;
    seen.add(u.id);
    if (!isRoot && inputIds.has(u.id)) {
      if (numel(u.shape) !== N) eligible = false;
      return;
    }
    if (
      u.op === Op.MATMUL ||
      REDUCE_OPS.has(u.op) ||
      (MOVEMENT_OPS.has(u.op) && u.op !== Op.RESHAPE) ||
      u.op === Op.CMPLT ||
      u.op === Op.CMPEQ ||
      u.op === Op.WHERE
    ) {
      eligible = false;
      return;
    }
    for (const s of u.src) walk(s, false);
  };
  walk(plan.root, true);
  return eligible;
}

/**
 * Compile a scheduled KernelPlan into a standalone WGSL compute shader + dispatch grid.
 */
export function compileKernelToWGSL(
  plan: KernelPlan,
  config: KernelConfig = {},
): CompiledKernel {
  // =========================================================================
  // CASE -1: Fused Single-Kernel Workgroup Softmax (3 kernels -> 1 kernel!)
  // =========================================================================
  if (plan.fusedSoftmax) {
    const { axisSize, outerSize } = plan.fusedSoftmax;
    const useV4 = axisSize % 4 === 0;
    const len = useV4 ? axisSize / 4 : axisSize;
    const WG = len >= 256 ? 256 : len >= 128 ? 128 : len >= 64 ? 64 : 32;
    const { workgroups, wrapped } = computeGrid(outerSize);
    const rowDecl = wrapped
      ? `let row: u32 = workgroup_id.y * ${MAX_WG_PER_DIM}u + workgroup_id.x;`
      : `let row: u32 = workgroup_id.x;`;
    const cacheInSmem = axisSize <= 2048;

    if (useV4 && cacheInSmem) {
      if (config.hasSubgroups) {
        const wgsl = [
          `enable subgroups;`,
          `@group(0) @binding(0) var<storage, read_write> out: array<vec4<f32>>;`,
          `@group(0) @binding(1) var<storage, read> in_0: array<vec4<f32>>;`,
          `var<workgroup> rowBuf: array<vec4<f32>, ${len}>;`,
          `var<workgroup> sgPart: array<f32, 16>;`,
          ``,
          `@compute @workgroup_size(${WG})`,
          `fn main(@builtin(workgroup_id) workgroup_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>, @builtin(subgroup_invocation_id) sgLane: u32, @builtin(subgroup_size) sgSize: u32) {`,
          `  ${rowDecl}`,
          `  if (row >= ${outerSize}u) { return; }`,
          `  let lid: u32 = local_id.x;`,
          `  let sgId: u32 = lid / sgSize;`,
          `  let numSg: u32 = ${WG}u / sgSize;`,
          `  let base: u32 = row * ${len}u;`,
          `  var localMax: f32 = -3.402823466e+38;`,
          `  for (var i: u32 = lid; i < ${len}u; i += ${WG}u) {`,
          `    let v: vec4<f32> = in_0[base + i];`,
          `    rowBuf[i] = v;`,
          `    localMax = max(localMax, max(max(v.x, v.y), max(v.z, v.w)));`,
          `  }`,
          `  let sgMax: f32 = subgroupMax(localMax);`,
          `  if (sgLane == 0u) { sgPart[sgId] = sgMax; }`,
          `  workgroupBarrier();`,
          `  var rowMax: f32 = -3.402823466e+38;`,
          `  for (var s: u32 = 0u; s < numSg; s++) { rowMax = max(rowMax, sgPart[s]); }`,
          `  let maxV: vec4<f32> = vec4<f32>(rowMax);`,
          `  workgroupBarrier(); // Finish reading maxima before reusing shared memory for sums.`,
          `  var localSum: f32 = 0.0;`,
          `  for (var i: u32 = lid; i < ${len}u; i += ${WG}u) {`,
          `    let e: vec4<f32> = exp(rowBuf[i] - maxV);`,
          `    rowBuf[i] = e;`,
          `    localSum += (e.x + e.y) + (e.z + e.w);`,
          `  }`,
          `  let sgSum: f32 = subgroupAdd(localSum);`,
          `  if (sgLane == 0u) { sgPart[sgId] = sgSum; }`,
          `  workgroupBarrier();`,
          `  var rowSum: f32 = 0.0;`,
          `  for (var s: u32 = 0u; s < numSg; s++) { rowSum += sgPart[s]; }`,
          `  let invSum: vec4<f32> = vec4<f32>(1.0 / rowSum);`,
          `  for (var i: u32 = lid; i < ${len}u; i += ${WG}u) {`,
          `    out[base + i] = rowBuf[i] * invSum;`,
          `  }`,
          `}`,
        ].join("\n");
        return { key: wgsl, wgsl, workgroups, label: `softmax_v4_sg_${outerSize}x${axisSize}` };
      }
      const wgsl = [
        `@group(0) @binding(0) var<storage, read_write> out: array<vec4<f32>>;`,
        `@group(0) @binding(1) var<storage, read> in_0: array<vec4<f32>>;`,
        `var<workgroup> rowBuf: array<vec4<f32>, ${len}>;`,
        `var<workgroup> smem: array<f32, ${WG}>;`,
        ``,
        `@compute @workgroup_size(${WG})`,
        `fn main(@builtin(workgroup_id) workgroup_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>) {`,
        `  ${rowDecl}`,
        `  if (row >= ${outerSize}u) { return; }`,
        `  let lid: u32 = local_id.x;`,
        `  let base: u32 = row * ${len}u;`,
        `  var localMax: f32 = -3.402823466e+38;`,
        `  for (var i: u32 = lid; i < ${len}u; i += ${WG}u) {`,
        `    let v: vec4<f32> = in_0[base + i];`,
        `    rowBuf[i] = v;`,
        `    localMax = max(localMax, max(max(v.x, v.y), max(v.z, v.w)));`,
        `  }`,
        `  smem[lid] = localMax;`,
        `  workgroupBarrier();`,
        `  for (var st: u32 = ${WG / 2}u; st > 0u; st >>= 1u) {`,
        `    if (lid < st) { smem[lid] = max(smem[lid], smem[lid + st]); }`,
        `    workgroupBarrier();`,
        `  }`,
        `  let maxV: vec4<f32> = vec4<f32>(smem[0]);`,
        `  workgroupBarrier(); // Finish reading maxima before reusing shared memory for sums.`,
        `  var localSum: f32 = 0.0;`,
        `  for (var i: u32 = lid; i < ${len}u; i += ${WG}u) {`,
        `    let e: vec4<f32> = exp(rowBuf[i] - maxV);`,
        `    rowBuf[i] = e;`,
        `    localSum += (e.x + e.y) + (e.z + e.w);`,
        `  }`,
        `  smem[lid] = localSum;`,
        `  workgroupBarrier();`,
        `  for (var st: u32 = ${WG / 2}u; st > 0u; st >>= 1u) {`,
        `    if (lid < st) { smem[lid] += smem[lid + st]; }`,
        `    workgroupBarrier();`,
        `  }`,
        `  let invSum: vec4<f32> = vec4<f32>(1.0 / smem[0]);`,
        `  for (var i: u32 = lid; i < ${len}u; i += ${WG}u) {`,
        `    out[base + i] = rowBuf[i] * invSum;`,
        `  }`,
        `}`,
      ].join("\n");
      return { key: wgsl, wgsl, workgroups, label: `softmax_v4_smem_${outerSize}x${axisSize}` };
    }

    const elemT = useV4 ? "vec4<f32>" : "f32";
    const maxExpr = useV4 ? "max(max(v.x, v.y), max(v.z, v.w))" : "v";
    const sumExpr = useV4 ? "((e.x + e.y) + (e.z + e.w))" : "e";
    const subMax = useV4 ? "vec4<f32>(maxVal)" : "maxVal";
    const mulInv = useV4 ? "vec4<f32>(invSum)" : "invSum";
    const wgsl = [
      `@group(0) @binding(0) var<storage, read_write> out: array<${elemT}>;`,
      `@group(0) @binding(1) var<storage, read> in_0: array<${elemT}>;`,
      `var<workgroup> smem: array<f32, ${WG}>;`,
      ``,
      `@compute @workgroup_size(${WG})`,
      `fn main(@builtin(workgroup_id) workgroup_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>) {`,
      `  ${rowDecl}`,
      `  if (row >= ${outerSize}u) { return; }`,
      `  let lid: u32 = local_id.x;`,
      `  let base: u32 = row * ${len}u;`,
      `  var localMax: f32 = -3.402823466e+38;`,
      `  for (var i: u32 = lid; i < ${len}u; i += ${WG}u) {`,
      `    let v: ${elemT} = in_0[base + i];`,
      `    localMax = max(localMax, ${maxExpr});`,
      `  }`,
      `  smem[lid] = localMax;`,
      `  workgroupBarrier();`,
      `  for (var st: u32 = ${WG / 2}u; st > 0u; st >>= 1u) {`,
      `    if (lid < st) { smem[lid] = max(smem[lid], smem[lid + st]); }`,
      `    workgroupBarrier();`,
      `  }`,
      `  let maxVal: f32 = smem[0];`,
      `  workgroupBarrier(); // Finish reading maxima before reusing shared memory for sums.`,
      `  var localSum: f32 = 0.0;`,
      `  for (var i: u32 = lid; i < ${len}u; i += ${WG}u) {`,
      `    let e: ${elemT} = exp(in_0[base + i] - ${subMax});`,
      `    localSum += ${sumExpr};`,
      `  }`,
      `  smem[lid] = localSum;`,
      `  workgroupBarrier();`,
      `  for (var st: u32 = ${WG / 2}u; st > 0u; st >>= 1u) {`,
      `    if (lid < st) { smem[lid] += smem[lid + st]; }`,
      `    workgroupBarrier();`,
      `  }`,
      `  let invSum: f32 = 1.0 / smem[0];`,
      `  for (var i: u32 = lid; i < ${len}u; i += ${WG}u) {`,
      `    out[base + i] = exp(in_0[base + i] - ${subMax}) * ${mulInv};`,
      `  }`,
      `}`,
    ].join("\n");
    return { key: wgsl, wgsl, workgroups, label: `softmax_${useV4 ? "v4" : "f32"}_${outerSize}x${axisSize}` };
  }

  const inputIndexMap = new Map<number, number>();
  plan.inputs.forEach((inp, i) => inputIndexMap.set(inp.id, i));
  const inputIds = new Set(plan.inputs.map((inp) => inp.id));

  const matmulNode = findMatmulInKernel(plan.root, inputIds);
  const redNode = matmulNode ? null : findReduceInKernel(plan.root, inputIds);

  // Default to 128-bit vec4<f32> on contiguous elementwise kernels when eligible
  const useVec4 = Boolean(
    (config.vec4 ?? true) && !matmulNode && !redNode && isVec4Eligible(plan),
  );
  const elemType = useVec4 ? "vec4<f32>" : "f32";

  // Storage buffer declarations: binding 0 = output, bindings 1..K = inputs
  const bindings: string[] = [
    `@group(0) @binding(0) var<storage, read_write> out: array<${elemType}>;`,
  ];
  for (let i = 0; i < plan.inputs.length; i++) {
    bindings.push(
      `@group(0) @binding(${i + 1}) var<storage, read> in_${i}: array<${elemType}>;`,
    );
  }

  let tmpCounter = 0;
  const nextTmp = (prefix = "v") => `${prefix}_${tmpCounter++}`;

  /**
   * Recursively emit WGSL statements to compute `u` at `coord`, with intra-kernel CSE.
   */
  const emitExpr = (
    u: UOp,
    coord: CoordState,
    stmts: string[],
    memo: Map<string, string>,
    isRoot: boolean,
    reduceOverride?: { nodeId: number; varName: string },
  ): string => {
    if (reduceOverride && u.id === reduceOverride.nodeId) {
      return reduceOverride.varName;
    }

    // Input buffer load
    if (!isRoot && inputIndexMap.has(u.id)) {
      const idx = inputIndexMap.get(u.id)!;
      const flatExpr = getFlat(coord, u.shape);
      const flatWgsl = renderIdxWGSL(flatExpr);
      const validWgsl = renderBoolWGSL(coord.valid);
      const cacheKey = `in_${idx}|${flatWgsl}|${validWgsl}`;
      const hit = memo.get(cacheKey);
      if (hit) return hit;

      const v = nextTmp("ld");
      if (coord.valid.kind === "bconst" && coord.valid.val) {
        stmts.push(`let ${v}: ${elemType} = in_${idx}[${flatWgsl}];`);
      } else if (coord.valid.kind === "bconst" && !coord.valid.val) {
        stmts.push(`let ${v}: ${elemType} = ${useVec4 ? "vec4<f32>(0.0)" : "0.0"};`);
      } else {
        stmts.push(`var ${v}: ${elemType} = ${useVec4 ? "vec4<f32>(0.0)" : "0.0"};`);
        stmts.push(`if (${validWgsl}) { ${v} = in_${idx}[${flatWgsl}]; }`);
      }
      const outVar = u.dtype === "bool" && !useVec4 ? `(${v} != 0.0)` : v;
      memo.set(cacheKey, outVar);
      return outVar;
    }

    if (u.op === Op.CONST) {
      const lit = fmtF32(u.arg as number);
      return useVec4 ? `vec4<f32>(${lit})` : lit;
    }

    if (u.op === Op.CONTIGUOUS) {
      return emitExpr(u.src[0]!, coord, stmts, memo, false, reduceOverride);
    }

    // Movement ops transform coordinates backward (zero-copy!)
    if (MOVEMENT_OPS.has(u.op)) {
      const src = u.src[0]!;
      if (u.op === Op.RESHAPE && coord.flat !== null) {
        // Pure reshape on a contiguous index keeps the EXACT same flat index!
        return emitExpr(
          src,
          { flat: coord.flat, dims: null, valid: coord.valid },
          stmts,
          memo,
          false,
          reduceOverride,
        );
      }
      const dims = getDims(coord, u.shape);
      const { idx: nextDims, valid: nextValid } = applyMovementBackward(
        u.op as "RESHAPE" | "PERMUTE" | "EXPAND" | "PAD" | "SHRINK",
        u.arg,
        src.shape,
        u.shape,
        dims,
        coord.valid,
      );

      // Keep PAD behavior local (Tinygrad rule!): guard the entire child computation
      // with `if (padValid)` so padded-out lanes never evaluate `0/0`, `log(0)`, or OOB loads!
      if (u.op === Op.PAD && !(nextValid.kind === "bconst" && nextValid.val)) {
        const v = nextTmp("pad");
        if (nextValid.kind === "bconst" && !nextValid.val) {
          stmts.push(`let ${v}: ${elemType} = ${useVec4 ? "vec4<f32>(0.0)" : "0.0"};`);
          return v;
        }
        const padValidWgsl = renderBoolWGSL(nextValid);
        const innerStmts: string[] = [];
        const innerMemo = new Map<string, string>();
        const innerRes = emitExpr(
          src,
          { flat: null, dims: nextDims, valid: Bool.true() },
          innerStmts,
          innerMemo,
          false,
          reduceOverride,
        );
        stmts.push(`var ${v}: ${elemType} = ${useVec4 ? "vec4<f32>(0.0)" : "0.0"};`);
        stmts.push(`if (${padValidWgsl}) {`);
        for (const s of innerStmts) stmts.push(`  ${s}`);
        stmts.push(`  ${v} = ${innerRes};`);
        stmts.push(`}`);
        return v;
      }

      return emitExpr(
        src,
        { flat: null, dims: nextDims, valid: nextValid },
        stmts,
        memo,
        false,
        reduceOverride,
      );
    }

    // Memoize elementwise expressions by (uop.id, coord signature) for intra-kernel CSE (diamonds!)
    const sig =
      coord.flat !== null
        ? `F:${renderIdxWGSL(coord.flat)}:${renderBoolWGSL(coord.valid)}`
        : `D:${coord.dims!.map(renderIdxWGSL).join(",")}:${renderBoolWGSL(coord.valid)}`;
    const memoKey = `${u.id}|${sig}`;
    const cached = memo.get(memoKey);
    if (cached) return cached;

    const v = nextTmp("v");
    const zeroLit = useVec4 ? "vec4<f32>(0.0)" : "0.0";
    const oneLit = useVec4 ? "vec4<f32>(1.0)" : "1.0";
    switch (u.op) {
      // Unary
      case Op.NEG: {
        const a = emitExpr(u.src[0]!, coord, stmts, memo, false, reduceOverride);
        stmts.push(`let ${v}: ${elemType} = -(${a});`);
        break;
      }
      case Op.EXP: {
        const a = emitExpr(u.src[0]!, coord, stmts, memo, false, reduceOverride);
        stmts.push(`let ${v}: ${elemType} = exp(${a});`);
        break;
      }
      case Op.LOG: {
        const a = emitExpr(u.src[0]!, coord, stmts, memo, false, reduceOverride);
        stmts.push(`let ${v}: ${elemType} = log(${a});`);
        break;
      }
      case Op.SQRT: {
        const a = emitExpr(u.src[0]!, coord, stmts, memo, false, reduceOverride);
        stmts.push(`let ${v}: ${elemType} = sqrt(${a});`);
        break;
      }
      case Op.SIN: {
        const a = emitExpr(u.src[0]!, coord, stmts, memo, false, reduceOverride);
        stmts.push(`let ${v}: ${elemType} = sin(${a});`);
        break;
      }
      case Op.COS: {
        const a = emitExpr(u.src[0]!, coord, stmts, memo, false, reduceOverride);
        stmts.push(`let ${v}: ${elemType} = cos(${a});`);
        break;
      }
      case Op.RECIP: {
        const a = emitExpr(u.src[0]!, coord, stmts, memo, false, reduceOverride);
        stmts.push(`let ${v}: ${elemType} = ${oneLit} / (${a});`);
        break;
      }
      case Op.RELU: {
        const a = emitExpr(u.src[0]!, coord, stmts, memo, false, reduceOverride);
        stmts.push(`let ${v}: ${elemType} = max(${a}, ${zeroLit});`);
        break;
      }
      case Op.ABS: {
        const a = emitExpr(u.src[0]!, coord, stmts, memo, false, reduceOverride);
        stmts.push(`let ${v}: ${elemType} = abs(${a});`);
        break;
      }

      // Binary
      case Op.ADD:
      case Op.SUB:
      case Op.MUL:
      case Op.DIV: {
        const a = emitExpr(u.src[0]!, coord, stmts, memo, false, reduceOverride);
        const b = emitExpr(u.src[1]!, coord, stmts, memo, false, reduceOverride);
        const sym =
          u.op === Op.ADD ? "+" : u.op === Op.SUB ? "-" : u.op === Op.MUL ? "*" : "/";
        stmts.push(`let ${v}: ${elemType} = (${a} ${sym} ${b});`);
        break;
      }
      case Op.MAX: {
        const a = emitExpr(u.src[0]!, coord, stmts, memo, false, reduceOverride);
        const b = emitExpr(u.src[1]!, coord, stmts, memo, false, reduceOverride);
        stmts.push(`let ${v}: ${elemType} = max(${a}, ${b});`);
        break;
      }
      case Op.POW: {
        const a = emitExpr(u.src[0]!, coord, stmts, memo, false, reduceOverride);
        const b = emitExpr(u.src[1]!, coord, stmts, memo, false, reduceOverride);
        stmts.push(`let ${v}: ${elemType} = pow(${a}, ${b});`);
        break;
      }
      case Op.CMPLT: {
        const a = emitExpr(u.src[0]!, coord, stmts, memo, false, reduceOverride);
        const b = emitExpr(u.src[1]!, coord, stmts, memo, false, reduceOverride);
        stmts.push(`let ${v}: bool = (${a} < ${b});`);
        break;
      }
      case Op.CMPEQ: {
        const a = emitExpr(u.src[0]!, coord, stmts, memo, false, reduceOverride);
        const b = emitExpr(u.src[1]!, coord, stmts, memo, false, reduceOverride);
        stmts.push(`let ${v}: bool = (${a} == ${b});`);
        break;
      }
      case Op.WHERE: {
        const c = emitExpr(u.src[0]!, coord, stmts, memo, false, reduceOverride);
        const t = emitExpr(u.src[1]!, coord, stmts, memo, false, reduceOverride);
        const f = emitExpr(u.src[2]!, coord, stmts, memo, false, reduceOverride);
        // WGSL select(falseVal, trueVal, cond)!
        stmts.push(`let ${v}: f32 = select(${f}, ${t}, ${c});`);
        break;
      }
      default:
        throw new Error(`Unsupported UOp in elementwise WGSL codegen: ${u.op}`);
    }

    memo.set(memoKey, v);
    return v;
  };

  // =========================================================================
  // CASE 0: Dedicated Tiled MATMUL Kernel (with optional fused epilogue!)
  // =========================================================================
  if (matmulNode) {
    return compileMatmulKernel(
      plan,
      matmulNode,
      bindings,
      inputIndexMap,
      (u, dims, stmts, memo, mmId, mmVar) =>
        emitExpr(
          u,
          { flat: null, dims, valid: Bool.true() },
          stmts,
          memo,
          true,
          { nodeId: mmId, varName: mmVar },
        ),
      config.matmul ?? DEFAULT_MATMUL_CONFIG,
    );
  }

  // =========================================================================
  // CASE 1: Pure Elementwise / View Kernel (no REDUCE)
  // =========================================================================
  if (!redNode) {
    const N = useVec4 ? numel(plan.root.shape) / 4 : numel(plan.root.shape);
    const WG = config.wgSize ?? 256;
    const numWG = Math.ceil(N / WG);
    const { workgroups, wrapped } = computeGrid(numWG);

    const gidDecl = wrapped
      ? `let gid: u32 = global_id.y * ${MAX_WG_PER_DIM * WG}u + global_id.x;`
      : `let gid: u32 = global_id.x;`;

    const stmts: string[] = [];
    const memo = new Map<string, string>();
    const rootCoord: CoordState = {
      flat: Idx.var("gid", N),
      dims: null,
      valid: Bool.true(),
    };
    const res = emitExpr(plan.root, rootCoord, stmts, memo, true);
    const outExpr = plan.root.dtype === "bool" ? `select(0.0, 1.0, ${res})` : res;

    const wgsl = [
      ...bindings,
      ``,
      `@compute @workgroup_size(${WG})`,
      `fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {`,
      `  ${gidDecl}`,
      `  if (gid >= ${N}u) { return; }`,
      ...stmts.map((s) => `  ${s}`),
      `  out[gid] = ${outExpr};`,
      `}`,
    ].join("\n");

    const vTag = useVec4 ? "_v4" : "";
    return {
      key: wgsl,
      wgsl,
      workgroups,
      label: `ew_${plan.root.op}_${numel(plan.root.shape)}${vTag}_w${WG}`,
    };
  }

  // =========================================================================
  // CASE 2: Reduction Kernel (fused elementwise -> REDUCE -> elementwise)
  // =========================================================================
  const outN = numel(plan.root.shape);
  const redInput = redNode.src[0]!;
  const redAxes = (redNode.arg as { axes: number[] }).axes;
  const redShape = redAxes.map((a) => redInput.shape[a]!);
  const redN = numel(redShape);
  const isMax = redNode.op === Op.REDUCE_MAX;
  const initVal = isMax ? "-3.402823466e+38" : "0.0";
  const combine = (a: string, b: string) => (isMax ? `max(${a}, ${b})` : `(${a} + ${b})`);

  // Compute coordinates of redNode's output from `out_idx` (shape of redNode has size 1 on redAxes)
  const buildReduceCoords = (outVarName: string, redVarName: string): CoordState => {
    const outDimsForRed = unravelIndex(Idx.var(outVarName, outN), redNode.shape);
    const redDims = unravelIndex(Idx.var(redVarName, redN), redShape);
    const fullDims: IdxExpr[] = [...outDimsForRed];
    for (let k = 0; k < redAxes.length; k++) {
      fullDims[redAxes[k]!] = redDims[k]!;
    }
    return { flat: null, dims: fullDims, valid: Bool.true() };
  };

  // Subcase 2A-Coalesced: Leading-axis reduction (e.g. [H*W, G] -> [1, G]) where last axis
  // is NOT reduced! Tile lid.x across contiguous output elements for 100% coalesced memory loads!
  const lastAxis = redInput.shape.length - 1;
  const isLeadingReduce = !redAxes.includes(lastAxis) && outN >= 16 && redN >= 32;
  if (isLeadingReduce) {
    const WG_X = 16; // contiguous output threads
    const WG_Y = 16; // cooperative reduction threads
    const numWGX = Math.ceil(outN / WG_X);
    const { workgroups, wrapped } = computeGrid(numWGX);
    const outIdxDecl = wrapped
      ? `let out_idx: u32 = (workgroup_id.y * ${MAX_WG_PER_DIM}u + workgroup_id.x) * ${WG_X}u + local_id.x;`
      : `let out_idx: u32 = workgroup_id.x * ${WG_X}u + local_id.x;`;

    const loopStmts: string[] = [];
    const loopMemo = new Map<string, string>();
    const redCoord = buildReduceCoords("out_idx", "r_i");
    const redVal = emitExpr(redInput, redCoord, loopStmts, loopMemo, false);

    const postStmts: string[] = [];
    const postMemo = new Map<string, string>();
    const postRes = emitExpr(
      plan.root,
      { flat: Idx.var("out_idx", outN), dims: null, valid: Bool.true() },
      postStmts,
      postMemo,
      true,
      { nodeId: redNode.id, varName: "smem[local_id.x]" },
    );

    const wgsl = [
      ...bindings,
      `var<workgroup> smem: array<f32, ${WG_X * WG_Y}>;`,
      ``,
      `@compute @workgroup_size(${WG_X}, ${WG_Y})`,
      `fn main(@builtin(workgroup_id) workgroup_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>) {`,
      `  ${outIdxDecl}`,
      `  let lx: u32 = local_id.x;`,
      `  let ly: u32 = local_id.y;`,
      `  var acc: f32 = ${initVal};`,
      `  if (out_idx < ${outN}u) {`,
      `    for (var r_i: u32 = ly; r_i < ${redN}u; r_i += ${WG_Y}u) {`,
      ...loopStmts.map((s) => `      ${s}`),
      `      acc = ${combine("acc", redVal)};`,
      `    }`,
      `  }`,
      `  smem[ly * ${WG_X}u + lx] = acc;`,
      `  workgroupBarrier();`,
      `  for (var stride: u32 = ${WG_Y / 2}u; stride > 0u; stride >>= 1u) {`,
      `    if (ly < stride) {`,
      `      smem[ly * ${WG_X}u + lx] = ${combine("smem[ly * " + WG_X + "u + lx]", "smem[(ly + stride) * " + WG_X + "u + lx]")};`,
      `    }`,
      `    workgroupBarrier();`,
      `  }`,
      `  if (ly == 0u && out_idx < ${outN}u) {`,
      ...postStmts.map((s) => `    ${s}`),
      `    out[out_idx] = ${postRes};`,
      `  }`,
      `}`,
    ].join("\n");

    return {
      key: wgsl,
      wgsl,
      workgroups,
      label: `redCoal_${redNode.op}_${outN}x${redN}`,
    };
  }

  // Subcase 2A-Vec4: Direct contiguous last-axis vec4<f32> reduction (e.g. sum(axis=-1) [1024, 1024])
  // Verify post-reduce epilogue does not also reference in_0 (which is bound as vec4<f32> here).
  const postReadsInput = (() => {
    const seen = new Set<number>();
    let reads = false;
    const walkPost = (u: UOp) => {
      if (reads || seen.has(u.id) || u.id === redNode.id) return;
      seen.add(u.id);
      if (inputIds.has(u.id)) {
        reads = true;
        return;
      }
      for (const s of u.src) walkPost(s);
    };
    walkPost(plan.root);
    return reads;
  })();
  const isDirectLastAxisVec4 =
    redAxes.length === 1 &&
    redAxes[0] === lastAxis &&
    redN >= 64 &&
    redN % 4 === 0 &&
    outN <= 4096 &&
    plan.inputs.length === 1 &&
    inputIds.has(redInput.id) &&
    !postReadsInput;
  if (isDirectLastAxisVec4) {
    const redN4 = redN / 4;
    const WG = redN4 >= 256 ? 256 : redN4 >= 128 ? 128 : redN4 >= 64 ? 64 : 32;
    const { workgroups, wrapped } = computeGrid(outN);
    const outIdxDecl = wrapped
      ? `let out_idx: u32 = workgroup_id.y * ${MAX_WG_PER_DIM}u + workgroup_id.x;`
      : `let out_idx: u32 = workgroup_id.x;`;

    const postStmts: string[] = [];
    const postMemo = new Map<string, string>();
    const postRes = emitExpr(
      plan.root,
      { flat: Idx.var("out_idx", outN), dims: null, valid: Bool.true() },
      postStmts,
      postMemo,
      true,
      { nodeId: redNode.id, varName: "smem[0]" },
    );

    const accInit = isMax ? "vec4<f32>(-3.402823466e+38)" : "vec4<f32>(0.0)";
    const accUpdate = isMax ? "acc4 = max(acc4, in_0[base4 + r_i]);" : "acc4 += in_0[base4 + r_i];";
    const accCollapse = isMax
      ? "max(max(acc4.x, acc4.y), max(acc4.z, acc4.w))"
      : "((acc4.x + acc4.y) + (acc4.z + acc4.w))";

    if (config.hasSubgroups) {
      const sgOp = isMax ? "subgroupMax" : "subgroupAdd";
      const sgPostStmts: string[] = [];
      const sgPostMemo = new Map<string, string>();
      const sgPostRes = emitExpr(
        plan.root,
        { flat: Idx.var("out_idx", outN), dims: null, valid: Bool.true() },
        sgPostStmts,
        sgPostMemo,
        true,
        { nodeId: redNode.id, varName: "finalVal" },
      );
      const wgsl = [
        `enable subgroups;`,
        `@group(0) @binding(0) var<storage, read_write> out: array<f32>;`,
        `@group(0) @binding(1) var<storage, read> in_0: array<vec4<f32>>;`,
        `var<workgroup> sgPart: array<f32, 16>;`,
        ``,
        `@compute @workgroup_size(${WG})`,
        `fn main(@builtin(workgroup_id) workgroup_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>, @builtin(subgroup_invocation_id) sgLane: u32, @builtin(subgroup_size) sgSize: u32) {`,
        `  ${outIdxDecl}`,
        `  if (out_idx >= ${outN}u) { return; }`,
        `  let lid: u32 = local_id.x;`,
        `  let sgId: u32 = lid / sgSize;`,
        `  let numSg: u32 = ${WG}u / sgSize;`,
        `  let base4: u32 = out_idx * ${redN4}u;`,
        `  var acc4: vec4<f32> = ${accInit};`,
        `  for (var r_i: u32 = lid; r_i < ${redN4}u; r_i += ${WG}u) {`,
        `    ${accUpdate}`,
        `  }`,
        `  let sgVal: f32 = ${sgOp}(${accCollapse});`,
        `  if (sgLane == 0u) { sgPart[sgId] = sgVal; }`,
        `  workgroupBarrier();`,
        `  if (lid == 0u) {`,
        `    var finalVal: f32 = ${initVal};`,
        `    for (var s: u32 = 0u; s < numSg; s++) { finalVal = ${combine("finalVal", "sgPart[s]")}; }`,
        ...sgPostStmts.map((s) => `    ${s}`),
        `    out[out_idx] = ${sgPostRes};`,
        `  }`,
        `}`,
      ].join("\n");
      return { key: wgsl, wgsl, workgroups, label: `red2stage_v4_sg_${redNode.op}_${outN}x${redN}` };
    }

    const wgsl = [
      `@group(0) @binding(0) var<storage, read_write> out: array<f32>;`,
      `@group(0) @binding(1) var<storage, read> in_0: array<vec4<f32>>;`,
      `var<workgroup> smem: array<f32, ${WG}>;`,
      ``,
      `@compute @workgroup_size(${WG})`,
      `fn main(@builtin(workgroup_id) workgroup_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>) {`,
      `  ${outIdxDecl}`,
      `  if (out_idx >= ${outN}u) { return; }`,
      `  let lid: u32 = local_id.x;`,
      `  let base4: u32 = out_idx * ${redN4}u;`,
      `  var acc4: vec4<f32> = ${accInit};`,
      `  for (var r_i: u32 = lid; r_i < ${redN4}u; r_i += ${WG}u) {`,
      `    ${accUpdate}`,
      `  }`,
      `  smem[lid] = ${accCollapse};`,
      `  workgroupBarrier();`,
      `  for (var stride: u32 = ${WG / 2}u; stride > 0u; stride >>= 1u) {`,
      `    if (lid < stride) {`,
      `      smem[lid] = ${combine("smem[lid]", "smem[lid + stride]")};`,
      `    }`,
      `    workgroupBarrier();`,
      `  }`,
      `  if (lid == 0u) {`,
      ...postStmts.map((s) => `    ${s}`),
      `    out[out_idx] = ${postRes};`,
      `  }`,
      `}`,
    ].join("\n");

    return {
      key: wgsl,
      wgsl,
      workgroups,
      label: `red2stage_v4_${redNode.op}_${outN}x${redN}`,
    };
  }

  // Subcase 2A: 2-Stage Workgroup Shared-Memory Reduction (high parallelism for small outN)
  const useSharedMem = outN <= 2048 && redN >= 64;
  if (useSharedMem) {
    const defaultWG = redN >= 256 ? 256 : redN >= 128 ? 128 : 64;
    const WG = config.wgSize ? Math.min(config.wgSize, defaultWG) : defaultWG;
    const { workgroups, wrapped } = computeGrid(outN);
    const outIdxDecl = wrapped
      ? `let out_idx: u32 = workgroup_id.y * ${MAX_WG_PER_DIM}u + workgroup_id.x;`
      : `let out_idx: u32 = workgroup_id.x;`;

    const loopStmts: string[] = [];
    const loopMemo = new Map<string, string>();
    const redCoord = buildReduceCoords("out_idx", "r_i");
    const redVal = emitExpr(redInput, redCoord, loopStmts, loopMemo, false);

    const postStmts: string[] = [];
    const postMemo = new Map<string, string>();
    const postRes = emitExpr(
      plan.root,
      { flat: Idx.var("out_idx", outN), dims: null, valid: Bool.true() },
      postStmts,
      postMemo,
      true,
      { nodeId: redNode.id, varName: "smem[0]" },
    );

    const wgsl = [
      ...bindings,
      `var<workgroup> smem: array<f32, ${WG}>;`,
      ``,
      `@compute @workgroup_size(${WG})`,
      `fn main(@builtin(workgroup_id) workgroup_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>) {`,
      `  ${outIdxDecl}`,
      `  if (out_idx >= ${outN}u) { return; }`,
      `  let lid: u32 = local_id.x;`,
      `  var acc: f32 = ${initVal};`,
      `  for (var r_i: u32 = lid; r_i < ${redN}u; r_i += ${WG}u) {`,
      ...loopStmts.map((s) => `    ${s}`),
      `    acc = ${combine("acc", redVal)};`,
      `  }`,
      `  smem[lid] = acc;`,
      `  workgroupBarrier();`,
      `  for (var stride: u32 = ${WG / 2}u; stride > 0u; stride >>= 1u) {`,
      `    if (lid < stride) {`,
      `      smem[lid] = ${combine("smem[lid]", "smem[lid + stride]")};`,
      `    }`,
      `    workgroupBarrier();`,
      `  }`,
      `  if (lid == 0u) {`,
      ...postStmts.map((s) => `    ${s}`),
      `    out[out_idx] = ${postRes};`,
      `  }`,
      `}`,
    ].join("\n");

    return {
      key: wgsl,
      wgsl,
      workgroups,
      label: `red2stage_${redNode.op}_${outN}x${redN}`,
    };
  }

  // Subcase 2B: 1-Thread-Per-Output Reduction (high occupancy across many outputs)
  const WG = 256;
  const numWG = Math.ceil(outN / WG);
  const { workgroups, wrapped } = computeGrid(numWG);
  const gidDecl = wrapped
    ? `let gid: u32 = global_id.y * ${MAX_WG_PER_DIM * WG}u + global_id.x;`
    : `let gid: u32 = global_id.x;`;

  const loopStmts: string[] = [];
  const loopMemo = new Map<string, string>();
  const redCoord = buildReduceCoords("gid", "r_i");
  const redVal = emitExpr(redInput, redCoord, loopStmts, loopMemo, false);

  const postStmts: string[] = [];
  const postMemo = new Map<string, string>();
  const postRes = emitExpr(
    plan.root,
    { flat: Idx.var("gid", outN), dims: null, valid: Bool.true() },
    postStmts,
    postMemo,
    true,
    { nodeId: redNode.id, varName: "acc" },
  );

  const wgsl = [
    ...bindings,
    ``,
    `@compute @workgroup_size(${WG})`,
    `fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {`,
    `  ${gidDecl}`,
    `  if (gid >= ${outN}u) { return; }`,
    `  var acc: f32 = ${initVal};`,
    `  for (var r_i: u32 = 0u; r_i < ${redN}u; r_i++) {`,
    ...loopStmts.map((s) => `    ${s}`),
    `    acc = ${combine("acc", redVal)};`,
    `  }`,
    ...postStmts.map((s) => `  ${s}`),
    `  out[gid] = ${postRes};`,
    `}`,
  ].join("\n");

  return {
    key: wgsl,
    wgsl,
    workgroups,
    label: `red1t_${redNode.op}_${outN}x${redN}`,
  };
}
