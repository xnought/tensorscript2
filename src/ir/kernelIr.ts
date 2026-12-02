/**
 * TensorScript v2 Low-Level Kernel IR (`KernelIR`) + IR Optimization Passes + WGSL Lowering.
 *
 * Bridges high-level tensor / MoE semantics and hardware WebGPU execution:
 *   KernelIR (unoptimized) -> optimizeKernelIR() passes -> lowerKernelIRToWGSL() -> WGSL
 *
 * Every LLM & MoE kernel is constructed as a typed `KernelIR` program, transformed by
 * explicit IR optimization passes (vectorization, f16 scale packing, 2-row register blocking,
 * SwiGLU/residual fusion, shared-memory hoisting), and lowered directly to WGSL.
 */

export type KType = "f32" | "u32" | "i32" | "bool" | "vec2<f32>" | "vec2<u32>" | "vec4<f32>" | "vec4<u32>";

export interface KBinding {
  readonly binding: number;
  readonly name: string;
  readonly access: "read" | "read_write";
  readonly elemType: KType;
}

export interface KLocal {
  readonly name: string;
  readonly elemType: KType;
  readonly count: number;
}

export type KPassName =
  | "VECTORIZE_VEC4"
  | "PACK_F16_SCALES"
  | "PACK_F16_WEIGHTS"
  | "PACK_F16_KVCACHE"
  | "SUBGROUP_REDUCE"
  | "REGISTER_BLOCK_2ROWS"
  | "IMPLICIT_GEMM_CONV2D"
  | "FUSE_GROUPNORM_SILU"
  | "FUSE_GEGLU"
  | "ONLINE_FLASH_ATTN"
  | "FUSE_GATE_UP_SWIGLU"
  | "FUSE_RESIDUAL_ADD"
  | "HOIST_SMEM_METADATA"
  | "SWIGLU_EXP_CLAMP"
  | "PARALLEL_TREE_REDUCE";

export interface KernelOptOptions {
  readonly hasSubgroups?: boolean;
}

export type KStmt =
  | { readonly op: "LET"; readonly dst: string; readonly type?: KType; readonly expr: string }
  | { readonly op: "VAR"; readonly dst: string; readonly type: KType; readonly init: string }
  | { readonly op: "ASSIGN"; readonly lhs: string; readonly rhs: string; readonly compound?: "+=" | "*=" }
  | { readonly op: "BARRIER" }
  | { readonly op: "COMMENT"; readonly text: string }
  | { readonly op: "IF"; readonly cond: string; readonly body: readonly KStmt[]; readonly elseBody?: readonly KStmt[] }
  | { readonly op: "FOR"; readonly iter: string; readonly init: string; readonly cond: string; readonly step: string; readonly body: readonly KStmt[] }
  | { readonly op: "RETURN" }
  | { readonly op: "Q4_GEMV_CORE"; readonly inDim: number; readonly outDim: number; readonly isQ4_1: boolean; readonly outScale: number; readonly addResidualScale: number; readonly registerBlock2: boolean }
  | { readonly op: "Q4_MOE_GATE_UP_CORE"; readonly inDim: number; readonly outDim: number; readonly fusedSwiGlu: boolean; readonly clampExp: boolean }
  | { readonly op: "Q4_MOE_DOWN_CORE"; readonly inDim: number; readonly outDim: number; readonly topK: number; readonly isQ4_1: boolean; readonly addResidualScale: number; readonly registerBlock2: boolean; readonly hoistExpertsSmem: boolean }
  | { readonly op: "WARP_REDUCE_SUM"; readonly smem: string; readonly lane: string; readonly sIdx: string; readonly lanes: number; readonly smem2?: string };

export interface KernelIR {
  readonly name: string;
  readonly workgroupSize: [number, number, number];
  readonly bindings: readonly KBinding[];
  readonly locals: readonly KLocal[];
  readonly usesQ4Helper?: boolean;
  readonly usesUnpackF16?: boolean;
  readonly usesSubgroups?: boolean;
  readonly body: readonly KStmt[];
  readonly appliedPasses: readonly KPassName[];
}

export interface CompiledKernelIR {
  readonly rawIR: KernelIR;
  readonly optimizedIR: KernelIR;
  readonly wgsl: string;
  readonly irText: string;
  readonly passes: readonly KPassName[];
}

/**
 * Run deterministic IR optimization passes over a `KernelIR` program.
 * Transforms high-level kernel ops into hardware-optimized GPU schedules:
 * - `PACK_F16_SCALES`: ensures Q4 scale/min bindings use packed u32 (2× f16)
 * - `REGISTER_BLOCK_2ROWS`: upgrades 1-row Q4 GEMV / MoE Down to 2-rows/thread at (16, 4)
 * - `FUSE_GATE_UP_SWIGLU` + `SWIGLU_EXP_CLAMP`: fuses Gate+Up+SwiGLU with Metal fast-math guard
 * - `FUSE_RESIDUAL_ADD`: folds residual addition into GEMV epilogue
 * - `HOIST_SMEM_METADATA`: hoists top-K expert IDs/weights into workgroup SRAM
 * - `VECTORIZE_VEC4`: tags vec4<f32> vectorized memory paths
 */
export function optimizeKernelIR(ir: KernelIR, opts: KernelOptOptions = {}): KernelIR {
  const passes = new Set<KPassName>(ir.appliedPasses);
  const useSubgroups = opts.hasSubgroups === true;
  let wgSize: [number, number, number] = [...ir.workgroupSize];
  let locals = [...ir.locals];
  let usesQ4Helper = ir.usesQ4Helper ?? false;
  let usesUnpackF16 = ir.usesUnpackF16 ?? false;
  let usesSubgroups = ir.usesSubgroups ?? false;

  const hasVec4 = ir.bindings.some((b) => b.elemType === "vec4<f32>" || b.elemType === "vec4<u32>");
  if (hasVec4) passes.add("VECTORIZE_VEC4");

  const newBody: KStmt[] = ir.body.map((stmt) => {
    if (stmt.op === "Q4_GEMV_CORE") {
      usesQ4Helper = true;
      usesUnpackF16 = true;
      passes.add("PACK_F16_SCALES");
      passes.add("REGISTER_BLOCK_2ROWS");
      if (stmt.addResidualScale !== 0) passes.add("FUSE_RESIDUAL_ADD");
      wgSize = [16, 4, 1];
      if (useSubgroups) {
        usesSubgroups = true;
        passes.add("SUBGROUP_REDUCE");
        locals = [];
      } else {
        passes.add("PARALLEL_TREE_REDUCE");
        locals = [
          { name: "smem0", elemType: "f32", count: 64 },
          { name: "smem1", elemType: "f32", count: 64 },
        ];
      }
      return { ...stmt, registerBlock2: true };
    }
    if (stmt.op === "Q4_MOE_GATE_UP_CORE") {
      usesQ4Helper = true;
      usesUnpackF16 = true;
      passes.add("PACK_F16_SCALES");
      passes.add("FUSE_GATE_UP_SWIGLU");
      passes.add("REGISTER_BLOCK_2ROWS");
      passes.add("SWIGLU_EXP_CLAMP");
      wgSize = [16, 4, 1];
      if (useSubgroups) {
        usesSubgroups = true;
        passes.add("SUBGROUP_REDUCE");
        locals = [];
      } else {
        passes.add("PARALLEL_TREE_REDUCE");
        locals = [
          { name: "smemG0", elemType: "f32", count: 64 },
          { name: "smemU0", elemType: "f32", count: 64 },
          { name: "smemG1", elemType: "f32", count: 64 },
          { name: "smemU1", elemType: "f32", count: 64 },
        ];
      }
      return { ...stmt, fusedSwiGlu: true, clampExp: true };
    }
    if (stmt.op === "Q4_MOE_DOWN_CORE") {
      usesQ4Helper = true;
      usesUnpackF16 = true;
      passes.add("PACK_F16_SCALES");
      passes.add("REGISTER_BLOCK_2ROWS");
      passes.add("HOIST_SMEM_METADATA");
      if (stmt.addResidualScale !== 0) passes.add("FUSE_RESIDUAL_ADD");
      wgSize = [16, 4, 1];
      if (useSubgroups) {
        usesSubgroups = true;
        passes.add("SUBGROUP_REDUCE");
        locals = [
          { name: "eIdsSmem", elemType: "u32", count: stmt.topK },
          { name: "eWtsSmem", elemType: "f32", count: stmt.topK },
        ];
      } else {
        passes.add("PARALLEL_TREE_REDUCE");
        locals = [
          { name: "smem0", elemType: "f32", count: 64 },
          { name: "smem1", elemType: "f32", count: 64 },
          { name: "eIdsSmem", elemType: "u32", count: stmt.topK },
          { name: "eWtsSmem", elemType: "f32", count: stmt.topK },
        ];
      }
      return { ...stmt, registerBlock2: true, hoistExpertsSmem: true };
    }
    if (stmt.op === "WARP_REDUCE_SUM") {
      passes.add("PARALLEL_TREE_REDUCE");
    }
    return stmt;
  });

  return {
    ...ir,
    workgroupSize: wgSize,
    locals,
    usesQ4Helper,
    usesUnpackF16,
    usesSubgroups,
    body: newBody,
    appliedPasses: Array.from(passes),
  };
}

const Q4_HELPERS_WGSL = `
fn unpackF16At(packed: u32, idx: u32) -> f32 {
  let pair = unpack2x16float(packed);
  return select(pair.x, pair.y, (idx & 1u) != 0u);
}

fn dotQ4Block(q: vec4<u32>, d: f32, m: f32, xBase: u32) -> f32 {
  let m15 = vec4<u32>(15u);
  let lo0 = vec4<f32>(q & m15);
  let lo1 = vec4<f32>((q >> vec4<u32>(8u)) & m15);
  let lo2 = vec4<f32>((q >> vec4<u32>(16u)) & m15);
  let lo3 = vec4<f32>((q >> vec4<u32>(24u)) & m15);
  let hi0 = vec4<f32>((q >> vec4<u32>(4u)) & m15);
  let hi1 = vec4<f32>((q >> vec4<u32>(12u)) & m15);
  let hi2 = vec4<f32>((q >> vec4<u32>(20u)) & m15);
  let hi3 = vec4<f32>((q >> vec4<u32>(28u)) & m15);
  let x0 = xVec[xBase + 0u]; let x1 = xVec[xBase + 1u];
  let x2 = xVec[xBase + 2u]; let x3 = xVec[xBase + 3u];
  let x4 = xVec[xBase + 4u]; let x5 = xVec[xBase + 5u];
  let x6 = xVec[xBase + 6u]; let x7 = xVec[xBase + 7u];
  let acc =
    (lo0.x * x0.x + lo1.x * x0.y + lo2.x * x0.z + lo3.x * x0.w) +
    (lo0.y * x1.x + lo1.y * x1.y + lo2.y * x1.z + lo3.y * x1.w) +
    (lo0.z * x2.x + lo1.z * x2.y + lo2.z * x2.z + lo3.z * x2.w) +
    (lo0.w * x3.x + lo1.w * x3.y + lo2.w * x3.z + lo3.w * x3.w) +
    (hi0.x * x4.x + hi1.x * x4.y + hi2.x * x4.z + hi3.x * x4.w) +
    (hi0.y * x5.x + hi1.y * x5.y + hi2.y * x5.z + hi3.y * x5.w) +
    (hi0.z * x6.x + hi1.z * x6.y + hi2.z * x6.z + hi3.z * x6.w) +
    (hi0.w * x7.x + hi1.w * x7.y + hi2.w * x7.z + hi3.w * x7.w);
  let xs = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
  return d * acc + m * (xs.x + xs.y + xs.z + xs.w);
}

fn dotQ4Block2(q0: vec4<u32>, d0: f32, m0: f32, q1: vec4<u32>, d1: f32, m1: f32, xBase: u32) -> vec2<f32> {
  let x0 = xVec[xBase + 0u]; let x1 = xVec[xBase + 1u];
  let x2 = xVec[xBase + 2u]; let x3 = xVec[xBase + 3u];
  let x4 = xVec[xBase + 4u]; let x5 = xVec[xBase + 5u];
  let x6 = xVec[xBase + 6u]; let x7 = xVec[xBase + 7u];
  let xs = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
  let xSum = xs.x + xs.y + xs.z + xs.w;
  let m15 = vec4<u32>(15u);
  let a0 = vec4<f32>(q0 & m15); let a1 = vec4<f32>((q0 >> vec4<u32>(8u)) & m15);
  let a2 = vec4<f32>((q0 >> vec4<u32>(16u)) & m15); let a3 = vec4<f32>((q0 >> vec4<u32>(24u)) & m15);
  let a4 = vec4<f32>((q0 >> vec4<u32>(4u)) & m15); let a5 = vec4<f32>((q0 >> vec4<u32>(12u)) & m15);
  let a6 = vec4<f32>((q0 >> vec4<u32>(20u)) & m15); let a7 = vec4<f32>((q0 >> vec4<u32>(28u)) & m15);
  let acc0 =
    (a0.x * x0.x + a1.x * x0.y + a2.x * x0.z + a3.x * x0.w) +
    (a0.y * x1.x + a1.y * x1.y + a2.y * x1.z + a3.y * x1.w) +
    (a0.z * x2.x + a1.z * x2.y + a2.z * x2.z + a3.z * x2.w) +
    (a0.w * x3.x + a1.w * x3.y + a2.w * x3.z + a3.w * x3.w) +
    (a4.x * x4.x + a5.x * x4.y + a6.x * x4.z + a7.x * x4.w) +
    (a4.y * x5.x + a5.y * x5.y + a6.y * x5.z + a7.y * x5.w) +
    (a4.z * x6.x + a5.z * x6.y + a6.z * x6.z + a7.z * x6.w) +
    (a4.w * x7.x + a5.w * x7.y + a6.w * x7.z + a7.w * x7.w);
  let b0 = vec4<f32>(q1 & m15); let b1 = vec4<f32>((q1 >> vec4<u32>(8u)) & m15);
  let b2 = vec4<f32>((q1 >> vec4<u32>(16u)) & m15); let b3 = vec4<f32>((q1 >> vec4<u32>(24u)) & m15);
  let b4 = vec4<f32>((q1 >> vec4<u32>(4u)) & m15); let b5 = vec4<f32>((q1 >> vec4<u32>(12u)) & m15);
  let b6 = vec4<f32>((q1 >> vec4<u32>(20u)) & m15); let b7 = vec4<f32>((q1 >> vec4<u32>(28u)) & m15);
  let acc1 =
    (b0.x * x0.x + b1.x * x0.y + b2.x * x0.z + b3.x * x0.w) +
    (b0.y * x1.x + b1.y * x1.y + b2.y * x1.z + b3.y * x1.w) +
    (b0.z * x2.x + b1.z * x2.y + b2.z * x2.z + b3.z * x2.w) +
    (b0.w * x3.x + b1.w * x3.y + b2.w * x3.z + b3.w * x3.w) +
    (b4.x * x4.x + b5.x * x4.y + b6.x * x4.z + b7.x * x4.w) +
    (b4.y * x5.x + b5.y * x5.y + b6.y * x5.z + b7.y * x5.w) +
    (b4.z * x6.x + b5.z * x6.y + b6.z * x6.z + b7.z * x6.w) +
    (b4.w * x7.x + b5.w * x7.y + b6.w * x7.z + b7.w * x7.w);
  return vec2<f32>(d0 * acc0 + m0 * xSum, d1 * acc1 + m1 * xSum);
}

fn dotQ4BlockPair(qg: vec4<u32>, dg: f32, qu: vec4<u32>, du: f32, xBase: u32) -> vec2<f32> {
  return dotQ4Block2(qg, dg, -8.0 * dg, qu, du, -8.0 * du, xBase);
}`;

function emitSubgroupReduce16(vars: readonly string[], indent: string): string[] {
  const out: string[] = [];
  for (const st of [8, 4, 2, 1]) {
    for (const v of vars) {
      out.push(`${indent}${v} += subgroupShuffleDown(${v}, ${st}u);`);
    }
  }
  return out;
}

function lowerStmts(stmts: readonly KStmt[], indent: string, useSubgroups = false): string[] {
  const lines: string[] = [];
  for (const s of stmts) {
    switch (s.op) {
      case "COMMENT":
        lines.push(`${indent}// ${s.text}`);
        break;
      case "LET":
        lines.push(`${indent}let ${s.dst}${s.type ? `: ${s.type}` : ""} = ${s.expr};`);
        break;
      case "VAR":
        lines.push(`${indent}var ${s.dst}: ${s.type} = ${s.init};`);
        break;
      case "ASSIGN":
        lines.push(`${indent}${s.lhs} ${s.compound ?? "="} ${s.rhs};`);
        break;
      case "BARRIER":
        lines.push(`${indent}workgroupBarrier();`);
        break;
      case "RETURN":
        lines.push(`${indent}return;`);
        break;
      case "IF":
        lines.push(`${indent}if (${s.cond}) {`);
        lines.push(...lowerStmts(s.body, indent + "  ", useSubgroups));
        if (s.elseBody) {
          lines.push(`${indent}} else {`);
          lines.push(...lowerStmts(s.elseBody, indent + "  ", useSubgroups));
        }
        lines.push(`${indent}}`);
        break;
      case "FOR":
        lines.push(`${indent}for (var ${s.iter}: u32 = ${s.init}; ${s.cond}; ${s.step}) {`);
        lines.push(...lowerStmts(s.body, indent + "  ", useSubgroups));
        lines.push(`${indent}}`);
        break;
      case "WARP_REDUCE_SUM": {
        for (let st = s.lanes / 2; st >= 2; st >>= 1) {
          const second = s.smem2 ? ` ${s.smem2}[${s.sIdx}] += ${s.smem2}[${s.sIdx} + ${st}u];` : "";
          lines.push(`${indent}if (${s.lane} < ${st}u) { ${s.smem}[${s.sIdx}] += ${s.smem}[${s.sIdx} + ${st}u];${second} }`);
          lines.push(`${indent}workgroupBarrier();`);
        }
        break;
      }
      case "Q4_GEMV_CORE": {
        const numBlocks = s.inDim / 32;
        const min0 = s.isQ4_1 ? `unpackF16At(mins[blk0 >> 1u], blk0)` : `(-8.0 * d0)`;
        const min1 = s.isQ4_1 ? `unpackF16At(mins[blk1 >> 1u], blk1)` : `(-8.0 * d1)`;
        const val0 = useSubgroups ? `sum0` : `(smem0[rowBase] + smem0[rowBase + 1u])`;
        const val1 = useSubgroups ? `sum1` : `(smem1[rowBase] + smem1[rowBase + 1u])`;
        const w0 =
          s.addResidualScale !== 0
            ? `outY[row0] += ${val0} * ${s.addResidualScale};`
            : s.outScale === 1
              ? `outY[row0] = ${val0};`
              : `outY[row0] = ${val0} * ${s.outScale};`;
        const w1 =
          s.addResidualScale !== 0
            ? `outY[row1] += ${val1} * ${s.addResidualScale};`
            : s.outScale === 1
              ? `outY[row1] = ${val1};`
              : `outY[row1] = ${val1} * ${s.outScale};`;
        const reduceBlock = useSubgroups
          ? [
              ...emitSubgroupReduce16(["sum0", "sum1"], indent),
              `${indent}if (lane == 0u) {`,
              `${indent}  if (row0 < ${s.outDim}u) { ${w0} }`,
              `${indent}  if (row1 < ${s.outDim}u) { ${w1} }`,
              `${indent}}`,
            ]
          : [
              `${indent}let sIdx: u32 = lid.y * 16u + lane;`,
              `${indent}smem0[sIdx] = sum0; smem1[sIdx] = sum1;`,
              `${indent}workgroupBarrier();`,
              ...lowerStmts([{ op: "WARP_REDUCE_SUM", smem: "smem0", smem2: "smem1", lane: "lane", sIdx: "sIdx", lanes: 16 }], indent),
              `${indent}if (lane == 0u) {`,
              `${indent}  let rowBase: u32 = lid.y * 16u;`,
              `${indent}  if (row0 < ${s.outDim}u) { ${w0} }`,
              `${indent}  if (row1 < ${s.outDim}u) { ${w1} }`,
              `${indent}}`,
            ];
        lines.push(
          `${indent}let wgFlat: u32 = wg_id.y * 4096u + wg_id.x;`,
          `${indent}let row0: u32 = wgFlat * 8u + lid.y * 2u;`,
          `${indent}let row1: u32 = row0 + 1u;`,
          `${indent}let lane: u32 = lid.x;`,
          `${indent}var sum0: f32 = 0.0;`,
          `${indent}var sum1: f32 = 0.0;`,
          `${indent}if (row1 < ${s.outDim}u) {`,
          `${indent}  let base0: u32 = row0 * ${numBlocks}u;`,
          `${indent}  let base1: u32 = row1 * ${numBlocks}u;`,
          `${indent}  for (var b: u32 = lane; b < ${numBlocks}u; b += 16u) {`,
          `${indent}    let blk0: u32 = base0 + b; let blk1: u32 = base1 + b;`,
          `${indent}    let d0: f32 = unpackF16At(scales[blk0 >> 1u], blk0);`,
          `${indent}    let d1: f32 = unpackF16At(scales[blk1 >> 1u], blk1);`,
          `${indent}    let pair = dotQ4Block2(quants[blk0], d0, ${min0}, quants[blk1], d1, ${min1}, b * 8u);`,
          `${indent}    sum0 += pair.x; sum1 += pair.y;`,
          `${indent}  }`,
          `${indent}} else if (row0 < ${s.outDim}u) {`,
          `${indent}  let base0: u32 = row0 * ${numBlocks}u;`,
          `${indent}  for (var b: u32 = lane; b < ${numBlocks}u; b += 16u) {`,
          `${indent}    let blk0: u32 = base0 + b;`,
          `${indent}    let d0: f32 = unpackF16At(scales[blk0 >> 1u], blk0);`,
          `${indent}    sum0 += dotQ4Block(quants[blk0], d0, ${min0}, b * 8u);`,
          `${indent}  }`,
          `${indent}}`,
          ...reduceBlock,
        );
        break;
      }
      case "Q4_MOE_GATE_UP_CORE": {
        const numBlocks = s.inDim / 32;
        const blocksPerExpert = s.outDim * numBlocks;
        const reduceBlock = useSubgroups
          ? [
              ...emitSubgroupReduce16(["sumG0", "sumU0", "sumG1", "sumU1"], indent),
              `${indent}if (lane == 0u) {`,
              `${indent}  let outOff: u32 = eSlot * ${s.outDim}u;`,
              `${indent}  if (row0 < ${s.outDim}u) {`,
              `${indent}    let silu0: f32 = select(0.0, sumG0 / (1.0 + exp(-max(sumG0, -40.0))), sumG0 > -40.0);`,
              `${indent}    outY[outOff + row0] = silu0 * sumU0;`,
              `${indent}  }`,
              `${indent}  if (row1 < ${s.outDim}u) {`,
              `${indent}    let silu1: f32 = select(0.0, sumG1 / (1.0 + exp(-max(sumG1, -40.0))), sumG1 > -40.0);`,
              `${indent}    outY[outOff + row1] = silu1 * sumU1;`,
              `${indent}  }`,
              `${indent}}`,
            ]
          : [
              `${indent}let sIdx: u32 = lid.y * 16u + lane;`,
              `${indent}smemG0[sIdx] = sumG0; smemU0[sIdx] = sumU0;`,
              `${indent}smemG1[sIdx] = sumG1; smemU1[sIdx] = sumU1;`,
              `${indent}workgroupBarrier();`,
              ...lowerStmts([{ op: "WARP_REDUCE_SUM", smem: "smemG0", smem2: "smemU0", lane: "lane", sIdx: "sIdx", lanes: 16 }], indent),
              ...lowerStmts([{ op: "WARP_REDUCE_SUM", smem: "smemG1", smem2: "smemU1", lane: "lane", sIdx: "sIdx", lanes: 16 }], indent),
              `${indent}if (lane == 0u) {`,
              `${indent}  let rowBase: u32 = lid.y * 16u;`,
              `${indent}  let outOff: u32 = eSlot * ${s.outDim}u;`,
              `${indent}  if (row0 < ${s.outDim}u) {`,
              `${indent}    let g0: f32 = smemG0[rowBase] + smemG0[rowBase + 1u];`,
              `${indent}    let u0: f32 = smemU0[rowBase] + smemU0[rowBase + 1u];`,
              `${indent}    let silu0: f32 = select(0.0, g0 / (1.0 + exp(-max(g0, -40.0))), g0 > -40.0);`,
              `${indent}    outY[outOff + row0] = silu0 * u0;`,
              `${indent}  }`,
              `${indent}  if (row1 < ${s.outDim}u) {`,
              `${indent}    let g1: f32 = smemG1[rowBase] + smemG1[rowBase + 1u];`,
              `${indent}    let u1: f32 = smemU1[rowBase] + smemU1[rowBase + 1u];`,
              `${indent}    let silu1: f32 = select(0.0, g1 / (1.0 + exp(-max(g1, -40.0))), g1 > -40.0);`,
              `${indent}    outY[outOff + row1] = silu1 * u1;`,
              `${indent}  }`,
              `${indent}}`,
            ];
        lines.push(
          `${indent}let row0: u32 = wg_id.x * 8u + lid.y * 2u;`,
          `${indent}let row1: u32 = row0 + 1u;`,
          `${indent}let eSlot: u32 = wg_id.y;`,
          `${indent}let lane: u32 = lid.x;`,
          `${indent}var sumG0: f32 = 0.0; var sumU0: f32 = 0.0;`,
          `${indent}var sumG1: f32 = 0.0; var sumU1: f32 = 0.0;`,
          `${indent}let eId: u32 = expertIds[eSlot];`,
          `${indent}let eBase: u32 = eId * ${blocksPerExpert}u;`,
          `${indent}if (row1 < ${s.outDim}u) {`,
          `${indent}  let base0: u32 = eBase + row0 * ${numBlocks}u;`,
          `${indent}  let base1: u32 = eBase + row1 * ${numBlocks}u;`,
          `${indent}  for (var b: u32 = lane; b < ${numBlocks}u; b += 16u) {`,
          `${indent}    let blk0: u32 = base0 + b; let blk1: u32 = base1 + b;`,
          `${indent}    let xb: u32 = b * 8u;`,
          `${indent}    let dg0: f32 = unpackF16At(gScales[blk0 >> 1u], blk0);`,
          `${indent}    let du0: f32 = unpackF16At(uScales[blk0 >> 1u], blk0);`,
          `${indent}    let p0 = dotQ4BlockPair(gQuants[blk0], dg0, uQuants[blk0], du0, xb);`,
          `${indent}    let dg1: f32 = unpackF16At(gScales[blk1 >> 1u], blk1);`,
          `${indent}    let du1: f32 = unpackF16At(uScales[blk1 >> 1u], blk1);`,
          `${indent}    let p1 = dotQ4BlockPair(gQuants[blk1], dg1, uQuants[blk1], du1, xb);`,
          `${indent}    sumG0 += p0.x; sumU0 += p0.y; sumG1 += p1.x; sumU1 += p1.y;`,
          `${indent}  }`,
          `${indent}} else if (row0 < ${s.outDim}u) {`,
          `${indent}  let base0: u32 = eBase + row0 * ${numBlocks}u;`,
          `${indent}  for (var b: u32 = lane; b < ${numBlocks}u; b += 16u) {`,
          `${indent}    let blk0: u32 = base0 + b;`,
          `${indent}    let dg0: f32 = unpackF16At(gScales[blk0 >> 1u], blk0);`,
          `${indent}    let du0: f32 = unpackF16At(uScales[blk0 >> 1u], blk0);`,
          `${indent}    let p0 = dotQ4BlockPair(gQuants[blk0], dg0, uQuants[blk0], du0, b * 8u);`,
          `${indent}    sumG0 += p0.x; sumU0 += p0.y;`,
          `${indent}  }`,
          `${indent}}`,
          ...reduceBlock,
        );
        break;
      }
      case "Q4_MOE_DOWN_CORE": {
        const numBlocks = s.inDim / 32;
        const blocksPerExpert = s.outDim * numBlocks;
        const xVecStride = s.inDim / 4;
        const min0 = s.isQ4_1 ? `unpackF16At(mins[blk0 >> 1u], blk0)` : `(-8.0 * d0)`;
        const min1 = s.isQ4_1 ? `unpackF16At(mins[blk1 >> 1u], blk1)` : `(-8.0 * d1)`;
        const val0 = useSubgroups ? `sum0` : `(smem0[rowBase] + smem0[rowBase + 1u])`;
        const val1 = useSubgroups ? `sum1` : `(smem1[rowBase] + smem1[rowBase + 1u])`;
        const w0 =
          s.addResidualScale !== 0
            ? `outY[row0] += ${val0} * ${s.addResidualScale};`
            : `outY[row0] = ${val0};`;
        const w1 =
          s.addResidualScale !== 0
            ? `outY[row1] += ${val1} * ${s.addResidualScale};`
            : `outY[row1] = ${val1};`;
        const reduceBlock = useSubgroups
          ? [
              ...emitSubgroupReduce16(["sum0", "sum1"], indent),
              `${indent}if (lane == 0u) {`,
              `${indent}  if (row0 < ${s.outDim}u) { ${w0} }`,
              `${indent}  if (row1 < ${s.outDim}u) { ${w1} }`,
              `${indent}}`,
            ]
          : [
              `${indent}let sIdx: u32 = lid.y * 16u + lane;`,
              `${indent}smem0[sIdx] = sum0; smem1[sIdx] = sum1;`,
              `${indent}workgroupBarrier();`,
              ...lowerStmts([{ op: "WARP_REDUCE_SUM", smem: "smem0", smem2: "smem1", lane: "lane", sIdx: "sIdx", lanes: 16 }], indent),
              `${indent}if (lane == 0u) {`,
              `${indent}  let rowBase: u32 = lid.y * 16u;`,
              `${indent}  if (row0 < ${s.outDim}u) { ${w0} }`,
              `${indent}  if (row1 < ${s.outDim}u) { ${w1} }`,
              `${indent}}`,
            ];
        lines.push(
          `${indent}let flatTid: u32 = lid.y * 16u + lid.x;`,
          `${indent}if (flatTid < ${s.topK}u) { eIdsSmem[flatTid] = expertIds[flatTid]; eWtsSmem[flatTid] = expertWeights[flatTid]; }`,
          `${indent}workgroupBarrier();`,
          `${indent}let row0: u32 = wg_id.x * 8u + lid.y * 2u;`,
          `${indent}let row1: u32 = row0 + 1u;`,
          `${indent}let lane: u32 = lid.x;`,
          `${indent}var sum0: f32 = 0.0; var sum1: f32 = 0.0;`,
          `${indent}if (row1 < ${s.outDim}u) {`,
          `${indent}  for (var eSlot: u32 = 0u; eSlot < ${s.topK}u; eSlot++) {`,
          `${indent}    let eId: u32 = eIdsSmem[eSlot]; let eW: f32 = eWtsSmem[eSlot];`,
          `${indent}    let eBase: u32 = eId * ${blocksPerExpert}u;`,
          `${indent}    let base0: u32 = eBase + row0 * ${numBlocks}u;`,
          `${indent}    let base1: u32 = eBase + row1 * ${numBlocks}u;`,
          `${indent}    let xSlotBase: u32 = eSlot * ${xVecStride}u;`,
          `${indent}    var eSum0: f32 = 0.0; var eSum1: f32 = 0.0;`,
          `${indent}    for (var b: u32 = lane; b < ${numBlocks}u; b += 16u) {`,
          `${indent}      let blk0: u32 = base0 + b; let blk1: u32 = base1 + b;`,
          `${indent}      let d0: f32 = unpackF16At(scales[blk0 >> 1u], blk0);`,
          `${indent}      let d1: f32 = unpackF16At(scales[blk1 >> 1u], blk1);`,
          `${indent}      let pair = dotQ4Block2(quants[blk0], d0, ${min0}, quants[blk1], d1, ${min1}, xSlotBase + b * 8u);`,
          `${indent}      eSum0 += pair.x; eSum1 += pair.y;`,
          `${indent}    }`,
          `${indent}    sum0 += eW * eSum0; sum1 += eW * eSum1;`,
          `${indent}  }`,
          `${indent}} else if (row0 < ${s.outDim}u) {`,
          `${indent}  for (var eSlot: u32 = 0u; eSlot < ${s.topK}u; eSlot++) {`,
          `${indent}    let eId: u32 = eIdsSmem[eSlot]; let eW: f32 = eWtsSmem[eSlot];`,
          `${indent}    let base0: u32 = eId * ${blocksPerExpert}u + row0 * ${numBlocks}u;`,
          `${indent}    let xSlotBase: u32 = eSlot * ${xVecStride}u;`,
          `${indent}    var eSum0: f32 = 0.0;`,
          `${indent}    for (var b: u32 = lane; b < ${numBlocks}u; b += 16u) {`,
          `${indent}      let blk0: u32 = base0 + b;`,
          `${indent}      let d0: f32 = unpackF16At(scales[blk0 >> 1u], blk0);`,
          `${indent}      eSum0 += dotQ4Block(quants[blk0], d0, ${min0}, xSlotBase + b * 8u);`,
          `${indent}    }`,
          `${indent}    sum0 += eW * eSum0;`,
          `${indent}  }`,
          `${indent}}`,
          ...reduceBlock,
        );
        break;
      }
    }
  }
  return lines;
}

/** Lower an optimized `KernelIR` program directly to WGSL source code. */
export function lowerKernelIRToWGSL(ir: KernelIR): string {
  const out: string[] = [];
  if (ir.usesSubgroups) {
    out.push("enable subgroups;", "");
  }
  for (const b of ir.bindings) {
    out.push(`@group(0) @binding(${b.binding}) var<storage, ${b.access}> ${b.name}: array<${b.elemType}>;`);
  }
  if (ir.locals.length > 0) out.push("");
  for (const l of ir.locals) {
    out.push(`var<workgroup> ${l.name}: array<${l.elemType}, ${l.count}>;`);
  }
  if (ir.usesQ4Helper) out.push(Q4_HELPERS_WGSL);
  const [wx, wy, wz] = ir.workgroupSize;
  const wgAttr = wz > 1 ? `${wx}, ${wy}, ${wz}` : wy > 1 ? `${wx}, ${wy}` : `${wx}`;
  out.push(
    "",
    `@compute @workgroup_size(${wgAttr})`,
    `fn main(`,
    `  @builtin(workgroup_id) wg_id: vec3<u32>,`,
    `  @builtin(local_invocation_id) lid: vec3<u32>,`,
    `  @builtin(global_invocation_id) gid: vec3<u32>`,
    `) {`,
    ...lowerStmts(ir.body, "  ", ir.usesSubgroups === true),
    `}`,
  );
  return out.join("\n");
}

function formatStmtsIR(stmts: readonly KStmt[], indent: string): string[] {
  const lines: string[] = [];
  for (const s of stmts) {
    switch (s.op) {
      case "COMMENT":
        lines.push(`${indent}; ${s.text}`);
        break;
      case "LET":
        lines.push(`${indent}%${s.dst}${s.type ? ` : ${s.type}` : ""} = ${s.expr}`);
        break;
      case "VAR":
        lines.push(`${indent}ALLOCA %${s.dst} : ${s.type} = ${s.init}`);
        break;
      case "ASSIGN":
        lines.push(`${indent}STORE ${s.lhs} ${s.compound ?? "="} ${s.rhs}`);
        break;
      case "BARRIER":
        lines.push(`${indent}BARRIER.workgroup`);
        break;
      case "RETURN":
        lines.push(`${indent}RET`);
        break;
      case "IF":
        lines.push(`${indent}IF (${s.cond}) {`);
        lines.push(...formatStmtsIR(s.body, indent + "  "));
        if (s.elseBody) {
          lines.push(`${indent}} ELSE {`);
          lines.push(...formatStmtsIR(s.elseBody, indent + "  "));
        }
        lines.push(`${indent}}`);
        break;
      case "FOR":
        lines.push(`${indent}RANGE %${s.iter} = ${s.init} while (${s.cond}) step (${s.step}) {`);
        lines.push(...formatStmtsIR(s.body, indent + "  "));
        lines.push(`${indent}}`);
        break;
      case "WARP_REDUCE_SUM":
        lines.push(`${indent}REDUCE_TREE.sum ${s.smem}${s.smem2 ? `, ${s.smem2}` : ""} [lanes=${s.lanes}]`);
        break;
      case "Q4_GEMV_CORE":
        lines.push(
          `${indent}Q4_GEMV.${s.isQ4_1 ? "q4_1" : "q4_0"} [in=${s.inDim}, out=${s.outDim}, 2row_regblock=${s.registerBlock2}, scale=${s.outScale}, resid=${s.addResidualScale}]`,
          `${indent}  LOAD.vec4<u32> quants | UNPACK_F16 scales -> DOT_Q4_2ROW(xVec)`,
          `${indent}  REDUCE_TREE.sum smem0, smem1 [lanes=16] -> ${s.addResidualScale !== 0 ? "FUSED_RESIDUAL_ADD" : "STORE"} outY`,
        );
        break;
      case "Q4_MOE_GATE_UP_CORE":
        lines.push(
          `${indent}MOE_INDEXED_GEMV.gate_up [in=${s.inDim}, out=${s.outDim}, fused_swiglu=${s.fusedSwiGlu}, clamp_exp=${s.clampExp}]`,
          `${indent}  %eId = LOAD.u32 expertIds[wg_id.y]`,
          `${indent}  LOAD.vec4<u32> gQuants[%eId], uQuants[%eId] | UNPACK_F16 gScales, uScales -> DOT_Q4_PAIR(xVec)`,
          `${indent}  REDUCE_TREE.sum smemG, smemU [lanes=8] -> SWIGLU_CLAMP(g, u) -> STORE outY`,
        );
        break;
      case "Q4_MOE_DOWN_CORE":
        lines.push(
          `${indent}MOE_DOWN_WEIGHTED_SUM.${s.isQ4_1 ? "q4_1" : "q4_0"} [in=${s.inDim}, out=${s.outDim}, topK=${s.topK}, 2row_regblock=${s.registerBlock2}, smem_hoist=${s.hoistExpertsSmem}]`,
          `${indent}  HOIST_LOCAL eIdsSmem[0..${s.topK - 1}], eWtsSmem[0..${s.topK - 1}] ; BARRIER.workgroup`,
          `${indent}  FOR %eSlot in 0..${s.topK - 1}: ACC += eWtsSmem[%eSlot] * DOT_Q4_2ROW(quants[eIdsSmem[%eSlot]], xVec[%eSlot])`,
          `${indent}  REDUCE_TREE.sum smem0, smem1 [lanes=16] -> ${s.addResidualScale !== 0 ? "FUSED_RESIDUAL_ADD" : "STORE"} outY`,
        );
        break;
    }
  }
  return lines;
}

/** Format an optimized `KernelIR` program as human-readable SSA IR for the Mission Control inspector. */
export function formatKernelIR(ir: KernelIR): string {
  const lines: string[] = [
    `; KERNEL_IR: ${ir.name}`,
    `; WORKGROUP: [${ir.workgroupSize.join(", ")}]`,
    `; OPT_PASSES: ${ir.appliedPasses.length > 0 ? ir.appliedPasses.join(" -> ") : "NONE"}`,
    "",
  ];
  for (const b of ir.bindings) {
    lines.push(`DEFINE_GLOBAL @${b.binding} %${b.name} : ptr<${b.access}, array<${b.elemType}>>`);
  }
  for (const l of ir.locals) {
    lines.push(`DEFINE_LOCAL  %${l.name} : array<${l.elemType}, ${l.count}>`);
  }
  lines.push("", `KERNEL @${ir.name}() {`);
  lines.push(...formatStmtsIR(ir.body, "  "));
  lines.push("}");
  return lines.join("\n");
}

/** Full compilation pipeline: KernelIR -> optimizeKernelIR() -> lowerKernelIRToWGSL() + formatted IR. */
export function compileKernelIR(rawIR: KernelIR, opts: KernelOptOptions = {}): CompiledKernelIR {
  const optimizedIR = optimizeKernelIR(rawIR, opts);
  return {
    rawIR,
    optimizedIR,
    wgsl: lowerKernelIRToWGSL(optimizedIR),
    irText: formatKernelIR(optimizedIR),
    passes: optimizedIR.appliedPasses,
  };
}
