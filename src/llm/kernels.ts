/**
 * High-throughput WebGPU kernels for Q4_0 / Q4_1 LLM & MoE autoregressive decode.
 *
 * Every kernel in `LlmEngine` is constructed as typed `KernelIR`, transformed by
 * `optimizeKernelIR()` passes (f16 scale packing, 2-row register blocking, SwiGLU/residual
 * fusion, vec4 vectorization, shared-memory hoisting), and lowered to WGSL via `lowerKernelIRToWGSL()`.
 */
import {
  type CompiledKernelIR,
  compileKernelIR,
  type KBinding,
  type KernelIR,
  type KernelOptOptions,
  type KPassName,
} from "../ir/kernelIr.js";

export function compileQ4GemvIR(
  name: string,
  inDim: number,
  outDim: number,
  isQ4_1: boolean,
  outScale = 1.0,
  addResidualScale = 0.0,
  opts?: KernelOptOptions,
): CompiledKernelIR {
  const bindings: KBinding[] = [
    { binding: 0, name: "outY", access: "read_write", elemType: "f32" },
    { binding: 1, name: "xVec", access: "read", elemType: "vec4<f32>" },
    { binding: 2, name: "quants", access: "read", elemType: "vec4<u32>" },
    { binding: 3, name: "scales", access: "read", elemType: "u32" },
  ];
  if (isQ4_1) bindings.push({ binding: 4, name: "mins", access: "read", elemType: "u32" });
  const raw: KernelIR = {
    name,
    workgroupSize: [32, 4, 1],
    bindings,
    locals: [{ name: "smem", elemType: "f32", count: 128 }],
    appliedPasses: [],
    body: [
      {
        op: "Q4_GEMV_CORE",
        inDim,
        outDim,
        isQ4_1,
        outScale,
        addResidualScale,
        registerBlock2: false,
      },
    ],
  };
  return compileKernelIR(raw, opts);
}

export function compileQ4MoeGateUpSwiGluIR(
  inDim: number,
  outDim: number,
  opts?: KernelOptOptions,
): CompiledKernelIR {
  const raw: KernelIR = {
    name: "MOE_GATE_UP_SWIGLU",
    workgroupSize: [32, 4, 1],
    bindings: [
      { binding: 0, name: "outY", access: "read_write", elemType: "f32" },
      { binding: 1, name: "xVec", access: "read", elemType: "vec4<f32>" },
      { binding: 2, name: "gQuants", access: "read", elemType: "vec4<u32>" },
      { binding: 3, name: "gScales", access: "read", elemType: "u32" },
      { binding: 4, name: "uQuants", access: "read", elemType: "vec4<u32>" },
      { binding: 5, name: "uScales", access: "read", elemType: "u32" },
      { binding: 6, name: "expertIds", access: "read", elemType: "u32" },
    ],
    locals: [
      { name: "smemG", elemType: "f32", count: 128 },
      { name: "smemU", elemType: "f32", count: 128 },
    ],
    appliedPasses: [],
    body: [{ op: "Q4_MOE_GATE_UP_CORE", inDim, outDim, fusedSwiGlu: false, clampExp: false }],
  };
  return compileKernelIR(raw, opts);
}

export function compileQ4MoeDownIR(
  inDim: number,
  outDim: number,
  topK: number,
  isQ4_1: boolean,
  addResidualScale = 0.0,
  opts?: KernelOptOptions,
): CompiledKernelIR {
  const bindings: KBinding[] = [
    { binding: 0, name: "outY", access: "read_write", elemType: "f32" },
    { binding: 1, name: "xVec", access: "read", elemType: "vec4<f32>" },
    { binding: 2, name: "quants", access: "read", elemType: "vec4<u32>" },
    { binding: 3, name: "scales", access: "read", elemType: "u32" },
    { binding: 4, name: "expertIds", access: "read", elemType: "u32" },
    { binding: 5, name: "expertWeights", access: "read", elemType: "f32" },
  ];
  if (isQ4_1) bindings.push({ binding: 6, name: "mins", access: "read", elemType: "u32" });
  const raw: KernelIR = {
    name: "MOE_DOWN_SUM_RES",
    workgroupSize: [32, 4, 1],
    bindings,
    locals: [{ name: "smem", elemType: "f32", count: 128 }],
    appliedPasses: [],
    body: [
      {
        op: "Q4_MOE_DOWN_CORE",
        inDim,
        outDim,
        topK,
        isQ4_1,
        addResidualScale,
        registerBlock2: false,
        hoistExpertsSmem: false,
      },
    ],
  };
  return compileKernelIR(raw, opts);
}

export function compileRmsNormIR(dim: number, eps: number, opts?: KernelOptOptions): CompiledKernelIR {
  const dim4 = dim / 4;
  if (opts?.hasSubgroups) {
    const wgsl = `
enable subgroups;

@group(0) @binding(0) var<storage, read_write> outY: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> xIn: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> weight: array<vec4<f32>>;

var<workgroup> sgPart: array<f32, 16>;

@compute @workgroup_size(256)
fn main(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(subgroup_invocation_id) sgLane: u32,
  @builtin(subgroup_size) sgSize: u32
) {
  let tid: u32 = lid.x;
  let sgId: u32 = tid / sgSize;
  let numSg: u32 = 256u / sgSize;
  var ss: f32 = 0.0;
  for (var i: u32 = tid; i < ${dim4}u; i += 256u) {
    let v = xIn[i];
    ss += dot(v, v);
  }
  let sgSum: f32 = subgroupAdd(ss);
  if (sgLane == 0u) { sgPart[sgId] = sgSum; }
  workgroupBarrier();
  var totalSs: f32 = 0.0;
  for (var s: u32 = 0u; s < numSg; s++) { totalSs += sgPart[s]; }
  let invRms: f32 = inverseSqrt(totalSs / ${dim}.0 + ${eps});
  for (var i: u32 = tid; i < ${dim4}u; i += 256u) {
    outY[i] = xIn[i] * invRms * weight[i];
  }
}`;
    return wrapCustomIR("RMSNORM", [256, 1, 1], wgsl, ["VECTORIZE_VEC4", "SUBGROUP_REDUCE"], [
      `RMSNORM.vec4.subgroupAdd dim=${dim}, eps=${eps} (1 barrier)`,
    ]);
  }
  return compileKernelIR({
    name: "RMSNORM",
    workgroupSize: [256, 1, 1],
    bindings: [
      { binding: 0, name: "outY", access: "read_write", elemType: "vec4<f32>" },
      { binding: 1, name: "xIn", access: "read", elemType: "vec4<f32>" },
      { binding: 2, name: "weight", access: "read", elemType: "vec4<f32>" },
    ],
    locals: [{ name: "smem", elemType: "f32", count: 256 }],
    appliedPasses: ["PARALLEL_TREE_REDUCE"],
    body: [
      { op: "LET", dst: "tid", type: "u32", expr: "lid.x" },
      { op: "VAR", dst: "ss", type: "f32", init: "0.0" },
      {
        op: "FOR",
        iter: "i",
        init: "tid",
        cond: `i < ${dim4}u`,
        step: "i += 256u",
        body: [
          { op: "LET", dst: "v", expr: "xIn[i]" },
          { op: "ASSIGN", lhs: "ss", rhs: "dot(v, v)", compound: "+=" },
        ],
      },
      { op: "ASSIGN", lhs: "smem[tid]", rhs: "ss" },
      { op: "BARRIER" },
      {
        op: "FOR",
        iter: "st",
        init: "128u",
        cond: "st > 0u",
        step: "st >>= 1u",
        body: [
          { op: "IF", cond: "tid < st", body: [{ op: "ASSIGN", lhs: "smem[tid]", rhs: "smem[tid + st]", compound: "+=" }] },
          { op: "BARRIER" },
        ],
      },
      { op: "LET", dst: "invRms", type: "f32", expr: `inverseSqrt(smem[0] / ${dim}.0 + ${eps})` },
      {
        op: "FOR",
        iter: "i",
        init: "tid",
        cond: `i < ${dim4}u`,
        step: "i += 256u",
        body: [{ op: "ASSIGN", lhs: "outY[i]", rhs: "xIn[i] * invRms * weight[i]" }],
      },
    ],
  });
}

export function compileMoeRouterGemvIR(
  dim: number,
  numExperts: number,
  opts?: KernelOptOptions,
): CompiledKernelIR {
  const dim4 = dim / 4;
  if (opts?.hasSubgroups) {
    // 16 lanes per expert (4 experts/WG at (16,4)) -> zero-barrier subgroupShuffleDown reduction!
    const wgsl = `
enable subgroups;

@group(0) @binding(0) var<storage, read_write> outLogits: array<f32>;
@group(0) @binding(1) var<storage, read> xVec: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> routerW: array<vec4<f32>>;

@compute @workgroup_size(16, 4)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let e: u32 = wg_id.x * 4u + lid.y;
  let lane: u32 = lid.x;
  var acc: f32 = 0.0;
  if (e < ${numExperts}u) {
    let base: u32 = e * ${dim4}u;
    for (var i: u32 = lane; i < ${dim4}u; i += 16u) {
      acc += dot(routerW[base + i], xVec[i]);
    }
  }
  acc += subgroupShuffleDown(acc, 8u);
  acc += subgroupShuffleDown(acc, 4u);
  acc += subgroupShuffleDown(acc, 2u);
  acc += subgroupShuffleDown(acc, 1u);
  if (lane == 0u && e < ${numExperts}u) {
    outLogits[e] = acc;
  }
}`;
    return wrapCustomIR(`MOE_ROUTER_${numExperts}`, [16, 4, 1], wgsl, ["VECTORIZE_VEC4", "SUBGROUP_REDUCE"], [
      `GEMV.vec4.subgroup16 routerW[${numExperts}, ${dim}] @ xVec (0 barriers, 0 smem)`,
    ]);
  }
  return compileKernelIR({
    name: `MOE_ROUTER_${numExperts}`,
    workgroupSize: [32, 4, 1],
    bindings: [
      { binding: 0, name: "outLogits", access: "read_write", elemType: "f32" },
      { binding: 1, name: "xVec", access: "read", elemType: "vec4<f32>" },
      { binding: 2, name: "routerW", access: "read", elemType: "vec4<f32>" },
    ],
    locals: [{ name: "smem", elemType: "f32", count: 128 }],
    appliedPasses: [],
    body: [
      { op: "LET", dst: "e", type: "u32", expr: "wg_id.x * 4u + lid.y" },
      { op: "LET", dst: "lane", type: "u32", expr: "lid.x" },
      { op: "VAR", dst: "acc", type: "f32", init: "0.0" },
      {
        op: "IF",
        cond: `e < ${numExperts}u`,
        body: [
          { op: "LET", dst: "base", type: "u32", expr: `e * ${dim4}u` },
          {
            op: "FOR",
            iter: "i",
            init: "lane",
            cond: `i < ${dim4}u`,
            step: "i += 32u",
            body: [{ op: "ASSIGN", lhs: "acc", rhs: "dot(routerW[base + i], xVec[i])", compound: "+=" }],
          },
        ],
      },
      { op: "LET", dst: "sIdx", type: "u32", expr: "lid.y * 32u + lane" },
      { op: "ASSIGN", lhs: "smem[sIdx]", rhs: "acc" },
      { op: "BARRIER" },
      { op: "WARP_REDUCE_SUM", smem: "smem", lane: "lane", sIdx: "sIdx", lanes: 32 },
      {
        op: "IF",
        cond: `lane == 0u && e < ${numExperts}u`,
        body: [
          { op: "LET", dst: "rowBase", type: "u32", expr: "lid.y * 32u" },
          { op: "ASSIGN", lhs: "outLogits[e]", rhs: "smem[rowBase] + smem[rowBase + 1u]" },
        ],
      },
    ],
  });
}

export function compileGqaDecodeIR(
  nHeads: number,
  nKvHeads: number,
  headDim: number,
  maxSeq: number,
  attnScale: number,
  packF16Kv = false,
  opts?: KernelOptOptions,
): CompiledKernelIR {
  const groupSize = nHeads / nKvHeads;
  const headDim4 = headDim / 4;
  if (opts?.hasSubgroups && packF16Kv && (256 % headDim4 === 0)) {
    const tStride = 256 / headDim4;
    const wgsl = `
enable subgroups;

@group(0) @binding(0) var<storage, read_write> outAttn: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> qBuf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> kCache: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> vCache: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> posBuf: array<u32>;

var<workgroup> qSmem: array<vec4<f32>, ${headDim4}>;
var<workgroup> scores: array<f32, 256>;
var<workgroup> vAccSmem: array<vec4<f32>, 256>;
var<workgroup> sgMaxPart: array<f32, 16>;
var<workgroup> sgSumPart: array<f32, 16>;

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(subgroup_invocation_id) sgLane: u32,
  @builtin(subgroup_size) sgSize: u32
) {
  let h: u32 = wg_id.x;
  let kvH: u32 = h / ${groupSize}u;
  let tid: u32 = lid.x;
  let sgId: u32 = tid / sgSize;
  let numSg: u32 = 256u / sgSize;
  let seqLen: u32 = posBuf[0] + 1u;
  let qBase4: u32 = h * ${headDim4}u;
  let kvBase4: u32 = kvH * ${maxSeq}u * ${headDim4}u;
  let dIdx: u32 = tid % ${headDim4}u;
  let tLane: u32 = tid / ${headDim4}u;

  if (tid < ${headDim4}u) { qSmem[tid] = qBuf[qBase4 + tid]; }
  workgroupBarrier();

  var runningMax: f32 = -1e30;
  var runningSum: f32 = 0.0;
  var acc: vec4<f32> = vec4<f32>(0.0);

  for (var tileBase: u32 = 0u; tileBase < seqLen; tileBase += 256u) {
    let t: u32 = tileBase + tid;
    let tileLen: u32 = min(256u, seqLen - tileBase);
    var sc: f32 = -1e30;
    if (t < seqLen) {
      let kOff4: u32 = kvBase4 + t * ${headDim4}u;
      var dotVal: f32 = 0.0;
      for (var d: u32 = 0u; d < ${headDim4}u; d++) {
        let kp = kCache[kOff4 + d];
        dotVal += dot(qSmem[d], vec4<f32>(unpack2x16float(kp.x), unpack2x16float(kp.y)));
      }
      sc = dotVal * ${attnScale};
    }

    let sgMax: f32 = subgroupMax(sc);
    if (sgLane == 0u) { sgMaxPart[sgId] = sgMax; }
    workgroupBarrier();
    var tileMax: f32 = -1e30;
    for (var s: u32 = 0u; s < numSg; s++) { tileMax = max(tileMax, sgMaxPart[s]); }

    let newMax: f32 = max(runningMax, tileMax);
    let alpha: f32 = exp(runningMax - newMax);
    let p: f32 = select(0.0, exp(sc - newMax), t < seqLen);
    scores[tid] = p;

    let sgSum: f32 = subgroupAdd(p);
    if (sgLane == 0u) { sgSumPart[sgId] = sgSum; }
    workgroupBarrier();
    var tileSum: f32 = 0.0;
    for (var s: u32 = 0u; s < numSg; s++) { tileSum += sgSumPart[s]; }

    runningSum = runningSum * alpha + tileSum;
    runningMax = newMax;

    acc = acc * alpha;
    for (var j: u32 = tLane; j < tileLen; j += ${tStride}u) {
      let vp = vCache[kvBase4 + (tileBase + j) * ${headDim4}u + dIdx];
      acc += scores[j] * vec4<f32>(unpack2x16float(vp.x), unpack2x16float(vp.y));
    }
    workgroupBarrier();
  }

  vAccSmem[tid] = acc;
  workgroupBarrier();
  if (tid < ${headDim4}u) {
    var total: vec4<f32> = vec4<f32>(0.0);
    for (var lane: u32 = 0u; lane < ${tStride}u; lane++) {
      total += vAccSmem[lane * ${headDim4}u + tid];
    }
    outAttn[qBase4 + tid] = total / runningSum;
  }
}`;
    return wrapCustomIR(
      "GQA_ATTN_DECODE",
      [256, 1, 1],
      wgsl,
      ["HOIST_SMEM_METADATA", "PACK_F16_KVCACHE", "SUBGROUP_REDUCE", "VECTORIZE_VEC4"],
      [`GQA.f16kv.flash256.subgroup heads=${nHeads}/${nKvHeads}, headDim=${headDim}, maxSeq=${maxSeq} (${tStride}x parallel V, O(1) smem)`],
    );
  }
  const kvElemType = packF16Kv ? ("vec2<u32>" as const) : ("vec4<f32>" as const);
  const passes: KPassName[] = packF16Kv
    ? ["HOIST_SMEM_METADATA", "PACK_F16_KVCACHE", "PARALLEL_TREE_REDUCE"]
    : ["HOIST_SMEM_METADATA", "PARALLEL_TREE_REDUCE"];
  return compileKernelIR({
    name: "GQA_ATTN_DECODE",
    workgroupSize: [64, 1, 1],
    bindings: [
      { binding: 0, name: "outAttn", access: "read_write", elemType: "vec4<f32>" },
      { binding: 1, name: "qBuf", access: "read", elemType: "vec4<f32>" },
      { binding: 2, name: "kCache", access: "read", elemType: kvElemType },
      { binding: 3, name: "vCache", access: "read", elemType: kvElemType },
      { binding: 4, name: "posBuf", access: "read", elemType: "u32" },
    ],
    locals: [
      { name: "qSmem", elemType: "vec4<f32>", count: headDim4 },
      { name: "scores", elemType: "f32", count: 64 },
      { name: "smem", elemType: "f32", count: 64 },
    ],
    appliedPasses: passes,
    body: [
      { op: "LET", dst: "h", type: "u32", expr: "wg_id.x" },
      { op: "LET", dst: "kvH", type: "u32", expr: `h / ${groupSize}u` },
      { op: "LET", dst: "tid", type: "u32", expr: "lid.x" },
      { op: "LET", dst: "seqLen", type: "u32", expr: "posBuf[0] + 1u" },
      { op: "LET", dst: "qBase4", type: "u32", expr: `h * ${headDim4}u` },
      { op: "LET", dst: "kvBase4", type: "u32", expr: `kvH * ${maxSeq}u * ${headDim4}u` },
      { op: "IF", cond: `tid < ${headDim4}u`, body: [{ op: "ASSIGN", lhs: "qSmem[tid]", rhs: "qBuf[qBase4 + tid]" }] },
      { op: "BARRIER" },
      { op: "VAR", dst: "runningMax", type: "f32", init: "-1e30" },
      { op: "VAR", dst: "runningSum", type: "f32", init: "0.0" },
      { op: "VAR", dst: "acc", type: "vec4<f32>", init: "vec4<f32>(0.0)" },
      {
        op: "FOR",
        iter: "tileBase",
        init: "0u",
        cond: "tileBase < seqLen",
        step: "tileBase += 64u",
        body: [
          { op: "LET", dst: "t", type: "u32", expr: "tileBase + tid" },
          { op: "LET", dst: "tileLen", type: "u32", expr: "min(64u, seqLen - tileBase)" },
          { op: "VAR", dst: "sc", type: "f32", init: "-1e30" },
          {
            op: "IF",
            cond: "t < seqLen",
            body: [
              { op: "LET", dst: "kOff4", type: "u32", expr: `kvBase4 + t * ${headDim4}u` },
              { op: "VAR", dst: "dotVal", type: "f32", init: "0.0" },
              {
                op: "FOR",
                iter: "d",
                init: "0u",
                cond: `d < ${headDim4}u`,
                step: "d++",
                body: packF16Kv
                  ? [
                      { op: "LET", dst: "kp", type: "vec2<u32>", expr: "kCache[kOff4 + d]" },
                      {
                        op: "ASSIGN",
                        lhs: "dotVal",
                        rhs: "dot(qSmem[d], vec4<f32>(unpack2x16float(kp.x), unpack2x16float(kp.y)))",
                        compound: "+=",
                      },
                    ]
                  : [{ op: "ASSIGN", lhs: "dotVal", rhs: "dot(qSmem[d], kCache[kOff4 + d])", compound: "+=" }],
              },
              { op: "ASSIGN", lhs: "sc", rhs: `dotVal * ${attnScale}` },
            ],
          },
          { op: "ASSIGN", lhs: "smem[tid]", rhs: "sc" },
          { op: "BARRIER" },
          {
            op: "FOR",
            iter: "st",
            init: "32u",
            cond: "st > 0u",
            step: "st >>= 1u",
            body: [
              { op: "IF", cond: "tid < st", body: [{ op: "ASSIGN", lhs: "smem[tid]", rhs: "max(smem[tid], smem[tid + st])" }] },
              { op: "BARRIER" },
            ],
          },
          { op: "LET", dst: "newMax", type: "f32", expr: "max(runningMax, smem[0])" },
          { op: "LET", dst: "alpha", type: "f32", expr: "exp(runningMax - newMax)" },
          { op: "LET", dst: "p", type: "f32", expr: "select(0.0, exp(sc - newMax), t < seqLen)" },
          { op: "ASSIGN", lhs: "scores[tid]", rhs: "p" },
          { op: "ASSIGN", lhs: "smem[tid]", rhs: "p" },
          { op: "BARRIER" },
          {
            op: "FOR",
            iter: "st",
            init: "32u",
            cond: "st > 0u",
            step: "st >>= 1u",
            body: [
              { op: "IF", cond: "tid < st", body: [{ op: "ASSIGN", lhs: "smem[tid]", rhs: "smem[tid + st]", compound: "+=" }] },
              { op: "BARRIER" },
            ],
          },
          { op: "ASSIGN", lhs: "runningSum", rhs: "runningSum * alpha + smem[0]" },
          { op: "ASSIGN", lhs: "runningMax", rhs: "newMax" },
          {
            op: "IF",
            cond: `tid < ${headDim4}u`,
            body: [
              { op: "ASSIGN", lhs: "acc", rhs: "acc * alpha" },
              {
                op: "FOR",
                iter: "j",
                init: "0u",
                cond: "j < tileLen",
                step: "j++",
                body: packF16Kv
                  ? [
                      { op: "LET", dst: "vp", type: "vec2<u32>", expr: `vCache[kvBase4 + (tileBase + j) * ${headDim4}u + tid]` },
                      {
                        op: "ASSIGN",
                        lhs: "acc",
                        rhs: "scores[j] * vec4<f32>(unpack2x16float(vp.x), unpack2x16float(vp.y))",
                        compound: "+=",
                      },
                    ]
                  : [{ op: "ASSIGN", lhs: "acc", rhs: `scores[j] * vCache[kvBase4 + (tileBase + j) * ${headDim4}u + tid]`, compound: "+=" }],
              },
            ],
          },
          { op: "BARRIER" },
        ],
      },
      {
        op: "IF",
        cond: `tid < ${headDim4}u`,
        body: [{ op: "ASSIGN", lhs: "outAttn[qBase4 + tid]", rhs: "acc / runningSum" }],
      },
    ],
  });
}

export function compileArgmaxIR(vocabSize: number): CompiledKernelIR {
  return compileKernelIR({
    name: "GPU_ARGMAX",
    workgroupSize: [256, 1, 1],
    bindings: [
      { binding: 0, name: "outToken", access: "read_write", elemType: "u32" },
      { binding: 1, name: "logits", access: "read", elemType: "f32" },
    ],
    locals: [
      { name: "bestVals", elemType: "f32", count: 256 },
      { name: "bestIdxs", elemType: "u32", count: 256 },
    ],
    appliedPasses: ["PARALLEL_TREE_REDUCE"],
    body: [
      { op: "LET", dst: "tid", type: "u32", expr: "lid.x" },
      { op: "VAR", dst: "bv", type: "f32", init: "-1e30" },
      { op: "VAR", dst: "bi", type: "u32", init: "0u" },
      {
        op: "FOR",
        iter: "i",
        init: "tid",
        cond: `i < ${vocabSize}u`,
        step: "i += 256u",
        body: [
          { op: "LET", dst: "v", type: "f32", expr: "logits[i]" },
          {
            op: "IF",
            cond: "v > bv",
            body: [
              { op: "ASSIGN", lhs: "bv", rhs: "v" },
              { op: "ASSIGN", lhs: "bi", rhs: "i" },
            ],
          },
        ],
      },
      { op: "ASSIGN", lhs: "bestVals[tid]", rhs: "bv" },
      { op: "ASSIGN", lhs: "bestIdxs[tid]", rhs: "bi" },
      { op: "BARRIER" },
      {
        op: "FOR",
        iter: "st",
        init: "128u",
        cond: "st > 0u",
        step: "st >>= 1u",
        body: [
          {
            op: "IF",
            cond: "tid < st && bestVals[tid + st] > bestVals[tid]",
            body: [
              { op: "ASSIGN", lhs: "bestVals[tid]", rhs: "bestVals[tid + st]" },
              { op: "ASSIGN", lhs: "bestIdxs[tid]", rhs: "bestIdxs[tid + st]" },
            ],
          },
          { op: "BARRIER" },
        ],
      },
      { op: "IF", cond: "tid == 0u", body: [{ op: "ASSIGN", lhs: "outToken[0]", rhs: "bestIdxs[0]" }] },
    ],
  });
}

export function wrapCustomIR(
  name: string,
  wgSize: [number, number, number],
  wgsl: string,
  passes: readonly KPassName[],
  summaryLines: readonly string[],
): CompiledKernelIR {
  const ir: KernelIR = {
    name,
    workgroupSize: wgSize,
    bindings: [],
    locals: [],
    body: summaryLines.map((text) => ({ op: "COMMENT" as const, text })),
    appliedPasses: passes,
  };
  const header = [
    `; KERNEL_IR: ${name}`,
    `; WORKGROUP: [${wgSize.join(", ")}]`,
    `; OPT_PASSES: ${passes.length > 0 ? passes.join(" -> ") : "NONE"}`,
    "",
    `KERNEL @${name}() {`,
    ...summaryLines.map((l) => `  ${l}`),
    `}`,
  ].join("\n");
  return { rawIR: ir, optimizedIR: ir, wgsl, irText: header, passes };
}

const Q4_DOT_SNIPPET = `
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

  let x0 = xVec[xBase + 0u];
  let x1 = xVec[xBase + 1u];
  let x2 = xVec[xBase + 2u];
  let x3 = xVec[xBase + 3u];
  let x4 = xVec[xBase + 4u];
  let x5 = xVec[xBase + 5u];
  let x6 = xVec[xBase + 6u];
  let x7 = xVec[xBase + 7u];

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
  let xSum = xs.x + xs.y + xs.z + xs.w;

  return d * acc + m * xSum;
}

fn dotQ4Block2(
  q0: vec4<u32>, d0: f32, m0: f32,
  q1: vec4<u32>, d1: f32, m1: f32,
  xBase: u32
) -> vec2<f32> {
  let x0 = xVec[xBase + 0u];
  let x1 = xVec[xBase + 1u];
  let x2 = xVec[xBase + 2u];
  let x3 = xVec[xBase + 3u];
  let x4 = xVec[xBase + 4u];
  let x5 = xVec[xBase + 5u];
  let x6 = xVec[xBase + 6u];
  let x7 = xVec[xBase + 7u];
  let xs = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
  let xSum = xs.x + xs.y + xs.z + xs.w;
  let m15 = vec4<u32>(15u);

  let a0 = vec4<f32>(q0 & m15);
  let a1 = vec4<f32>((q0 >> vec4<u32>(8u)) & m15);
  let a2 = vec4<f32>((q0 >> vec4<u32>(16u)) & m15);
  let a3 = vec4<f32>((q0 >> vec4<u32>(24u)) & m15);
  let a4 = vec4<f32>((q0 >> vec4<u32>(4u)) & m15);
  let a5 = vec4<f32>((q0 >> vec4<u32>(12u)) & m15);
  let a6 = vec4<f32>((q0 >> vec4<u32>(20u)) & m15);
  let a7 = vec4<f32>((q0 >> vec4<u32>(28u)) & m15);

  let acc0 =
    (a0.x * x0.x + a1.x * x0.y + a2.x * x0.z + a3.x * x0.w) +
    (a0.y * x1.x + a1.y * x1.y + a2.y * x1.z + a3.y * x1.w) +
    (a0.z * x2.x + a1.z * x2.y + a2.z * x2.z + a3.z * x2.w) +
    (a0.w * x3.x + a1.w * x3.y + a2.w * x3.z + a3.w * x3.w) +
    (a4.x * x4.x + a5.x * x4.y + a6.x * x4.z + a7.x * x4.w) +
    (a4.y * x5.x + a5.y * x5.y + a6.y * x5.z + a7.y * x5.w) +
    (a4.z * x6.x + a5.z * x6.y + a6.z * x6.z + a7.z * x6.w) +
    (a4.w * x7.x + a5.w * x7.y + a6.w * x7.z + a7.w * x7.w);

  let b0 = vec4<f32>(q1 & m15);
  let b1 = vec4<f32>((q1 >> vec4<u32>(8u)) & m15);
  let b2 = vec4<f32>((q1 >> vec4<u32>(16u)) & m15);
  let b3 = vec4<f32>((q1 >> vec4<u32>(24u)) & m15);
  let b4 = vec4<f32>((q1 >> vec4<u32>(4u)) & m15);
  let b5 = vec4<f32>((q1 >> vec4<u32>(12u)) & m15);
  let b6 = vec4<f32>((q1 >> vec4<u32>(20u)) & m15);
  let b7 = vec4<f32>((q1 >> vec4<u32>(28u)) & m15);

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
  let x0 = xVec[xBase + 0u];
  let x1 = xVec[xBase + 1u];
  let x2 = xVec[xBase + 2u];
  let x3 = xVec[xBase + 3u];
  let x4 = xVec[xBase + 4u];
  let x5 = xVec[xBase + 5u];
  let x6 = xVec[xBase + 6u];
  let x7 = xVec[xBase + 7u];
  let xs = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
  let xSum = xs.x + xs.y + xs.z + xs.w;
  let m15 = vec4<u32>(15u);

  let glo0 = vec4<f32>(qg & m15);
  let glo1 = vec4<f32>((qg >> vec4<u32>(8u)) & m15);
  let glo2 = vec4<f32>((qg >> vec4<u32>(16u)) & m15);
  let glo3 = vec4<f32>((qg >> vec4<u32>(24u)) & m15);
  let ghi0 = vec4<f32>((qg >> vec4<u32>(4u)) & m15);
  let ghi1 = vec4<f32>((qg >> vec4<u32>(12u)) & m15);
  let ghi2 = vec4<f32>((qg >> vec4<u32>(20u)) & m15);
  let ghi3 = vec4<f32>((qg >> vec4<u32>(28u)) & m15);

  let accG =
    (glo0.x * x0.x + glo1.x * x0.y + glo2.x * x0.z + glo3.x * x0.w) +
    (glo0.y * x1.x + glo1.y * x1.y + glo2.y * x1.z + glo3.y * x1.w) +
    (glo0.z * x2.x + glo1.z * x2.y + glo2.z * x2.z + glo3.z * x2.w) +
    (glo0.w * x3.x + glo1.w * x3.y + glo2.w * x3.z + glo3.w * x3.w) +
    (ghi0.x * x4.x + ghi1.x * x4.y + ghi2.x * x4.z + ghi3.x * x4.w) +
    (ghi0.y * x5.x + ghi1.y * x5.y + ghi2.y * x5.z + ghi3.y * x5.w) +
    (ghi0.z * x6.x + ghi1.z * x6.y + ghi2.z * x6.z + ghi3.z * x6.w) +
    (ghi0.w * x7.x + ghi1.w * x7.y + ghi2.w * x7.z + ghi3.w * x7.w);

  let ulo0 = vec4<f32>(qu & m15);
  let ulo1 = vec4<f32>((qu >> vec4<u32>(8u)) & m15);
  let ulo2 = vec4<f32>((qu >> vec4<u32>(16u)) & m15);
  let ulo3 = vec4<f32>((qu >> vec4<u32>(24u)) & m15);
  let uhi0 = vec4<f32>((qu >> vec4<u32>(4u)) & m15);
  let uhi1 = vec4<f32>((qu >> vec4<u32>(12u)) & m15);
  let uhi2 = vec4<f32>((qu >> vec4<u32>(20u)) & m15);
  let uhi3 = vec4<f32>((qu >> vec4<u32>(28u)) & m15);

  let accU =
    (ulo0.x * x0.x + ulo1.x * x0.y + ulo2.x * x0.z + ulo3.x * x0.w) +
    (ulo0.y * x1.x + ulo1.y * x1.y + ulo2.y * x1.z + ulo3.y * x1.w) +
    (ulo0.z * x2.x + ulo1.z * x2.y + ulo2.z * x2.z + ulo3.z * x2.w) +
    (ulo0.w * x3.x + ulo1.w * x3.y + ulo2.w * x3.z + ulo3.w * x3.w) +
    (uhi0.x * x4.x + uhi1.x * x4.y + uhi2.x * x4.z + uhi3.x * x4.w) +
    (uhi0.y * x5.x + uhi1.y * x5.y + uhi2.y * x5.z + uhi3.y * x5.w) +
    (uhi0.z * x6.x + uhi1.z * x6.y + uhi2.z * x6.z + uhi3.z * x6.w) +
    (uhi0.w * x7.x + uhi1.w * x7.y + uhi2.w * x7.z + uhi3.w * x7.w);

  return vec2<f32>(dg * (accG - 8.0 * xSum), du * (accU - 8.0 * xSum));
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
    ? `@group(0) @binding(4) var<storage, read> mins: array<u32>;`
    : ``;
  const minExpr0 = isQ4_1 ? `unpackF16At(mins[blk0 >> 1u], blk0)` : `(-8.0 * d0)`;
  const minExpr1 = isQ4_1 ? `unpackF16At(mins[blk1 >> 1u], blk1)` : `(-8.0 * d1)`;
  const writeExpr0 =
    addResidualScale !== 0.0
      ? `outY[row0] += (smem0[rowBase] + smem0[rowBase + 1u]) * ${addResidualScale};`
      : outScale === 1.0
        ? `outY[row0] = smem0[rowBase] + smem0[rowBase + 1u];`
        : `outY[row0] = (smem0[rowBase] + smem0[rowBase + 1u]) * ${outScale};`;
  const writeExpr1 =
    addResidualScale !== 0.0
      ? `outY[row1] += (smem1[rowBase] + smem1[rowBase + 1u]) * ${addResidualScale};`
      : outScale === 1.0
        ? `outY[row1] = smem1[rowBase] + smem1[rowBase + 1u];`
        : `outY[row1] = (smem1[rowBase] + smem1[rowBase + 1u]) * ${outScale};`;

  return `
@group(0) @binding(0) var<storage, read_write> outY: array<f32>;
@group(0) @binding(1) var<storage, read> xVec: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> quants: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> scales: array<u32>;
${minBinding}

var<workgroup> smem0: array<f32, 64>;
var<workgroup> smem1: array<f32, 64>;
${Q4_DOT_SNIPPET}

@compute @workgroup_size(16, 4)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let wgFlat: u32 = wg_id.y * 4096u + wg_id.x;
  let row0: u32 = wgFlat * 8u + lid.y * 2u;
  let row1: u32 = row0 + 1u;
  let lane: u32 = lid.x;

  var sum0: f32 = 0.0;
  var sum1: f32 = 0.0;
  if (row1 < ${outDim}u) {
    let base0: u32 = row0 * ${numBlocks}u;
    let base1: u32 = row1 * ${numBlocks}u;
    for (var b: u32 = lane; b < ${numBlocks}u; b += 16u) {
      let blk0: u32 = base0 + b;
      let blk1: u32 = base1 + b;
      let d0: f32 = unpackF16At(scales[blk0 >> 1u], blk0);
      let d1: f32 = unpackF16At(scales[blk1 >> 1u], blk1);
      let pair = dotQ4Block2(quants[blk0], d0, ${minExpr0}, quants[blk1], d1, ${minExpr1}, b * 8u);
      sum0 += pair.x;
      sum1 += pair.y;
    }
  } else if (row0 < ${outDim}u) {
    let base0: u32 = row0 * ${numBlocks}u;
    for (var b: u32 = lane; b < ${numBlocks}u; b += 16u) {
      let blk0: u32 = base0 + b;
      let d0: f32 = unpackF16At(scales[blk0 >> 1u], blk0);
      sum0 += dotQ4Block(quants[blk0], d0, ${minExpr0}, b * 8u);
    }
  }

  let sIdx: u32 = lid.y * 16u + lane;
  smem0[sIdx] = sum0;
  smem1[sIdx] = sum1;
  workgroupBarrier();

  if (lane < 8u) { smem0[sIdx] += smem0[sIdx + 8u]; smem1[sIdx] += smem1[sIdx + 8u]; }
  workgroupBarrier();
  if (lane < 4u) { smem0[sIdx] += smem0[sIdx + 4u]; smem1[sIdx] += smem1[sIdx + 4u]; }
  workgroupBarrier();
  if (lane < 2u) { smem0[sIdx] += smem0[sIdx + 2u]; smem1[sIdx] += smem1[sIdx + 2u]; }
  workgroupBarrier();
  if (lane == 0u) {
    let rowBase: u32 = lid.y * 16u;
    if (row0 < ${outDim}u) { ${writeExpr0} }
    if (row1 < ${outDim}u) { ${writeExpr1} }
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
@group(0) @binding(3) var<storage, read> gScales: array<u32>;
@group(0) @binding(4) var<storage, read> uQuants: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> uScales: array<u32>;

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
      let dg: f32 = unpackF16At(gScales[blkIdx >> 1u], blkIdx);
      let du: f32 = unpackF16At(uScales[blkIdx >> 1u], blkIdx);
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
    let silu: f32 = select(0.0, g / (1.0 + exp(-max(g, -40.0))), g > -40.0);
    outY[row] = silu * u;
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
@group(0) @binding(3) var<storage, read> gScales: array<u32>;
@group(0) @binding(4) var<storage, read> uQuants: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> uScales: array<u32>;
@group(0) @binding(6) var<storage, read> expertIds: array<u32>;

var<workgroup> smemG: array<f32, 64>;
var<workgroup> smemU: array<f32, 64>;
${Q4_DOT_SNIPPET}

@compute @workgroup_size(8, 8)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let row: u32 = wg_id.x * 8u + lid.y;
  let eSlot: u32 = wg_id.y;
  let lane: u32 = lid.x;

  var sumG: f32 = 0.0;
  var sumU: f32 = 0.0;
  if (row < ${outDim}u) {
    let eId: u32 = expertIds[eSlot];
    let rowBlkBase: u32 = eId * ${blocksPerExpert}u + row * ${numBlocks}u;
    for (var b: u32 = lane; b < ${numBlocks}u; b += 8u) {
      let blkIdx: u32 = rowBlkBase + b;
      let dg: f32 = unpackF16At(gScales[blkIdx >> 1u], blkIdx);
      let du: f32 = unpackF16At(uScales[blkIdx >> 1u], blkIdx);
      let pair = dotQ4BlockPair(gQuants[blkIdx], dg, uQuants[blkIdx], du, b * 8u);
      sumG += pair.x;
      sumU += pair.y;
    }
  }

  let sIdx: u32 = lid.y * 8u + lane;
  smemG[sIdx] = sumG;
  smemU[sIdx] = sumU;
  workgroupBarrier();

  if (lane < 4u) { smemG[sIdx] += smemG[sIdx + 4u]; smemU[sIdx] += smemU[sIdx + 4u]; }
  workgroupBarrier();
  if (lane < 2u) { smemG[sIdx] += smemG[sIdx + 2u]; smemU[sIdx] += smemU[sIdx + 2u]; }
  workgroupBarrier();
  if (lane == 0u && row < ${outDim}u) {
    let rowBase: u32 = lid.y * 8u;
    let g: f32 = smemG[rowBase] + smemG[rowBase + 1u];
    let u: f32 = smemU[rowBase] + smemU[rowBase + 1u];
    let silu: f32 = select(0.0, g / (1.0 + exp(-max(g, -40.0))), g > -40.0);
    outY[eSlot * ${outDim}u + row] = silu * u;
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
    ? `@group(0) @binding(5) var<storage, read> mins: array<u32>;`
    : ``;
  const minExpr = isQ4_1 ? `unpackF16At(mins[blkIdx >> 1u], blkIdx)` : `(-8.0 * d)`;

  return `
@group(0) @binding(0) var<storage, read_write> outY: array<f32>;
@group(0) @binding(1) var<storage, read> xVec: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> quants: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> scales: array<u32>;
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
      let d: f32 = unpackF16At(scales[blkIdx >> 1u], blkIdx);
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
  const blocksPerExpert = outDim * numBlocks;
  const xVecStride = inDim / 4;
  const minBinding = isQ4_1
    ? `@group(0) @binding(6) var<storage, read> mins: array<u32>;`
    : ``;
  const minExpr0 = isQ4_1 ? `unpackF16At(mins[blk0 >> 1u], blk0)` : `(-8.0 * d0)`;
  const minExpr1 = isQ4_1 ? `unpackF16At(mins[blk1 >> 1u], blk1)` : `(-8.0 * d1)`;
  const writeExpr0 =
    addResidualScale !== 0.0
      ? `outY[row0] += (smem0[rowBase] + smem0[rowBase + 1u]) * ${addResidualScale};`
      : `outY[row0] = smem0[rowBase] + smem0[rowBase + 1u];`;
  const writeExpr1 =
    addResidualScale !== 0.0
      ? `outY[row1] += (smem1[rowBase] + smem1[rowBase + 1u]) * ${addResidualScale};`
      : `outY[row1] = smem1[rowBase] + smem1[rowBase + 1u];`;

  return `
@group(0) @binding(0) var<storage, read_write> outY: array<f32>;
@group(0) @binding(1) var<storage, read> xVec: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> quants: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> scales: array<u32>;
@group(0) @binding(4) var<storage, read> expertIds: array<u32>;
@group(0) @binding(5) var<storage, read> expertWeights: array<f32>;
${minBinding}

var<workgroup> smem0: array<f32, 64>;
var<workgroup> smem1: array<f32, 64>;
var<workgroup> eIdsSmem: array<u32, ${topK}>;
var<workgroup> eWtsSmem: array<f32, ${topK}>;
${Q4_DOT_SNIPPET}

@compute @workgroup_size(16, 4)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let flatTid: u32 = lid.y * 16u + lid.x;
  if (flatTid < ${topK}u) {
    eIdsSmem[flatTid] = expertIds[flatTid];
    eWtsSmem[flatTid] = expertWeights[flatTid];
  }
  workgroupBarrier();

  let row0: u32 = wg_id.x * 8u + lid.y * 2u;
  let row1: u32 = row0 + 1u;
  let lane: u32 = lid.x;

  var sum0: f32 = 0.0;
  var sum1: f32 = 0.0;
  if (row1 < ${outDim}u) {
    for (var eSlot: u32 = 0u; eSlot < ${topK}u; eSlot++) {
      let eId: u32 = eIdsSmem[eSlot];
      let eW: f32 = eWtsSmem[eSlot];
      let eBase: u32 = eId * ${blocksPerExpert}u;
      let base0: u32 = eBase + row0 * ${numBlocks}u;
      let base1: u32 = eBase + row1 * ${numBlocks}u;
      let xSlotBase: u32 = eSlot * ${xVecStride}u;
      var eSum0: f32 = 0.0;
      var eSum1: f32 = 0.0;
      for (var b: u32 = lane; b < ${numBlocks}u; b += 16u) {
        let blk0: u32 = base0 + b;
        let blk1: u32 = base1 + b;
        let d0: f32 = unpackF16At(scales[blk0 >> 1u], blk0);
        let d1: f32 = unpackF16At(scales[blk1 >> 1u], blk1);
        let pair = dotQ4Block2(quants[blk0], d0, ${minExpr0}, quants[blk1], d1, ${minExpr1}, xSlotBase + b * 8u);
        eSum0 += pair.x;
        eSum1 += pair.y;
      }
      sum0 += eW * eSum0;
      sum1 += eW * eSum1;
    }
  } else if (row0 < ${outDim}u) {
    for (var eSlot: u32 = 0u; eSlot < ${topK}u; eSlot++) {
      let eId: u32 = eIdsSmem[eSlot];
      let eW: f32 = eWtsSmem[eSlot];
      let base0: u32 = eId * ${blocksPerExpert}u + row0 * ${numBlocks}u;
      let xSlotBase: u32 = eSlot * ${xVecStride}u;
      var eSum0: f32 = 0.0;
      for (var b: u32 = lane; b < ${numBlocks}u; b += 16u) {
        let blk0: u32 = base0 + b;
        let d0: f32 = unpackF16At(scales[blk0 >> 1u], blk0);
        eSum0 += dotQ4Block(quants[blk0], d0, ${minExpr0}, xSlotBase + b * 8u);
      }
      sum0 += eW * eSum0;
    }
  }

  let sIdx: u32 = lid.y * 16u + lane;
  smem0[sIdx] = sum0;
  smem1[sIdx] = sum1;
  workgroupBarrier();

  if (lane < 8u) { smem0[sIdx] += smem0[sIdx + 8u]; smem1[sIdx] += smem1[sIdx + 8u]; }
  workgroupBarrier();
  if (lane < 4u) { smem0[sIdx] += smem0[sIdx + 4u]; smem1[sIdx] += smem1[sIdx + 4u]; }
  workgroupBarrier();
  if (lane < 2u) { smem0[sIdx] += smem0[sIdx + 2u]; smem1[sIdx] += smem1[sIdx + 2u]; }
  workgroupBarrier();
  if (lane == 0u) {
    let rowBase: u32 = lid.y * 16u;
    if (row0 < ${outDim}u) { ${writeExpr0} }
    if (row1 < ${outDim}u) { ${writeExpr1} }
  }
}`;
}

/**
 * Full-vector Q and K RMSNorm in-place on packed `qkvBuf` (used by OLMoE where q_norm/k_norm have shape [dim]).
 * Dispatch: [2, 1, 1], @workgroup_size(256) — wg 0 normalizes Q [0..qDim), wg 1 normalizes K [qDim..qDim+kvDim).
 */
export function buildFullQkRmsNormWGSL(qDim: number, kvDim: number, eps: number): string {
  const qDim4 = qDim / 4;
  const kvDim4 = kvDim / 4;
  return `
@group(0) @binding(0) var<storage, read_write> qkvBuf: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> qNormW: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> kNormW: array<vec4<f32>>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let isQ: bool = wg_id.x == 0u;
  let tid: u32 = lid.x;
  let base4: u32 = select(${qDim4}u, 0u, isQ);
  let len4: u32 = select(${kvDim4}u, ${qDim4}u, isQ);
  let lenF: f32 = select(${kvDim}.0, ${qDim}.0, isQ);

  var ss: f32 = 0.0;
  for (var i: u32 = tid; i < len4; i += 256u) {
    let v = qkvBuf[base4 + i];
    ss += dot(v, v);
  }
  smem[tid] = ss;
  workgroupBarrier();
  for (var st: u32 = 128u; st > 0u; st >>= 1u) {
    if (tid < st) { smem[tid] += smem[tid + st]; }
    workgroupBarrier();
  }
  let invRms: f32 = inverseSqrt(smem[0] / lenF + ${eps});
  for (var i: u32 = tid; i < len4; i += 256u) {
    let w = select(kNormW[i], qNormW[i], isQ);
    qkvBuf[base4 + i] = qkvBuf[base4 + i] * invRms * w;
  }
}`;
}

/** Single-workgroup vectorized vec4<f32> RMSNorm: out[i] = x[i] * rsqrt(mean(x^2) + eps) * w[i]. */
export function buildRmsNormWGSL(dim: number, eps: number): string {
  const dim4 = dim / 4;
  return `
@group(0) @binding(0) var<storage, read_write> outY: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> xIn: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> weight: array<vec4<f32>>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid: u32 = lid.x;
  var ss: f32 = 0.0;
  for (var i: u32 = tid; i < ${dim4}u; i += 256u) {
    let v = xIn[i];
    ss += dot(v, v);
  }
  smem[tid] = ss;
  workgroupBarrier();
  for (var st: u32 = 128u; st > 0u; st >>= 1u) {
    if (tid < st) { smem[tid] += smem[tid + st]; }
    workgroupBarrier();
  }
  let invRms: f32 = inverseSqrt(smem[0] / ${dim}.0 + ${eps});
  for (var i: u32 = tid; i < ${dim4}u; i += 256u) {
    outY[i] = xIn[i] * invRms * weight[i];
  }
}`;
}

/**
 * Fused optional per-head QK-RMSNorm + RoPE + KV-cache write!
 * Reads packed `qkvBuf` layout: [Q (nHeads*headDim) | K (nKvHeads*headDim) | V (nKvHeads*headDim)]
 * (also supports separate qBuf/kBuf/vBuf via `packedQkv = false` for unit tests).
 * Dispatch: [nHeads + nKvHeads, 1, 1] with @workgroup_size(headDim)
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
  packedQkv = false,
  packF16Kv = false,
): string {
  const half = headDim / 2;
  const qDim = nHeads * headDim;
  const kvDim = nKvHeads * headDim;

  const normBindings = hasQkNorm
    ? packedQkv
      ? `@group(0) @binding(4) var<storage, read> qNormW: array<f32>;
@group(0) @binding(5) var<storage, read> kNormW: array<f32>;`
      : `@group(0) @binding(6) var<storage, read> qNormW: array<f32>;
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

  if (packedQkv) {
    if (packF16Kv) {
      return `
@group(0) @binding(0) var<storage, read_write> qkvBuf: array<f32>;
@group(0) @binding(1) var<storage, read_write> kCache: array<u32>;
@group(0) @binding(2) var<storage, read_write> vCache: array<u32>;
@group(0) @binding(3) var<storage, read> posBuf: array<u32>;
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

  var v: f32 = qkvBuf[headIdx * ${headDim}u + d];
  ${qNormBlock}
  ${ropeBlock}

  workgroupBarrier();
  if (isQ) {
    qkvBuf[headIdx * ${headDim}u + d] = rotVal;
  } else {
    smem[d] = rotVal;
    workgroupBarrier();
    if ((d & 1u) == 0u) {
      let kvH: u32 = headIdx - ${nHeads}u;
      let cacheOff: u32 = (kvH * ${maxSeq}u + pos) * ${half}u + (d >> 1u);
      kCache[cacheOff] = pack2x16float(vec2<f32>(smem[d], smem[d + 1u]));
      let vOff: u32 = ${qDim + kvDim}u + kvH * ${headDim}u + d;
      vCache[cacheOff] = pack2x16float(vec2<f32>(qkvBuf[vOff], qkvBuf[vOff + 1u]));
    }
  }
}`;
    }
    return `
@group(0) @binding(0) var<storage, read_write> qkvBuf: array<f32>;
@group(0) @binding(1) var<storage, read_write> kCache: array<f32>;
@group(0) @binding(2) var<storage, read_write> vCache: array<f32>;
@group(0) @binding(3) var<storage, read> posBuf: array<u32>;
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

  var v: f32 = qkvBuf[headIdx * ${headDim}u + d];
  ${qNormBlock}
  ${ropeBlock}

  if (isQ) {
    qkvBuf[headIdx * ${headDim}u + d] = rotVal;
  } else {
    let kvH: u32 = headIdx - ${nHeads}u;
    let cacheOff: u32 = (kvH * ${maxSeq}u + pos) * ${headDim}u + d;
    kCache[cacheOff] = rotVal;
    vCache[cacheOff] = qkvBuf[${qDim + kvDim}u + kvH * ${headDim}u + d];
  }
}`;
  }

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
 * Vectorized `vec4<f32>` M=1 Grouped-Query Attention (GQA) decode over static KV-cache.
 * Caches Q head in workgroup shared memory once and uses vec4<f32> dot products + vec4 V accumulation!
 * Dispatch: [nHeads, 1, 1], @workgroup_size(64)
 */
export function buildGqaDecodeWGSL(
  nHeads: number,
  nKvHeads: number,
  headDim: number,
  maxSeq: number,
  attnScale: number,
): string {
  const groupSize = nHeads / nKvHeads;
  const headDim4 = headDim / 4;
  return `
@group(0) @binding(0) var<storage, read_write> outAttn: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> qBuf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> kCache: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> vCache: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> posBuf: array<u32>;

var<workgroup> qSmem: array<vec4<f32>, ${headDim4}>;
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
  let qBase4: u32 = h * ${headDim4}u;
  let kvBase4: u32 = kvH * ${maxSeq}u * ${headDim4}u;

  // 0. Cache Q head in shared memory once (zero repeated global Q loads!)
  if (tid < ${headDim4}u) {
    qSmem[tid] = qBuf[qBase4 + tid];
  }
  workgroupBarrier();

  // 1. Vectorized vec4<f32> Q @ K^T * attnScale + local max
  var localMax: f32 = -1e30;
  for (var t: u32 = tid; t < seqLen; t += 64u) {
    let kOff4: u32 = kvBase4 + t * ${headDim4}u;
    var dotVal: f32 = 0.0;
    for (var d: u32 = 0u; d < ${headDim4}u; d++) {
      dotVal += dot(qSmem[d], kCache[kOff4 + d]);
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

  // 3. Vectorized vec4<f32> weighted V sum
  if (tid < ${headDim4}u) {
    var acc: vec4<f32> = vec4<f32>(0.0);
    for (var t: u32 = 0u; t < seqLen; t++) {
      acc += (scores[t] * invSum) * vCache[kvBase4 + t * ${headDim4}u + tid];
    }
    outAttn[qBase4 + tid] = acc;
  }
}`;
}

/**
 * Coalesced multi-workgroup F32 GEMV for MoE Router logits:
 *   logits[e] = routerW[e, :] @ xIn[:]
 * Uses vec4<f32> coalesced loads across 32 lanes per expert (4 experts/WG) to saturate GPU cores!
 * Dispatch: [ceil(numExperts / 4), 1, 1], @workgroup_size(32, 4)
 */
export function buildMoeRouterGemvWGSL(dim: number, numExperts: number): string {
  const dim4 = dim / 4;
  return `
@group(0) @binding(0) var<storage, read_write> outLogits: array<f32>;
@group(0) @binding(1) var<storage, read> xVec: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> routerW: array<vec4<f32>>;

var<workgroup> smem: array<f32, 128>;

@compute @workgroup_size(32, 4)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let e: u32 = wg_id.x * 4u + lid.y;
  let lane: u32 = lid.x;
  var acc: f32 = 0.0;
  if (e < ${numExperts}u) {
    let base: u32 = e * ${dim4}u;
    for (var i: u32 = lane; i < ${dim4}u; i += 32u) {
      acc += dot(routerW[base + i], xVec[i]);
    }
  }
  let sIdx: u32 = lid.y * 32u + lane;
  smem[sIdx] = acc;
  workgroupBarrier();
  if (lane < 16u) { smem[sIdx] += smem[sIdx + 16u]; }
  workgroupBarrier();
  if (lane < 8u) { smem[sIdx] += smem[sIdx + 8u]; }
  workgroupBarrier();
  if (lane < 4u) { smem[sIdx] += smem[sIdx + 4u]; }
  workgroupBarrier();
  if (lane < 2u) { smem[sIdx] += smem[sIdx + 2u]; }
  workgroupBarrier();
  if (lane == 0u && e < ${numExperts}u) {
    let rowBase: u32 = lid.y * 32u;
    outLogits[e] = smem[rowBase] + smem[rowBase + 1u];
  }
}`;
}

/**
 * Parallel 1-workgroup Softmax + Parallel Top-K + Renormalize over routerLogits[numExperts].
 * Uses parallel tree argmax (log2(numExperts) steps per k) instead of serial scan!
 * Dispatch: [1, 1, 1], @workgroup_size(wgSize)
 */
export function buildMoeTopKSoftmaxWGSL(
  numExperts: number,
  topK: number,
  renormTopK = true,
): string {
  const wgSize = Math.min(256, Math.max(32, numExperts));
  const writeWeightsBlock = renormTopK
    ? `  if (tid == 0u) {
    var topSum: f32 = 0.0;
    for (var k: u32 = 0u; k < ${topK}u; k++) { topSum += topW[k]; }
    let invTop: f32 = 1.0 / max(topSum, 1e-8);
    for (var k: u32 = 0u; k < ${topK}u; k++) { outWeights[k] = topW[k] * invTop; }
  }`
    : `  if (tid == 0u) {
    for (var k: u32 = 0u; k < ${topK}u; k++) { outWeights[k] = topW[k]; }
  }`;
  return `
@group(0) @binding(0) var<storage, read_write> outIds: array<u32>;
@group(0) @binding(1) var<storage, read_write> outWeights: array<f32>;
@group(0) @binding(2) var<storage, read> inLogits: array<f32>;

var<workgroup> probs: array<f32, ${wgSize}>;
var<workgroup> redV: array<f32, ${wgSize}>;
var<workgroup> redI: array<u32, ${wgSize}>;
var<workgroup> topW: array<f32, ${topK}>;

@compute @workgroup_size(${wgSize})
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid: u32 = lid.x;
  let val: f32 = select(-1e30, inLogits[tid], tid < ${numExperts}u);
  redV[tid] = val;
  workgroupBarrier();
  for (var st: u32 = ${wgSize / 2}u; st > 0u; st >>= 1u) {
    if (tid < st) { redV[tid] = max(redV[tid], redV[tid + st]); }
    workgroupBarrier();
  }
  let maxL: f32 = redV[0];

  let eVal: f32 = select(0.0, exp(val - maxL), tid < ${numExperts}u);
  probs[tid] = eVal;
  redV[tid] = eVal;
  workgroupBarrier();
  for (var st: u32 = ${wgSize / 2}u; st > 0u; st >>= 1u) {
    if (tid < st) { redV[tid] += redV[tid + st]; }
    workgroupBarrier();
  }
  let invAll: f32 = 1.0 / redV[0];
  probs[tid] = select(-2.0, probs[tid] * invAll, tid < ${numExperts}u);
  workgroupBarrier();

  for (var k: u32 = 0u; k < ${topK}u; k++) {
    redV[tid] = probs[tid];
    redI[tid] = tid;
    workgroupBarrier();
    for (var st: u32 = ${wgSize / 2}u; st > 0u; st >>= 1u) {
      if (tid < st && redV[tid + st] > redV[tid]) {
        redV[tid] = redV[tid + st];
        redI[tid] = redI[tid + st];
      }
      workgroupBarrier();
    }
    if (tid == 0u) {
      let bestIdx: u32 = redI[0];
      outIds[k] = bestIdx;
      topW[k] = redV[0];
      probs[bestIdx] = -2.0;
    }
    workgroupBarrier();
  }

${writeWeightsBlock}
}`;
}

/**
 * GPU MoE Router + Top-K Selection + Softmax Renormalization (single-WG version kept for unit tests).
 */
export function buildMoeRouterTopKWGSL(
  dim: number,
  numExperts: number,
  topK: number,
): string {
  const wgSize = Math.min(256, Math.max(32, numExperts));
  return `
@group(0) @binding(0) var<storage, read_write> outIds: array<u32>;
@group(0) @binding(1) var<storage, read_write> outWeights: array<f32>;
@group(0) @binding(2) var<storage, read> xIn: array<f32>;
@group(0) @binding(3) var<storage, read> routerW: array<f32>;

var<workgroup> logits: array<f32, ${numExperts}>;
var<workgroup> probs: array<f32, ${numExperts}>;

@compute @workgroup_size(${wgSize})
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid: u32 = lid.x;
  for (var e: u32 = tid; e < ${numExperts}u; e += ${wgSize}u) {
    var s: f32 = 0.0;
    let base: u32 = e * ${dim}u;
    for (var i: u32 = 0u; i < ${dim}u; i++) {
      s += routerW[base + i] * xIn[i];
    }
    logits[e] = s;
  }
  workgroupBarrier();

  if (tid == 0u) {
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
  let silu: f32 = select(0.0, g / (1.0 + exp(-max(g, -40.0))), g > -40.0);
  outY[i] = silu * upIn[i];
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
