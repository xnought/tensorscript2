import type { ManagedBuffer } from "../runtime/bufferPool.js";
import type { RuntimeContext } from "../runtime/device.js";

export type SplatLossMode = "mse" | "l1_mse";

const BG_R = 0.07;
const BG_G = 0.09;
const BG_B = 0.13;

/**
 * Helper WGSL snippet: chunked 256-thread parallel tile culling + prefix-sum compaction
 * with empty-chunk skip (skips the 16-barrier prefix sum when no splat in a 256-splat chunk hits the tile)
 * and coalesced vec4<f32> packed loads!
 */
function buildChunkedTileCullWGSL(G: number, maxTileSplats: number): string {
  return `
  if (tid == 0u) { tileCount = 0u; }
  workgroupBarrier();

  for (var chunkBase: u32 = 0u; chunkBase < ${G}u; chunkBase += 256u) {
    if (tid == 0u) { atomicStore(&chunkHit, 0u); }
    workgroupBarrier();

    let i: u32 = chunkBase + tid;
    var hit: u32 = 0u;
    var gIdx: u32 = 0u;
    if (i < ${G}u) {
      gIdx = sortedIdx[i];
      let b4: u32 = gIdx * 3u;
      let v0 = packed[b4 + 0u];
      let v1 = packed[b4 + 1u];
      let pu: f32 = v0.x;
      let pv: f32 = v0.y;
      let ru: f32 = v1.y;
      let rv: f32 = v1.z;
      let op: f32 = v1.w;
      if ((op > 0.004) &&
        (pu + ru >= tileUMin) && (pu - ru <= tileUMax) &&
        (pv + rv >= tileVMin) && (pv - rv <= tileVMax)) {
        hit = 1u;
        atomicStore(&chunkHit, 1u);
      }
    }
    chunkFlags[tid] = hit;
    chunkIdx[tid] = gIdx;
    workgroupBarrier();

    // Fast path: skip prefix sum whenever chunk has 0 hits in this tile
    if (tid == 0u) { chunkAny = atomicLoad(&chunkHit); }
    if (workgroupUniformLoad(&chunkAny) == 0u) { continue; }

    // Unrolled ping-pong inclusive prefix sum (8 barriers total, safe non-underflowing index)
    chunkFlagsB[tid] = chunkFlags[tid] + select(0u, chunkFlags[select(0u, tid - 1u, tid >= 1u)], tid >= 1u);
    workgroupBarrier();
    chunkFlags[tid] = chunkFlagsB[tid] + select(0u, chunkFlagsB[select(0u, tid - 2u, tid >= 2u)], tid >= 2u);
    workgroupBarrier();
    chunkFlagsB[tid] = chunkFlags[tid] + select(0u, chunkFlags[select(0u, tid - 4u, tid >= 4u)], tid >= 4u);
    workgroupBarrier();
    chunkFlags[tid] = chunkFlagsB[tid] + select(0u, chunkFlagsB[select(0u, tid - 8u, tid >= 8u)], tid >= 8u);
    workgroupBarrier();
    chunkFlagsB[tid] = chunkFlags[tid] + select(0u, chunkFlags[select(0u, tid - 16u, tid >= 16u)], tid >= 16u);
    workgroupBarrier();
    chunkFlags[tid] = chunkFlagsB[tid] + select(0u, chunkFlagsB[select(0u, tid - 32u, tid >= 32u)], tid >= 32u);
    workgroupBarrier();
    chunkFlagsB[tid] = chunkFlags[tid] + select(0u, chunkFlags[select(0u, tid - 64u, tid >= 64u)], tid >= 64u);
    workgroupBarrier();
    chunkFlags[tid] = chunkFlagsB[tid] + select(0u, chunkFlagsB[select(0u, tid - 128u, tid >= 128u)], tid >= 128u);
    workgroupBarrier();

    let baseCnt: u32 = workgroupUniformLoad(&tileCount);
    if (hit == 1u) {
      let dst: u32 = baseCnt + chunkFlags[tid] - 1u;
      if (dst < ${maxTileSplats}u) {
        tileIndices[dst] = chunkIdx[tid];
      }
    }
    workgroupBarrier();

    if (tid == 0u) {
      tileCount = min(${maxTileSplats}u, baseCnt + chunkFlags[255]);
    }
    workgroupBarrier();
    if (workgroupUniformLoad(&tileCount) >= ${maxTileSplats}u) { break; }
  }`;
}

/**
 * Tiled 16x16 WebGPU Forward 3DGS Rasterizer!
 * - Empty-chunk skip + coalesced vec4<f32> packed loads
 * - Front-to-back exact alpha compositing with T < 0.001 early exit + per-pixel lastK output
 * - Exports active tile splat list [outTileIndices, outTileCounts] so Backward skips tile culling completely!
 */
export function buildTiledSplatForwardWGSL(
  W: number,
  H: number,
  G: number,
  useF16 = false,
): string {
  const f16Enable = useF16 ? "enable f16;\n" : "";
  const cf = useF16 ? "f16" : "f32";
  const maxTileSplats = Math.min(G, 2048);
  const tilesX = Math.ceil(W / 16);

  return `${f16Enable}
@group(0) @binding(0) var<storage, read_write> outImg: array<f32>;
@group(0) @binding(1) var<storage, read_write> outFinalT: array<f32>;
@group(0) @binding(2) var<storage, read> packed: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> sortedIdx: array<u32>;
@group(0) @binding(4) var<storage, read_write> outLastK: array<u32>;
@group(0) @binding(5) var<storage, read_write> outTileIndices: array<u32>;
@group(0) @binding(6) var<storage, read_write> outTileCounts: array<u32>;

var<workgroup> tileIndices: array<u32, ${maxTileSplats}>;
var<workgroup> chunkFlags: array<u32, 256>;
var<workgroup> chunkFlagsB: array<u32, 256>;
var<workgroup> chunkIdx: array<u32, 256>;
var<workgroup> tileCount: u32;
var<workgroup> chunkHit: atomic<u32>;
var<workgroup> chunkAny: u32;

@compute @workgroup_size(16, 16)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(global_invocation_id) gid: vec3<u32>
) {
  let tid: u32 = lid.y * 16u + lid.x;

  let invWm1: f32 = 2.0 / ${Math.max(1, W - 1)}.0;
  let invHm1: f32 = 2.0 / ${Math.max(1, H - 1)}.0;
  let px0: u32 = wg_id.x * 16u;
  let py0: u32 = wg_id.y * 16u;
  let px1: u32 = min(px0 + 15u, ${W - 1}u);
  let py1: u32 = min(py0 + 15u, ${H - 1}u);

  let tileUMin: f32 = f32(px0) * invWm1 - 1.0;
  let tileUMax: f32 = f32(px1) * invWm1 - 1.0;
  let tileVMax: f32 = 1.0 - f32(py0) * invHm1;
  let tileVMin: f32 = 1.0 - f32(py1) * invHm1;
${buildChunkedTileCullWGSL(G, maxTileSplats)}

  let px: u32 = gid.x;
  let py: u32 = gid.y;
  let validPx: bool = (px < ${W}u && py < ${H}u);

  let cnt: u32 = workgroupUniformLoad(&tileCount);
  var lastK: u32 = 0u;

  if (validPx) {
    let u: f32 = f32(px) * invWm1 - 1.0;
    let v: f32 = 1.0 - f32(py) * invHm1;

    var acc = vec3<${cf}>(${cf}(0.0), ${cf}(0.0), ${cf}(0.0));
    var T: f32 = 1.0;
    lastK = cnt;

    for (var k: u32 = 0u; k < cnt; k++) {
      let g: u32 = tileIndices[k];
      let b4: u32 = g * 3u;
      let v0 = packed[b4 + 0u];
      let v1 = packed[b4 + 1u];
      let du: f32 = u - v0.x;
      let dv: f32 = v - v0.y;
      let power: f32 = -0.5 * (v0.z * du * du + 2.0 * v0.w * du * dv + v1.x * dv * dv);
      if (power > -12.0 && power <= 0.0) {
        let a: f32 = min(0.99, v1.w * exp(power));
        if (a > 0.0005) {
          let v2 = packed[b4 + 2u];
          let w: ${cf} = ${cf}(T * a);
          acc += w * vec3<${cf}>(${cf}(v2.x), ${cf}(v2.y), ${cf}(v2.z));
          T *= (1.0 - a);
          if (T < 0.001) {
            lastK = k + 1u;
            break;
          }
        }
      }
    }

    let pIdx: u32 = py * ${W}u + px;
    outFinalT[pIdx] = T;
    outLastK[pIdx] = lastK;
    outImg[pIdx * 3u + 0u] = clamp(f32(acc.x) + T * ${BG_R}, 0.0, 1.0);
    outImg[pIdx * 3u + 1u] = clamp(f32(acc.y) + T * ${BG_G}, 0.0, 1.0);
    outImg[pIdx * 3u + 2u] = clamp(f32(acc.z) + T * ${BG_B}, 0.0, 1.0);
  }

  // Compute tile-wide max(lastK) and export ONLY active (unoccluded) tile indices for Backward!
  chunkFlags[tid] = lastK;
  workgroupBarrier();
  for (var st: u32 = 128u; st > 0u; st >>= 1u) {
    if (tid < st) {
      chunkFlags[tid] = max(chunkFlags[tid], chunkFlags[tid + st]);
    }
    workgroupBarrier();
  }
  if (tid == 0u) { tileCount = chunkFlags[0]; }
  workgroupBarrier();
  let activeCnt: u32 = workgroupUniformLoad(&tileCount);

  let tileId: u32 = wg_id.y * ${tilesX}u + wg_id.x;
  if (tid == 0u) { outTileCounts[tileId] = activeCnt; }
  let tileBase: u32 = tileId * ${maxTileSplats}u;
  for (var idx: u32 = tid; idx < activeCnt; idx += 256u) {
    outTileIndices[tileBase + idx] = tileIndices[idx];
  }
}`;
}

/**
 * Tiled 16x16 WebGPU Backward 3DGS Rasterizer!
 * - ZERO tile culling: reads pre-culled, occlusion-trimmed tile lists directly from Forward!
 * - Reduce nine channels per subgroup, or use a shared-memory tree on portable WebGPU.
 * - Coalesced vec4<f32> packed loads!
 */
export function buildTiledSplatBackwardWGSL(
  W: number,
  H: number,
  G: number,
  lossMode: SplatLossMode = "mse",
  subgroups = false,
): string {
  const maxTileSplats = Math.min(G, 2048);
  const tilesX = Math.ceil(W / 16);
  const gradExpr =
    lossMode === "l1_mse"
      ? `
    let diffR: f32 = predImg[pIdx * 3u + 0u] - targetImg[pIdx * 3u + 0u];
    let diffG: f32 = predImg[pIdx * 3u + 1u] - targetImg[pIdx * 3u + 1u];
    let diffB: f32 = predImg[pIdx * 3u + 2u] - targetImg[pIdx * 3u + 2u];
    dR = 0.5 * diffR + 0.75 * diffR * inverseSqrt(diffR * diffR + 0.000064);
    dG = 0.5 * diffG + 0.75 * diffG * inverseSqrt(diffG * diffG + 0.000064);
    dB = 0.5 * diffB + 0.75 * diffB * inverseSqrt(diffB * diffB + 0.000064);`
      : `
    dR = (predImg[pIdx * 3u + 0u] - targetImg[pIdx * 3u + 0u]) * 2.0;
    dG = (predImg[pIdx * 3u + 1u] - targetImg[pIdx * 3u + 1u]) * 2.0;
    dB = (predImg[pIdx * 3u + 2u] - targetImg[pIdx * 3u + 2u]) * 2.0;`;

  // The subgroup path needs no shared scratch or workgroup barriers. Only
  // the elected lane commits each nonzero partial sum to the global buffer.
  const reduce = subgroups
    ? `let a = subgroupAdd(vec3<f32>(gPU, gPV, gCA));
    let b = subgroupAdd(vec3<f32>(gCB, gCC, gOp));
    let c = subgroupAdd(vec3<f32>(gR, gG, gB));
    if (subgroupElect()) {
      ${["a.x", "a.y", "a.z", "b.x", "b.y", "b.z", "c.x", "c.y", "c.z"]
        .map((value, i) => `if (${value} != 0.0) { atomicAddF32(g * 9u + ${i}u, ${value}); }`)
        .join("\n      ")}
    }`
    : `// Fused 9-channel workgroup reduction (1 tree instead of 3 -> 3.4x fewer barriers!)
    smemA[tid] = vec3<f32>(gPU, gPV, gCA);
    smemB[tid] = vec3<f32>(gCB, gCC, gOp);
    smemC[tid] = vec3<f32>(gR, gG, gB);
    workgroupBarrier();

    for (var st: u32 = 128u; st > 0u; st >>= 1u) {
      if (tid < st) {
        smemA[tid] += smemA[tid + st];
        smemB[tid] += smemB[tid + st];
        smemC[tid] += smemC[tid + st];
      }
      workgroupBarrier();
    }

    // 9-thread parallel atomic commit (all 9 gradient slots committed simultaneously!)
    if (tid < 9u) {
      let a0 = smemA[0];
      let b0 = smemB[0];
      let c0 = smemC[0];
      var vOut: f32 = 0.0;
      switch (tid) {
        case 0u: { vOut = a0.x; }
        case 1u: { vOut = a0.y; }
        case 2u: { vOut = a0.z; }
        case 3u: { vOut = b0.x; }
        case 4u: { vOut = b0.y; }
        case 5u: { vOut = b0.z; }
        case 6u: { vOut = c0.x; }
        case 7u: { vOut = c0.y; }
        default: { vOut = c0.z; }
      }
      if (vOut != 0.0) {
        atomicAddF32(g * 9u + tid, vOut);
      }
    }
    workgroupBarrier();`;

  return `
${subgroups ? "enable subgroups;" : ""}
@group(0) @binding(0) var<storage, read_write> gradAtomic: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read> packed: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> inTileIndices: array<u32>;
@group(0) @binding(3) var<storage, read> predImg: array<f32>;
@group(0) @binding(4) var<storage, read> targetImg: array<f32>;
@group(0) @binding(5) var<storage, read> finalT: array<f32>;
@group(0) @binding(6) var<storage, read> inLastK: array<u32>;
@group(0) @binding(7) var<storage, read> inTileCounts: array<u32>;

${subgroups ? "" : `var<workgroup> smemA: array<vec3<f32>, 256>;
var<workgroup> smemB: array<vec3<f32>, 256>;
var<workgroup> smemC: array<vec3<f32>, 256>;`}

fn atomicAddF32(slot: u32, val: f32) {
  var oldBits: u32 = atomicLoad(&gradAtomic[slot]);
  loop {
    let newBits: u32 = bitcast<u32>(bitcast<f32>(oldBits) + val);
    let res = atomicCompareExchangeWeak(&gradAtomic[slot], oldBits, newBits);
    if (res.exchanged) { break; }
    oldBits = res.old_value;
  }
}

@compute @workgroup_size(16, 16)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(global_invocation_id) gid: vec3<u32>
) {
  let tid: u32 = lid.y * 16u + lid.x;
  let tileId: u32 = wg_id.y * ${tilesX}u + wg_id.x;
  let activeCnt: u32 = inTileCounts[tileId];
  if (activeCnt == 0u) { return; }
  let tileBase: u32 = tileId * ${maxTileSplats}u;

  let invWm1: f32 = 2.0 / ${Math.max(1, W - 1)}.0;
  let invHm1: f32 = 2.0 / ${Math.max(1, H - 1)}.0;
  let px: u32 = gid.x;
  let py: u32 = gid.y;
  let validPx: bool = (px < ${W}u && py < ${H}u);
  let pIdx: u32 = select(0u, py * ${W}u + px, validPx);

  let u: f32 = f32(px) * invWm1 - 1.0;
  let v: f32 = 1.0 - f32(py) * invHm1;

  var dR: f32 = 0.0;
  var dG: f32 = 0.0;
  var dB: f32 = 0.0;
  var T_cur: f32 = 1.0;
  var lastK: u32 = 0u;
  if (validPx) {${gradExpr}
    T_cur = finalT[pIdx];
    lastK = min(activeCnt, inLastK[pIdx]);
  }

  var accR: f32 = ${BG_R};
  var accG: f32 = ${BG_G};
  var accB: f32 = ${BG_B};

  // Walk ONLY active (unoccluded) tileIndices BACK-TO-FRONT
  for (var rev: u32 = 0u; rev < activeCnt; rev++) {
    let k: u32 = activeCnt - 1u - rev;
    let g: u32 = inTileIndices[tileBase + k];
    let b4: u32 = g * 3u;
    let v0 = packed[b4 + 0u];
    let v1 = packed[b4 + 1u];
    let v2 = packed[b4 + 2u];

    var gPU: f32 = 0.0;
    var gPV: f32 = 0.0;
    var gCA: f32 = 0.0;
    var gCB: f32 = 0.0;
    var gCC: f32 = 0.0;
    var gOp: f32 = 0.0;
    var gR: f32 = 0.0;
    var gG: f32 = 0.0;
    var gB: f32 = 0.0;

    if (validPx && k < lastK) {
      let du: f32 = u - v0.x;
      let dv: f32 = v - v0.y;
      let cA: f32 = v0.z;
      let cB: f32 = v0.w;
      let cC: f32 = v1.x;
      let op: f32 = v1.w;
      let power: f32 = -0.5 * (cA * du * du + 2.0 * cB * du * dv + cC * dv * dv);
      if (power > -12.0 && power <= 0.0) {
        let e: f32 = exp(power);
        let rawA: f32 = op * e;
        let a: f32 = min(0.99, rawA);
        if (a > 0.0005) {
          let T_before: f32 = T_cur / (1.0 - a);
          let w: f32 = T_before * a;
          let colR: f32 = v2.x;
          let colG: f32 = v2.y;
          let colB: f32 = v2.z;

          gR = w * dR;
          gG = w * dG;
          gB = w * dB;

          let dAlpha: f32 = T_before * (
            dR * (colR - accR) +
            dG * (colG - accG) +
            dB * (colB - accB)
          );

          accR = a * colR + (1.0 - a) * accR;
          accG = a * colG + (1.0 - a) * accG;
          accB = a * colB + (1.0 - a) * accB;
          T_cur = T_before;

          if (rawA < 0.99) {
            gOp = dAlpha * e;
            let dPower: f32 = dAlpha * rawA;
            gPU = dPower * (cA * du + cB * dv);
            gPV = dPower * (cB * du + cC * dv);
            gCA = dPower * (-0.5 * du * du);
            gCB = dPower * (-du * dv);
            gCC = dPower * (-0.5 * dv * dv);
          }
        }
      }
    }

    ${reduce}
  }
}`;
}

/**
 * Unpack exact IEEE-754 atomic<u32> bitcast-f32 gradients [G * 9] to f32 [G * 9]
 * (normalizing by W*H*3) and zero the atomic buffer for the next step.
 */
export function buildUnpackGradsWGSL(G: number, W: number, H: number): string {
  const invTotal = 1.0 / (W * H * 3);
  return `
@group(0) @binding(0) var<storage, read_write> outGrads: array<f32>;
@group(0) @binding(1) var<storage, read_write> gradAtomic: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx: u32 = gid.x;
  if (idx >= ${G * 9}u) { return; }
  outGrads[idx] = bitcast<f32>(gradAtomic[idx]) * ${invTotal};
  gradAtomic[idx] = 0u;
}`;
}

/**
 * GPU 3D Potted Plant Raytracer WGSL — renders ground-truth [H, W, 3] at 1080x1080 in ~0.3 ms!
 * Takes camera uniform [eye(3), focal, right(3), 0, up(3), 0, forward(3), 0] (16 floats)
 * and precomputed 24 leaf structs [24 * 16] floats.
 */
export function buildPlantRaytracerWGSL(W: number, H: number, numLeaves: number): string {
  return `
@group(0) @binding(0) var<storage, read_write> outImg: array<f32>;
@group(0) @binding(1) var<storage, read> cam: array<f32>;
@group(0) @binding(2) var<storage, read> leaves: array<f32>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let px: u32 = gid.x;
  let py: u32 = gid.y;
  if (px >= ${W}u || py >= ${H}u) { return; }

  let u: f32 = (f32(px) / ${Math.max(1, W - 1)}.0) * 2.0 - 1.0;
  let v: f32 = 1.0 - (f32(py) / ${Math.max(1, H - 1)}.0) * 2.0;

  let eye = vec3<f32>(cam[0], cam[1], cam[2]);
  let focal: f32 = cam[3];
  let right = vec3<f32>(cam[4], cam[5], cam[6]);
  let up = vec3<f32>(cam[8], cam[9], cam[10]);
  let fwd = vec3<f32>(cam[12], cam[13], cam[14]);

  let dir = normalize(fwd * focal + right * u + up * v);
  let lightDir = normalize(vec3<f32>(0.55, 0.78, 0.45));

  var bestT: f32 = 1e9;
  var hit: bool = false;
  var hitCol = vec3<f32>(${BG_R}, ${BG_G}, ${BG_B});
  var hitN = vec3<f32>(0.0, 1.0, 0.0);

  // 1. Terracotta pot frustum (y = -0.82..-0.14, r = 0.28..0.42)
  let potY0: f32 = -0.82;
  let potY1: f32 = -0.14;
  let r0: f32 = 0.28;
  let r1: f32 = 0.42;
  let k: f32 = (r1 - r0) / (potY1 - potY0);
  let aC: f32 = dir.x * dir.x + dir.z * dir.z - k * k * dir.y * dir.y;
  let b0: f32 = r0 + k * (eye.y - potY0);
  let bC: f32 = 2.0 * (eye.x * dir.x + eye.z * dir.z - k * b0 * dir.y);
  let cC: f32 = eye.x * eye.x + eye.z * eye.z - b0 * b0;
  let disc: f32 = bC * bC - 4.0 * aC * cC;
  if (disc > 0.0 && abs(aC) > 1e-6) {
    let sq: f32 = sqrt(disc);
    for (var s: u32 = 0u; s < 2u; s++) {
      let t: f32 = select((-bC + sq) / (2.0 * aC), (-bC - sq) / (2.0 * aC), s == 0u);
      if (t > 0.1 && t < bestT) {
        let hy: f32 = eye.y + dir.y * t;
        if (hy >= potY0 && hy <= potY1) {
          let hx: f32 = eye.x + dir.x * t;
          let hz: f32 = eye.z + dir.z * t;
          bestT = t;
          hit = true;
          hitCol = select(vec3<f32>(0.76, 0.35, 0.19), vec3<f32>(0.84, 0.42, 0.24), hy > potY1 - 0.1);
          let rad: f32 = max(1e-5, sqrt(hx * hx + hz * hz));
          hitN = normalize(vec3<f32>(hx / rad, -k, hz / rad));
        }
      }
    }
  }

  // 2. Soil & pot bottom
  if (abs(dir.y) > 1e-5) {
    let tSoil: f32 = (-0.15 - eye.y) / dir.y;
    if (tSoil > 0.1 && tSoil < bestT) {
      let hx: f32 = eye.x + dir.x * tSoil;
      let hz: f32 = eye.z + dir.z * tSoil;
      if (hx * hx + hz * hz <= 0.41 * 0.41) {
        bestT = tSoil;
        hit = true;
        hitCol = vec3<f32>(0.22, 0.14, 0.09);
        hitN = vec3<f32>(0.0, 1.0, 0.0);
      }
    }
    let tBot: f32 = (potY0 - eye.y) / dir.y;
    if (tBot > 0.1 && tBot < bestT) {
      let hx: f32 = eye.x + dir.x * tBot;
      let hz: f32 = eye.z + dir.z * tBot;
      if (hx * hx + hz * hz <= r0 * r0) {
        bestT = tBot;
        hit = true;
        hitCol = vec3<f32>(0.62, 0.28, 0.15);
        hitN = vec3<f32>(0.0, -1.0, 0.0);
      }
    }
  }

  // 3. Woody stem cylinder
  let aS: f32 = dir.x * dir.x + dir.z * dir.z;
  let bS: f32 = 2.0 * (eye.x * dir.x + eye.z * dir.z);
  let cS: f32 = eye.x * eye.x + eye.z * eye.z - 0.045 * 0.045;
  let dS: f32 = bS * bS - 4.0 * aS * cS;
  if (dS > 0.0 && aS > 1e-6) {
    let t: f32 = (-bS - sqrt(dS)) / (2.0 * aS);
    if (t > 0.1 && t < bestT) {
      let hy: f32 = eye.y + dir.y * t;
      if (hy >= -0.16 && hy <= 0.65) {
        bestT = t;
        hit = true;
        hitCol = vec3<f32>(0.34, 0.24, 0.14);
        hitN = normalize(vec3<f32>(eye.x + dir.x * t, 0.0, eye.z + dir.z * t));
      }
    }
  }

  // 4. 24 elliptical 3D leaves
  for (var i: u32 = 0u; i < ${numLeaves}u; i++) {
    let b: u32 = i * 16u;
    let center = vec3<f32>(leaves[b + 0u], leaves[b + 1u], leaves[b + 2u]);
    let len: f32 = leaves[b + 3u];
    let lu = vec3<f32>(leaves[b + 4u], leaves[b + 5u], leaves[b + 6u]);
    let wid: f32 = leaves[b + 7u];
    let lv = vec3<f32>(leaves[b + 8u], leaves[b + 9u], leaves[b + 10u]);
    let ln = vec3<f32>(leaves[b + 12u], leaves[b + 13u], leaves[b + 14u]);

    let denom: f32 = dot(dir, ln);
    if (abs(denom) < 1e-5) { continue; }
    let t: f32 = dot(center - eye, ln) / denom;
    if (t <= 0.1 || t >= bestT) { continue; }

    let r = eye + dir * t - center;
    let pu: f32 = dot(r, lu) / len;
    let pv: f32 = dot(r, lv) / wid;
    if (pu * pu + pv * pv <= 1.0) {
      bestT = t;
      hit = true;
      let vein: f32 = exp(-pv * pv * 22.0) * 0.14;
      let tLeaf: f32 = f32(i) / f32(${Math.max(1, numLeaves - 1)}u);
      hitCol = clamp(vec3<f32>(0.12 + tLeaf * 0.22 + vein * 0.8, 0.48 + tLeaf * 0.34 + vein, 0.14 + tLeaf * 0.08 + vein * 0.4), vec3<f32>(0.0), vec3<f32>(1.0));
      hitN = select(ln, -ln, denom > 0.0);
    }
  }

  var finalCol = hitCol;
  if (hit) {
    let shade: f32 = 0.3 + 0.7 * max(0.0, dot(hitN, lightDir));
    finalCol = clamp(hitCol * shade, vec3<f32>(0.0), vec3<f32>(1.0));
  }

  let idx: u32 = (py * ${W}u + px) * 3u;
  outImg[idx + 0u] = finalCol.x;
  outImg[idx + 1u] = finalCol.y;
  outImg[idx + 2u] = finalCol.z;
}`;
}

/**
 * Helper to execute the GPU-native Tiled 3DGS Forward + Backward + Unpack in a single ctx.
 */
export class TiledSplatRasterizer {
  private readonly fwdWGSL: string;
  private readonly bwdWGSL: string;
  private readonly unpackWGSL: string;
  private readonly grid: [number, number, number];
  private readonly gradAtomicBuf: ManagedBuffer;
  private readonly lastKBuf: ManagedBuffer;
  private readonly tileIndicesBuf: ManagedBuffer;
  private readonly tileCountsBuf: ManagedBuffer;

  constructor(
    readonly width: number,
    readonly height: number,
    readonly numGaussians: number,
    private readonly ctx: RuntimeContext,
    lossMode: SplatLossMode = "mse",
  ) {
    this.fwdWGSL = buildTiledSplatForwardWGSL(width, height, numGaussians, ctx.hasF16);
    this.bwdWGSL = buildTiledSplatBackwardWGSL(width, height, numGaussians, lossMode, ctx.hasSubgroups);
    this.unpackWGSL = buildUnpackGradsWGSL(numGaussians, width, height);
    this.grid = [Math.ceil(width / 16), Math.ceil(height / 16), 1];
    this.gradAtomicBuf = ctx.bufferPool.acquireStorage(numGaussians * 9 * 4);
    ctx.bufferPool.upload(this.gradAtomicBuf, new Uint32Array(numGaussians * 9));
    this.lastKBuf = ctx.bufferPool.acquireStorage(width * height * 4);
    const numTiles = this.grid[0] * this.grid[1];
    const maxTileSplats = Math.min(numGaussians, 2048);
    this.tileIndicesBuf = ctx.bufferPool.acquireStorage(numTiles * maxTileSplats * 4);
    this.tileCountsBuf = ctx.bufferPool.acquireStorage(numTiles * 4);
  }

  async forward(
    packedBuf: ManagedBuffer,
    sortedIdxBuf: ManagedBuffer,
    outImg: ManagedBuffer,
    outFinalT: ManagedBuffer,
    profileGpu = false,
  ): Promise<{ gpuMs?: number }> {
    const res = await this.ctx.executor.runBatch(
      [
        {
          key: this.fwdWGSL,
          wgsl: this.fwdWGSL,
          buffers: [
            outImg,
            outFinalT,
            packedBuf,
            sortedIdxBuf,
            this.lastKBuf,
            this.tileIndicesBuf,
            this.tileCountsBuf,
          ],
          workgroups: this.grid,
          label: `splat_fwd_${this.width}x${this.height}_G${this.numGaussians}`,
        },
      ],
      profileGpu,
    );
    return { gpuMs: res.gpuTimeMs };
  }

  async backward(
    packedBuf: ManagedBuffer,
    _sortedIdxBuf: ManagedBuffer,
    predImg: ManagedBuffer,
    targetImg: ManagedBuffer,
    finalT: ManagedBuffer,
    outGradsF32: ManagedBuffer,
    profileGpu = false,
  ): Promise<{ gpuMs?: number }> {
    const res = await this.ctx.executor.runBatch(
      [
        {
          key: this.bwdWGSL,
          wgsl: this.bwdWGSL,
          buffers: [
            this.gradAtomicBuf,
            packedBuf,
            this.tileIndicesBuf,
            predImg,
            targetImg,
            finalT,
            this.lastKBuf,
            this.tileCountsBuf,
          ],
          workgroups: this.grid,
          label: `splat_bwd_${this.width}x${this.height}_G${this.numGaussians}`,
        },
        {
          key: this.unpackWGSL,
          wgsl: this.unpackWGSL,
          buffers: [outGradsF32, this.gradAtomicBuf],
          workgroups: [Math.ceil((this.numGaussians * 9) / 64), 1, 1],
          label: `splat_unpack_G${this.numGaussians}`,
        },
      ],
      profileGpu,
    );
    return { gpuMs: res.gpuTimeMs };
  }

  getShaders(): {
    fwdWGSL: string;
    bwdWGSL: string;
    unpackWGSL: string;
    grid: readonly [number, number, number];
    maxTileSplats: number;
    useF16: boolean;
  } {
    return {
      fwdWGSL: this.fwdWGSL,
      bwdWGSL: this.bwdWGSL,
      unpackWGSL: this.unpackWGSL,
      grid: this.grid,
      maxTileSplats: Math.min(this.numGaussians, 2048),
      useF16: this.ctx.hasF16,
    };
  }

  dispose(): void {
    this.ctx.bufferPool.release(this.gradAtomicBuf);
    this.ctx.bufferPool.release(this.lastKBuf);
    this.ctx.bufferPool.release(this.tileIndicesBuf);
    this.ctx.bufferPool.release(this.tileCountsBuf);
  }
}
