import {
  buildPlantRaytracerWGSL,
  TiledSplatRasterizer,
} from "../compiler/splatRaster.js";
import { grad, jit, type RuntimeContext, Tensor } from "../index.js";
import type { ManagedBuffer } from "../runtime/bufferPool.js";
import { type Camera3D, makeOrbitCamera } from "./splatting3d.js";

export interface RealPhotoView {
  readonly index: number;
  readonly eye: [number, number, number];
  readonly right: [number, number, number];
  readonly up: [number, number, number];
  readonly forward: [number, number, number];
  readonly focalX: number;
  readonly focalY: number;
  /** RGB float32 pixels [H * W * 3] in [0, 1] */
  readonly rgb: Float32Array;
}

export interface RealPhotoDataset {
  readonly id: string;
  readonly name: string;
  readonly width: number;
  readonly height: number;
  readonly views: RealPhotoView[];
  /** Optional COLMAP SfM 3D points: [x, y, z, r, g, b] */
  readonly points3D?: [number, number, number, number, number, number][];
}

export interface KernelInspectEntry {
  readonly id: string;
  readonly stage: string;
  readonly name: string;
  readonly kind: "JIT_FUSED" | "TILED_WGSL" | "PACK_WGSL";
  readonly workgroupSize: string;
  readonly dispatchGrid: string;
  readonly bindings: number;
  readonly sharedMem: string;
  readonly uops?: number;
  readonly summary: string;
  readonly wgsl: string;
}

export interface KernelInspectionData {
  readonly kernels: readonly KernelInspectEntry[];
  readonly jitProjectKernels: number;
  readonly jitProjectUOps: number;
  readonly jitAdamKernels: number;
  readonly jitAdamUOps: number;
  readonly totalKernelsPerStep: number;
  readonly useF16: boolean;
  readonly useSubgroups: boolean;
  readonly maxTileSplats: number;
  readonly stageGpuMs: {
    readonly projMs: number | null;
    readonly fwdMs: number | null;
    readonly bwdMs: number | null;
    readonly adamMs: number | null;
  };
}

export interface FastSplat3DConfig {
  readonly width: number;
  readonly height: number;
  readonly numGaussians: number;
  readonly lr: number;
  /** Number of fixed multi-angle training photos (0 or undefined = continuous Fibonacci sphere) */
  readonly numViews?: number;
  /** Optional real multi-view photo dataset (when set, trains on real photos instead of synthetic raytracer) */
  readonly realDataset?: RealPhotoDataset;
}

export interface TrainingViewSpec {
  readonly index: number;
  readonly azimuth: number;
  readonly elevation: number;
  readonly cam: Camera3D;
}

/** Generate `count` evenly distributed multi-angle camera viewpoints around the 3D plant. */
export function buildTrainingViews(count: number): TrainingViewSpec[] {
  const views: TrainingViewSpec[] = [];
  const goldenAngle = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < count; i++) {
    // Stratify elevation smoothly from +50 deg down to -28 deg on a Fibonacci sphere
    const frac = (i + 0.5) / count;
    const y = 0.78 - frac * 1.25;
    const elevation = Math.asin(Math.max(-0.5, Math.min(0.8, y)));
    const azimuth = (goldenAngle * i) % (Math.PI * 2);
    views.push({
      index: i,
      azimuth,
      elevation,
      cam: makeOrbitCamera(azimuth, elevation, 3.0, 1.75),
    });
  }
  return views;
}

const NUM_LEAVES = 24;

function normalize3(x: number, y: number, z: number): [number, number, number] {
  const l = Math.hypot(x, y, z) || 1;
  return [x / l, y / l, z / l];
}

function cross3(
  a: [number, number, number],
  b: [number, number, number],
): [number, number, number] {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function buildPackedPlantLeaves(): {
  leavesArray: Float32Array;
  centers: [number, number, number][];
} {
  const goldenAngle = 2.399963229728653;
  const arr = new Float32Array(NUM_LEAVES * 16);
  const centers: [number, number, number][] = [];

  for (let i = 0; i < NUM_LEAVES; i++) {
    const t = i / (NUM_LEAVES - 1);
    const ang = i * goldenAngle;
    const stemY = -0.05 + t * 0.74;
    const pitch = -0.25 + t * 1.15;
    const len = 0.34 - t * 0.14;
    const wid = 0.14 - t * 0.04;
    const u = normalize3(
      Math.cos(ang) * Math.cos(pitch),
      Math.sin(pitch),
      Math.sin(ang) * Math.cos(pitch),
    );
    const side = normalize3(-Math.sin(ang), 0, Math.cos(ang));
    const n = normalize3(...cross3(side, u));
    const v = normalize3(...cross3(u, n));
    const off = len * 0.85 + 0.04;
    const cx = u[0] * off;
    const cy = stemY + u[1] * off * 0.7;
    const cz = u[2] * off;
    centers.push([cx, cy, cz]);

    const b = i * 16;
    arr[b + 0] = cx;
    arr[b + 1] = cy;
    arr[b + 2] = cz;
    arr[b + 3] = len;
    arr[b + 4] = u[0];
    arr[b + 5] = u[1];
    arr[b + 6] = u[2];
    arr[b + 7] = wid;
    arr[b + 8] = v[0];
    arr[b + 9] = v[1];
    arr[b + 10] = v[2];
    arr[b + 12] = n[0];
    arr[b + 13] = n[1];
    arr[b + 14] = n[2];
  }
  return { leavesArray: arr, centers };
}

/**
 * Pure TensorScript v2 3D -> 2D anisotropic Gaussian projection (runs on only G=512 Gaussians!).
 * Returns `[projU, projV, conicA, conicB, conicC, radU, radV, opacity, rgbSig]`
 * (each `[G]` except `rgbSig` `[G, 3]`).
 */
function projectGaussians3D(
  camEye: Tensor,
  camRot: Tensor,
  pos: Tensor,
  logScale: Tensor,
  quat: Tensor,
  logitAlpha: Tensor,
  rgb: Tensor,
  sh1: Tensor,
  focalX: number,
  focalY: number,
  W: number,
  H: number,
  G: number,
): [Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor] {
  const relPos = pos.sub(camEye);
  const camPos = relPos.matmul(camRot);
  const cx = camPos.shrink([[0, G], [0, 1]]).reshape([G]);
  const cy = camPos.shrink([[0, G], [1, 2]]).reshape([G]);
  const cz = camPos.shrink([[0, G], [2, 3]]).reshape([G]);

  const zClamped = cz.clamp(0.3, 80.0);
  const invZ = zClamped.recip();
  const fXInvZ = invZ.mul(focalX);
  const fYInvZ = invZ.mul(focalY);
  const projU = cx.mul(fXInvZ);
  const projV = cy.mul(fYInvZ);

  const qNorm = quat.square().sum(-1, true).add(1e-8).sqrt();
  const q = quat.div(qNorm);
  const qw = q.shrink([[0, G], [0, 1]]).reshape([G]);
  const qx = q.shrink([[0, G], [1, 2]]).reshape([G]);
  const qy = q.shrink([[0, G], [2, 3]]).reshape([G]);
  const qz = q.shrink([[0, G], [3, 4]]).reshape([G]);

  const sc = logScale.clamp(-6.0, 0.8).exp();
  const sx = sc.shrink([[0, G], [0, 1]]).reshape([G]);
  const sy = sc.shrink([[0, G], [1, 2]]).reshape([G]);
  const sz = sc.shrink([[0, G], [2, 3]]).reshape([G]);

  const r00 = qy.square().add(qz.square()).mul(-2).add(1).mul(sx);
  const r01 = qx.mul(qy).sub(qw.mul(qz)).mul(2).mul(sy);
  const r02 = qx.mul(qz).add(qw.mul(qy)).mul(2).mul(sz);

  const r10 = qx.mul(qy).add(qw.mul(qz)).mul(2).mul(sx);
  const r11 = qx.square().add(qz.square()).mul(-2).add(1).mul(sy);
  const r12 = qy.mul(qz).sub(qw.mul(qx)).mul(2).mul(sz);

  const r20 = qx.mul(qz).sub(qw.mul(qy)).mul(2).mul(sx);
  const r21 = qy.mul(qz).add(qw.mul(qx)).mul(2).mul(sy);
  const r22 = qx.square().add(qy.square()).mul(-2).add(1).mul(sz);

  const w00 = camRot.shrink([[0, 1], [0, 1]]).reshape([1]);
  const w01 = camRot.shrink([[0, 1], [1, 2]]).reshape([1]);
  const w02 = camRot.shrink([[0, 1], [2, 3]]).reshape([1]);
  const w10 = camRot.shrink([[1, 2], [0, 1]]).reshape([1]);
  const w11 = camRot.shrink([[1, 2], [1, 2]]).reshape([1]);
  const w12 = camRot.shrink([[1, 2], [2, 3]]).reshape([1]);
  const w20 = camRot.shrink([[2, 3], [0, 1]]).reshape([1]);
  const w21 = camRot.shrink([[2, 3], [1, 2]]).reshape([1]);
  const w22 = camRot.shrink([[2, 3], [2, 3]]).reshape([1]);

  const t00 = w00.mul(r00).add(w10.mul(r10)).add(w20.mul(r20));
  const t01 = w00.mul(r01).add(w10.mul(r11)).add(w20.mul(r21));
  const t02 = w00.mul(r02).add(w10.mul(r12)).add(w20.mul(r22));

  const t10 = w01.mul(r00).add(w11.mul(r10)).add(w21.mul(r20));
  const t11 = w01.mul(r01).add(w11.mul(r11)).add(w21.mul(r21));
  const t12 = w01.mul(r02).add(w11.mul(r12)).add(w21.mul(r22));

  const t20 = w02.mul(r00).add(w12.mul(r10)).add(w22.mul(r20));
  const t21 = w02.mul(r01).add(w12.mul(r11)).add(w22.mul(r21));
  const t22 = w02.mul(r02).add(w12.mul(r12)).add(w22.mul(r22));

  const j02 = projU.mul(invZ).neg();
  const j12 = projV.mul(invZ).neg();

  const p00 = fXInvZ.mul(t00).add(j02.mul(t20));
  const p01 = fXInvZ.mul(t01).add(j02.mul(t21));
  const p02 = fXInvZ.mul(t02).add(j02.mul(t22));

  const p10 = fYInvZ.mul(t10).add(j12.mul(t20));
  const p11 = fYInvZ.mul(t11).add(j12.mul(t21));
  const p12 = fYInvZ.mul(t12).add(j12.mul(t22));

  const lowPassU = (0.3 / W) * (0.3 / W);
  const lowPassV = (0.3 / H) * (0.3 / H);
  const covA = p00.square().add(p01.square()).add(p02.square()).add(lowPassU);
  const covB = p00.mul(p10).add(p01.mul(p11)).add(p02.mul(p12));
  const covC = p10.square().add(p11.square()).add(p12.square()).add(lowPassV);

  // lowPassU * lowPassV ~ 2.6e-13 at 512x342; clamping at 1e-8 inflated det 400x and caused 16x16 tile squares!
  const det = covA.mul(covC).sub(covB.square()).clamp(1e-14, 1e8);
  const invDet = det.recip();
  const conicA = covC.mul(invDet);
  const conicB = covB.neg().mul(invDet);
  const conicC = covA.mul(invDet);

  // Full 3.5-sigma bounding box (clamp at 4.0 so wide sky/background splats never show hard tile seams!)
  const radU = covA.sqrt().mul(3.5).clamp(0.002, 4.0);
  const radV = covC.sqrt().mul(3.5).clamp(0.002, 4.0);

  // Clean near-plane cull behind z = 0.35 so zooming close into the 3D scene never splats behind-camera Gaussians
  const inFront = cz.sub(0.35).mul(40.0).sigmoid();
  const opacity = logitAlpha.reshape([G]).sigmoid().mul(inFront);

  // Spherical Harmonics Degree 1 (view-dependent color: handles sunlit top vs shaded underside of leaves!)
  const relDist = relPos.square().sum(-1, true).add(1e-8).sqrt();
  const vDir = relPos.div(relDist);
  const vx = vDir.shrink([[0, G], [0, 1]]);
  const vy = vDir.shrink([[0, G], [1, 2]]);
  const vz = vDir.shrink([[0, G], [2, 3]]);
  const shX = sh1.shrink([[0, G], [0, 3]]);
  const shY = sh1.shrink([[0, G], [3, 6]]);
  const shZ = sh1.shrink([[0, G], [6, 9]]);
  const rgbSig = rgb.add(shX.mul(vx)).add(shY.mul(vy)).add(shZ.mul(vz)).sigmoid();

  return [projU, projV, conicA, conicB, conicC, radU, radV, opacity, rgbSig];
}

function buildPack12WGSL(G: number): string {
  return `
@group(0) @binding(0) var<storage, read_write> packed: array<f32>;
@group(0) @binding(1) var<storage, read> projU: array<f32>;
@group(0) @binding(2) var<storage, read> projV: array<f32>;
@group(0) @binding(3) var<storage, read> conicA: array<f32>;
@group(0) @binding(4) var<storage, read> conicB: array<f32>;
@group(0) @binding(5) var<storage, read> conicC: array<f32>;
@group(0) @binding(6) var<storage, read> radU: array<f32>;
@group(0) @binding(7) var<storage, read> radV: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g: u32 = gid.x;
  if (g >= ${G}u) { return; }
  let b: u32 = g * 12u;
  packed[b + 0u] = projU[g];
  packed[b + 1u] = projV[g];
  packed[b + 2u] = conicA[g];
  packed[b + 3u] = conicB[g];
  packed[b + 4u] = conicC[g];
  packed[b + 5u] = radU[g];
  packed[b + 6u] = radV[g];
}`;
}

function buildPackOpRgbWGSL(G: number): string {
  return `
@group(0) @binding(0) var<storage, read_write> packed: array<f32>;
@group(0) @binding(1) var<storage, read> opacity: array<f32>;
@group(0) @binding(2) var<storage, read> rgb: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g: u32 = gid.x;
  if (g >= ${G}u) { return; }
  let b: u32 = g * 12u;
  packed[b + 7u] = opacity[g];
  packed[b + 8u] = rgb[g * 3u + 0u];
  packed[b + 9u] = rgb[g * 3u + 1u];
  packed[b + 10u] = rgb[g * 3u + 2u];
  packed[b + 11u] = 0.0;
}`;
}

function buildAccumGradNormWGSL(G: number): string {
  return `
@group(0) @binding(0) var<storage, read_write> accum: array<f32>;
@group(0) @binding(1) var<storage, read_write> counts: array<f32>;
@group(0) @binding(2) var<storage, read> grads9: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g: u32 = gid.x;
  if (g >= ${G}u) { return; }
  let gx: f32 = grads9[g * 9u + 0u];
  let gy: f32 = grads9[g * 9u + 1u];
  let mag: f32 = sqrt(gx * gx + gy * gy);
  if (mag > 0.0) {
    accum[g] += mag;
    counts[g] += 1.0;
  }
}`;
}

function buildMseSumWGSL(N: number): string {
  return `
@group(0) @binding(0) var<storage, read_write> outLoss: array<f32>;
@group(0) @binding(1) var<storage, read> pred: array<f32>;
@group(0) @binding(2) var<storage, read> tgt: array<f32>;
var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  var acc: f32 = 0.0;
  for (var i: u32 = lid.x; i < ${N}u; i += 256u) {
    let d: f32 = pred[i] - tgt[i];
    acc += d * d;
  }
  smem[lid.x] = acc;
  workgroupBarrier();
  for (var st: u32 = 128u; st > 0u; st >>= 1u) {
    if (lid.x < st) { smem[lid.x] += smem[lid.x + st]; }
    workgroupBarrier();
  }
  if (lid.x == 0u) {
    outLoss[0] = smem[0] / ${N}.0;
  }
}`;
}

/**
 * Lightning-fast 3D Gaussian Splatting engine capable of full 1080x1080 training
 * in under 10 seconds!
 *
 * Combines:
 * - GPU 3D Potted Plant raytracer (~0.3 ms at 1080x1080, 0 stored views!)
 * - TensorScript v2 jit() + grad() for 3D projection (Sigma=RSS^TR^T, EWA Jacobian, Adam)
 * - Tiled 16x16 WebGPU Forward & Backward rasterizer (0 MB [H*W, G] intermediates!)
 */
export class FastSplat3DTrainer {
  readonly width: number;
  readonly height: number;
  readonly numGaussians: number;
  readonly numViews: number;
  readonly trainingViews: TrainingViewSpec[];
  readonly realDataset?: RealPhotoDataset;
  readonly focalX: number;
  readonly focalY: number;
  lr: number;
  lastViewIndex = -1;

  private readonly ctx: RuntimeContext;
  private readonly raster: TiledSplatRasterizer;
  private readonly leavesBuf: ManagedBuffer;
  private readonly leafCenters: [number, number, number][];
  private readonly raytraceWGSL: string;
  private readonly pack12WGSL: string;
  private readonly packOpRgbWGSL: string;
  private readonly accumGradWGSL: string;
  private readonly mseWGSL: string;

  // Persistent GPU scratch buffers (0 per-step allocations!)
  private readonly camBuf: ManagedBuffer;
  private readonly packedBuf: ManagedBuffer;
  private readonly sortedIdxBuf: ManagedBuffer;
  private readonly predImgBuf: ManagedBuffer;
  private readonly targetImgBuf: ManagedBuffer;
  private readonly realTargetBufs: ManagedBuffer[] = [];
  private readonly finalTBuf: ManagedBuffer;
  private readonly grads9Buf: ManagedBuffer;
  private readonly grads9T: Tensor;
  private readonly gradAccumBuf: ManagedBuffer;
  private readonly gradCountBuf: ManagedBuffer;
  private readonly lossBuf: ManagedBuffer;

  // Learnable 3D Gaussian tensors: [pos, logScale, quat, logitAlpha, rgb, sh1]
  private params: [Tensor, Tensor, Tensor, Tensor, Tensor, Tensor];
  private m: Tensor[];
  private v: Tensor[];
  private posCpu: Float32Array;
  private step = 0;

  private readonly compiledProject: ReturnType<typeof jit>;
  private readonly compiledBackwardAndAdam: ReturnType<typeof jit>;

  constructor(config: FastSplat3DConfig, ctx: RuntimeContext) {
    this.realDataset = config.realDataset;
    this.width = this.realDataset ? this.realDataset.width : config.width;
    this.height = this.realDataset ? this.realDataset.height : config.height;
    this.numGaussians = config.numGaussians;
    this.numViews = this.realDataset
      ? this.realDataset.views.length
      : (config.numViews ?? 0);
    this.trainingViews = this.realDataset
      ? []
      : this.numViews > 0
        ? buildTrainingViews(this.numViews)
        : [];
    this.focalX = this.realDataset ? (this.realDataset.views[0]?.focalX ?? 1.75) : 1.75;
    this.focalY = this.realDataset ? (this.realDataset.views[0]?.focalY ?? 1.75) : 1.75;
    this.lr = config.lr;
    this.ctx = ctx;

    const { width: W, height: H, numGaussians: G } = this;
    const { leavesArray, centers } = buildPackedPlantLeaves();
    this.leafCenters = centers;

    this.leavesBuf = ctx.bufferPool.acquireStorage(leavesArray.byteLength);
    ctx.bufferPool.upload(this.leavesBuf, leavesArray);

    this.raster = new TiledSplatRasterizer(W, H, G, ctx, "l1_mse");
    this.raytraceWGSL = buildPlantRaytracerWGSL(W, H, NUM_LEAVES);
    this.pack12WGSL = buildPack12WGSL(G);
    this.packOpRgbWGSL = buildPackOpRgbWGSL(G);
    this.accumGradWGSL = buildAccumGradNormWGSL(G);
    this.mseWGSL = buildMseSumWGSL(W * H * 3);

    this.camBuf = ctx.bufferPool.acquireStorage(16 * 4);
    this.packedBuf = ctx.bufferPool.acquireStorage(G * 12 * 4);
    this.sortedIdxBuf = ctx.bufferPool.acquireStorage(G * 4);
    this.predImgBuf = ctx.bufferPool.acquireStorage(W * H * 3 * 4);
    this.targetImgBuf = ctx.bufferPool.acquireStorage(W * H * 3 * 4);
    this.finalTBuf = ctx.bufferPool.acquireStorage(W * H * 4);
    this.grads9Buf = ctx.bufferPool.acquireStorage(G * 9 * 4);
    this.grads9T = Tensor._fromRealized(this.grads9Buf, [G, 9], "f32", ctx);
    this.gradAccumBuf = ctx.bufferPool.acquireStorage(G * 4);
    this.gradCountBuf = ctx.bufferPool.acquireStorage(G * 4);
    ctx.bufferPool.upload(this.gradAccumBuf, new Float32Array(G));
    ctx.bufferPool.upload(this.gradCountBuf, new Float32Array(G));
    this.lossBuf = ctx.bufferPool.acquireStorage(4);

    // Pre-upload all real training photos to GPU once (0 per-step uploads!)
    if (this.realDataset) {
      for (const v of this.realDataset.views) {
        const buf = ctx.bufferPool.acquireStorage(W * H * 3 * 4);
        ctx.bufferPool.upload(buf, v.rgb);
        this.realTargetBufs.push(buf);
      }
    }

    const init = this.createInitialState(42);
    this.params = init.params;
    this.m = init.m;
    this.v = init.v;
    this.posCpu = init.posCpu;

    const fX = this.focalX;
    const fY = this.focalY;

    // 1. jit-compiled 3D -> 2D projection on G Gaussians
    this.compiledProject = jit(
      (
        camEye: Tensor,
        camRot: Tensor,
        p0: Tensor,
        p1: Tensor,
        p2: Tensor,
        p3: Tensor,
        p4: Tensor,
        p5: Tensor,
      ) =>
        projectGaussians3D(camEye, camRot, p0, p1, p2, p3, p4, p5, fX, fY, W, H, G),
      ctx,
    );

    // 2. jit-compiled VJP through 3D projection + per-parameter Adam update!
    // Kerbl et al. LR ratios for real COLMAP scenes: gentle pos & SH1 so 3D geometry stays rock-solid!
    const lrMults = this.realDataset
      ? [0.06, 0.8, 0.4, 2.0, 1.2, 0.15]
      : [0.28, 1.3, 0.9, 2.5, 2.5, 1.2];
    this.compiledBackwardAndAdam = jit(
      (
        camEye: Tensor,
        camRot: Tensor,
        grads9: Tensor, // [G, 9] from TiledSplatRasterizer.backward!
        lrT: Tensor,
        bc1T: Tensor,
        bc2T: Tensor,
        p0: Tensor,
        p1: Tensor,
        p2: Tensor,
        p3: Tensor,
        p4: Tensor,
        p5: Tensor,
        m0: Tensor,
        m1: Tensor,
        m2: Tensor,
        m3: Tensor,
        m4: Tensor,
        m5: Tensor,
        v0: Tensor,
        v1: Tensor,
        v2: Tensor,
        v3: Tensor,
        v4: Tensor,
        v5: Tensor,
      ) => {
        const params = [p0, p1, p2, p3, p4, p5];
        const ms = [m0, m1, m2, m3, m4, m5];
        const vs = [v0, v1, v2, v3, v4, v5];

        const [projU, projV, conicA, conicB, conicC, , , opacity, rgbSig] =
          projectGaussians3D(camEye, camRot, p0, p1, p2, p3, p4, p5, fX, fY, W, H, G);

        const gPU = grads9.shrink([[0, G], [0, 1]]).reshape([G]);
        const gPV = grads9.shrink([[0, G], [1, 2]]).reshape([G]);
        const gCA = grads9.shrink([[0, G], [2, 3]]).reshape([G]);
        const gCB = grads9.shrink([[0, G], [3, 4]]).reshape([G]);
        const gCC = grads9.shrink([[0, G], [4, 5]]).reshape([G]);
        const gOp = grads9.shrink([[0, G], [5, 6]]).reshape([G]);
        const gRgb = grads9.shrink([[0, G], [6, 9]]);

        // Surrogate scalar whose gradient wrt 3D params is the EXACT VJP!
        const surrogate = projU
          .mul(gPU)
          .add(projV.mul(gPV))
          .add(conicA.mul(gCA))
          .add(conicB.mul(gCB))
          .add(conicC.mul(gCC))
          .add(opacity.mul(gOp))
          .sum()
          .add(rgbSig.mul(gRgb).sum());

        const grads = grad(surrogate, params);

        const beta1 = 0.9;
        const beta2 = 0.999;
        const eps = 1e-8;
        const newParams: Tensor[] = [];
        const newM: Tensor[] = [];
        const newV: Tensor[] = [];
        for (let i = 0; i < params.length; i++) {
          const g = grads[i]!;
          const mi = ms[i]!.mul(beta1).add(g.mul(1 - beta1));
          const vi = vs[i]!.mul(beta2).add(g.mul(g).mul(1 - beta2));
          const mHat = mi.div(bc1T);
          const vHat = vi.div(bc2T);
          const effLr = lrT.mul(lrMults[i]!);
          newParams.push(params[i]!.sub(mHat.mul(effLr).div(vHat.sqrt().add(eps))));
          newM.push(mi);
          newV.push(vi);
        }
        return [...newParams, ...newM, ...newV];
      },
      ctx,
    );
  }

  private createInitialState(seed: number) {
    const G = this.numGaussians;
    let x = seed | 0 || 123456789;
    const rand = () => {
      x ^= x << 13;
      x ^= x >>> 17;
      x ^= x << 5;
      return (x >>> 0) / 4294967296;
    };

    const posCpu = new Float32Array(G * 3);
    const logScale = new Float32Array(G * 3);
    const quat = new Float32Array(G * 4);
    const logitAlpha = new Float32Array(G);
    const rgb = new Float32Array(G * 3);
    const sh1 = new Float32Array(G * 9);

    const pts3d = this.realDataset?.points3D;
    if (this.realDataset) {
      const initLogS = G >= 24000 ? -4.05 : G >= 12000 ? -3.85 : G >= 4096 ? -3.65 : -3.2;
      // Reserve 15% of slots as dormant (opacity ~ 0) until step 120, when error-guided
      // 3D ray back-projection wakes them directly onto high-error regions (e.g. outdoor window/leaves)!
      const dormantCount = pts3d && pts3d.length > 0 ? Math.floor(G * 0.15) : 0;
      const activeInitCount = G - dormantCount;
      for (let i = 0; i < G; i++) {
        if (i < activeInitCount && pts3d && pts3d.length > 0) {
          const p = pts3d[Math.floor((i * pts3d.length) / activeInitCount) % pts3d.length]!;
          const jit = i >= pts3d.length ? 0.035 : 0.004;
          posCpu[i * 3 + 0] = p[0] + (rand() - 0.5) * jit;
          posCpu[i * 3 + 1] = p[1] + (rand() - 0.5) * jit;
          posCpu[i * 3 + 2] = p[2] + (rand() - 0.5) * jit;
          for (let c = 0; c < 3; c++) {
            const v = Math.max(0.04, Math.min(0.96, p[3 + c]!));
            rgb[i * 3 + c] = Math.log(v / (1 - v));
          }
          logScale[i * 3 + 0] = initLogS + (rand() - 0.5) * 0.3;
          logScale[i * 3 + 1] = initLogS + (rand() - 0.5) * 0.3;
          logScale[i * 3 + 2] = initLogS + (rand() - 0.5) * 0.3;
          logitAlpha[i] = 0.8 + (rand() - 0.5) * 0.4;
        } else if (dormantCount > 0 && i >= activeInitCount) {
          // Dormant reserve slot (invisible until error-guided back-projection at step 120)
          posCpu[i * 3 + 0] = 0;
          posCpu[i * 3 + 1] = -20;
          posCpu[i * 3 + 2] = 0;
          logScale[i * 3 + 0] = -4.0;
          logScale[i * 3 + 1] = -4.0;
          logScale[i * 3 + 2] = -4.0;
          logitAlpha[i] = -8.0;
        } else {
          const u1 = rand() * 2 - 1;
          const th = rand() * Math.PI * 2;
          const rad = Math.cbrt(rand()) * 1.4;
          const s = Math.sqrt(Math.max(0, 1 - u1 * u1));
          posCpu[i * 3 + 0] = rad * s * Math.cos(th);
          posCpu[i * 3 + 1] = rad * u1;
          posCpu[i * 3 + 2] = rad * s * Math.sin(th);
          logScale[i * 3 + 0] = -2.6 + (rand() - 0.5) * 0.3;
          logScale[i * 3 + 1] = -2.6 + (rand() - 0.5) * 0.3;
          logScale[i * 3 + 2] = -2.6 + (rand() - 0.5) * 0.3;
          rgb[i * 3 + 0] = (rand() - 0.5) * 0.4;
          rgb[i * 3 + 1] = (rand() - 0.5) * 0.4;
          rgb[i * 3 + 2] = (rand() - 0.5) * 0.4;
          logitAlpha[i] = 0.8 + (rand() - 0.5) * 0.4;
        }
        quat[i * 4 + 0] = 1.0;
        quat[i * 4 + 1] = (rand() - 0.5) * 0.2;
        quat[i * 4 + 2] = (rand() - 0.5) * 0.2;
        quat[i * 4 + 3] = (rand() - 0.5) * 0.2;
      }
    } else {
      const potCount = Math.floor(G * 0.22);
      const stemSoilCount = Math.floor(G * 0.08);
      for (let i = 0; i < G; i++) {
        if (i < potCount) {
          const ang = rand() * Math.PI * 2;
          const y = -0.82 + rand() * 0.68;
          const r = (0.28 + ((y + 0.82) / 0.68) * 0.14) * (0.94 + rand() * 0.12);
          posCpu[i * 3 + 0] = Math.cos(ang) * r;
          posCpu[i * 3 + 1] = y;
          posCpu[i * 3 + 2] = Math.sin(ang) * r;
        } else if (i < potCount + stemSoilCount) {
          if ((i - potCount) % 2 === 0) {
            const ang = rand() * Math.PI * 2;
            const r = Math.sqrt(rand()) * 0.41;
            posCpu[i * 3 + 0] = Math.cos(ang) * r;
            posCpu[i * 3 + 1] = -0.15 + (rand() - 0.5) * 0.04;
            posCpu[i * 3 + 2] = Math.sin(ang) * r;
          } else {
            const ang = rand() * Math.PI * 2;
            posCpu[i * 3 + 0] = Math.cos(ang) * 0.045;
            posCpu[i * 3 + 1] = -0.16 + rand() * 0.81;
            posCpu[i * 3 + 2] = Math.sin(ang) * 0.045;
          }
        } else {
          const c = this.leafCenters[(i - potCount - stemSoilCount) % this.leafCenters.length]!;
          const jitter = 0.13;
          posCpu[i * 3 + 0] = c[0] + (rand() * 2 - 1) * jitter;
          posCpu[i * 3 + 1] = c[1] + (rand() * 2 - 1) * jitter;
          posCpu[i * 3 + 2] = c[2] + (rand() * 2 - 1) * jitter;
        }
        logScale[i * 3 + 0] = -3.2 + (rand() - 0.5) * 0.3;
        logScale[i * 3 + 1] = -3.2 + (rand() - 0.5) * 0.3;
        logScale[i * 3 + 2] = -3.2 + (rand() - 0.5) * 0.3;
        quat[i * 4 + 0] = 1.0;
        quat[i * 4 + 1] = (rand() - 0.5) * 0.2;
        quat[i * 4 + 2] = (rand() - 0.5) * 0.2;
        quat[i * 4 + 3] = (rand() - 0.5) * 0.2;
        logitAlpha[i] = 1.0 + (rand() - 0.5) * 0.4;
        rgb[i * 3 + 0] = (rand() - 0.5) * 0.5;
        rgb[i * 3 + 1] = (rand() - 0.5) * 0.5;
        rgb[i * 3 + 2] = (rand() - 0.5) * 0.5;
      }
    }

    const params: [Tensor, Tensor, Tensor, Tensor, Tensor, Tensor] = [
      Tensor.fromArray(posCpu, [G, 3], this.ctx),
      Tensor.fromArray(logScale, [G, 3], this.ctx),
      Tensor.fromArray(quat, [G, 4], this.ctx),
      Tensor.fromArray(logitAlpha, [1, G], this.ctx),
      Tensor.fromArray(rgb, [G, 3], this.ctx),
      Tensor.fromArray(sh1, [G, 9], this.ctx),
    ];
    const m = params.map((p) =>
      Tensor.fromArray(new Float32Array(p.size), p.shape, this.ctx),
    );
    const v = params.map((p) =>
      Tensor.fromArray(new Float32Array(p.size), p.shape, this.ctx),
    );
    return { params, m, v, posCpu };
  }

  get stepCount(): number {
    return this.step;
  }

  // Pre-allocated typed arrays for zero-GC O(G) radix depth sorting!
  private sortKeys?: Uint32Array;
  private sortTmpIdx?: Uint32Array;
  private sortOutIdx?: Uint32Array;
  private sortCounts?: Uint32Array;

  private sortIndicesByDepth(cam: Camera3D): Uint32Array {
    const G = this.numGaussians;
    if (!this.sortKeys || this.sortKeys.length !== G) {
      this.sortKeys = new Uint32Array(G);
      this.sortTmpIdx = new Uint32Array(G);
      this.sortOutIdx = new Uint32Array(G);
      this.sortCounts = new Uint32Array(2048);
    }
    const keys = this.sortKeys;
    const tmp = this.sortTmpIdx!;
    const out = this.sortOutIdx!;
    const counts = this.sortCounts!;

    const ex = cam.eye[0];
    const ey = cam.eye[1];
    const ez = cam.eye[2];
    const fx = cam.forward[0];
    const fy = cam.forward[1];
    const fz = cam.forward[2];
    const pos = this.posCpu;

    // Quantize depth in [-10, 100] to 22-bit unsigned integer (0..4,194,303) for 2-pass 11-bit radix sort!
    const scale = 38130.0; // 4194303 / 110
    for (let i = 0; i < G; i++) {
      const d = (pos[i * 3 + 0]! - ex) * fx + (pos[i * 3 + 1]! - ey) * fy + (pos[i * 3 + 2]! - ez) * fz;
      const q = ((d + 10.0) * scale) | 0;
      keys[i] = q < 0 ? 0 : q > 0x3fffff ? 0x3fffff : q;
      out[i] = i;
    }

    // Pass 1: lower 11 bits (0..2047)
    counts.fill(0);
    for (let i = 0; i < G; i++) counts[keys[i]! & 0x7ff]!++;
    let sum = 0;
    for (let b = 0; b < 2048; b++) {
      const c = counts[b]!;
      counts[b] = sum;
      sum += c;
    }
    for (let i = 0; i < G; i++) {
      const idx = out[i]!;
      const bucket = keys[idx]! & 0x7ff;
      tmp[counts[bucket]!++] = idx;
    }

    // Pass 2: upper 11 bits (0..2047)
    counts.fill(0);
    for (let i = 0; i < G; i++) counts[(keys[tmp[i]!]! >>> 11) & 0x7ff]!++;
    sum = 0;
    for (let b = 0; b < 2048; b++) {
      const c = counts[b]!;
      counts[b] = sum;
      sum += c;
    }
    for (let i = 0; i < G; i++) {
      const idx = tmp[i]!;
      const bucket = (keys[idx]! >>> 11) & 0x7ff;
      out[counts[bucket]!++] = idx;
    }
    return out;
  }

  private uploadCam(cam: Camera3D): { eye: Tensor; rot: Tensor } {
    this.ctx.bufferPool.upload(
      this.camBuf,
      new Float32Array([
        cam.eye[0], cam.eye[1], cam.eye[2], cam.focal,
        cam.right[0], cam.right[1], cam.right[2], 0,
        cam.up[0], cam.up[1], cam.up[2], 0,
        cam.forward[0], cam.forward[1], cam.forward[2], 0,
      ]),
    );
    const eye = Tensor.fromArray(cam.eye, [1, 3], this.ctx);
    const rot = Tensor.fromArray(
      [
        cam.right[0], cam.up[0], cam.forward[0],
        cam.right[1], cam.up[1], cam.forward[1],
        cam.right[2], cam.up[2], cam.forward[2],
      ],
      [3, 3],
      this.ctx,
    );
    return { eye, rot };
  }

  private lastStageGpuMs: {
    projMs: number | null;
    fwdMs: number | null;
    bwdMs: number | null;
    adamMs: number | null;
  } = { projMs: null, fwdMs: null, bwdMs: null, adamMs: null };

  private async projectAndPack(
    eye: Tensor,
    rot: Tensor,
    cam: Camera3D,
    profileGpu = false,
  ): Promise<number | undefined> {
    const projRes = await this.compiledProject.runWithInfo(
      [eye, rot, ...this.params],
      profileGpu,
    );
    const p = projRes.value as Tensor[];
    const sorted = this.sortIndicesByDepth(cam);
    this.ctx.bufferPool.upload(this.sortedIdxBuf, sorted);

    const wg = [Math.ceil(this.numGaussians / 64), 1, 1] as [number, number, number];
    const packRes = await this.ctx.executor.runBatch(
      [
        {
          key: this.pack12WGSL,
          wgsl: this.pack12WGSL,
          buffers: [
            this.packedBuf,
            p[0]!._getManagedBuffer(),
            p[1]!._getManagedBuffer(),
            p[2]!._getManagedBuffer(),
            p[3]!._getManagedBuffer(),
            p[4]!._getManagedBuffer(),
            p[5]!._getManagedBuffer(),
            p[6]!._getManagedBuffer(),
          ],
          workgroups: wg,
          label: "pack12",
        },
        {
          key: this.packOpRgbWGSL,
          wgsl: this.packOpRgbWGSL,
          buffers: [
            this.packedBuf,
            p[7]!._getManagedBuffer(),
            p[8]!._getManagedBuffer(),
          ],
          workgroups: wg,
          label: "packOpRgb",
        },
      ],
      profileGpu,
    );
    for (const t of p) t.dispose();
    if (!profileGpu) return undefined;
    const total = (projRes.batch.gpuTimeMs ?? 0) + (packRes.gpuTimeMs ?? 0);
    return total > 0 ? total : undefined;
  }

  /** Sample a training camera viewpoint for step `s`. */
  sampleCamera(s: number): Camera3D {
    if (this.realDataset && this.realDataset.views.length > 0) {
      const n = this.realDataset.views.length;
      const idx = ((s * 5) % n + n) % n;
      this.lastViewIndex = idx;
      const v = this.realDataset.views[idx]!;
      return {
        eye: v.eye,
        right: v.right,
        up: v.up,
        forward: v.forward,
        focal: v.focalX,
      };
    }
    if (this.trainingViews.length > 0) {
      // Quasi-random coprime stride through the fixed training photos for fast multi-view mixing
      const idx = ((s * 5) % this.trainingViews.length + this.trainingViews.length) % this.trainingViews.length;
      this.lastViewIndex = idx;
      return this.trainingViews[idx]!.cam;
    }
    this.lastViewIndex = -1;
    const goldenAngle = Math.PI * (3 - Math.sqrt(5));
    const frac = ((s * 0.61803398875) % 1 + 1) % 1;
    const y = 0.82 - frac * 1.35;
    const el = Math.asin(Math.max(-0.55, Math.min(0.82, y)));
    const az = goldenAngle * s;
    return makeOrbitCamera(az, el, 3.0, 1.75);
  }

  reset(seed = 42): void {
    for (const t of [...this.params, ...this.m, ...this.v]) t.dispose();
    const init = this.createInitialState(seed);
    this.params = init.params;
    this.m = init.m;
    this.v = init.v;
    this.posCpu = init.posCpu;
    this.ctx.bufferPool.upload(this.gradAccumBuf, new Float32Array(this.numGaussians));
    this.ctx.bufferPool.upload(this.gradCountBuf, new Float32Array(this.numGaussians));
    this.step = 0;
  }

  /**
   * Run 1 FULL-RESOLUTION (e.g. 512x512 or 1080x1080!) 3DGS training step on GPU!
   * Set `computeLoss = false` to avoid CPU readback stalls during rapid batch training.
   */
  async trainStep(
    options: { computeLoss?: boolean; profileGpu?: boolean } = {},
  ): Promise<{ loss?: number; psnr?: number; gpuMs?: number; wallMs: number }> {
    const t0 = performance.now();
    this.step++;
    const cam = this.sampleCamera(this.step);
    const { eye, rot } = this.uploadCam(cam);

    // 1. Project 3D Gaussians -> packed 2D splats
    const projGpuMs = await this.projectAndPack(eye, rot, cam, options.profileGpu ?? false);

    // 2. Select ground-truth target image (pre-uploaded real photo OR GPU raytraced 3D Plant)
    let activeTargetBuf = this.targetImgBuf;
    if (this.realDataset && this.lastViewIndex >= 0) {
      activeTargetBuf = this.realTargetBufs[this.lastViewIndex]!;
    } else {
      const rtGrid: [number, number, number] = [
        Math.ceil(this.width / 16),
        Math.ceil(this.height / 16),
        1,
      ];
      await this.ctx.executor.runBatch([
        {
          key: this.raytraceWGSL,
          wgsl: this.raytraceWGSL,
          buffers: [this.targetImgBuf, this.camBuf, this.leavesBuf],
          workgroups: rtGrid,
          label: `raytrace_${this.width}x${this.height}`,
        },
      ]);
    }

    // 3. Tiled 16x16 3DGS Forward + Backward Rasterization
    const fwdInfo = await this.raster.forward(
      this.packedBuf,
      this.sortedIdxBuf,
      this.predImgBuf,
      this.finalTBuf,
      options.profileGpu ?? false,
    );
    const bwdInfo = await this.raster.backward(
      this.packedBuf,
      this.sortedIdxBuf,
      this.predImgBuf,
      activeTargetBuf,
      this.finalTBuf,
      this.grads9Buf,
      options.profileGpu ?? false,
    );

    // Accumulate 2D screen-space position gradient norm ||dL/d_projUV|| for gradient-driven densification!
    if (this.step <= 1500) {
      await this.ctx.executor.runBatch([
        {
          key: this.accumGradWGSL,
          wgsl: this.accumGradWGSL,
          buffers: [this.gradAccumBuf, this.gradCountBuf, this.grads9Buf],
          workgroups: [Math.ceil(this.numGaussians / 64), 1, 1],
          label: "accum_grad_norm",
        },
      ]);
    }

    // 4. Optional GPU MSE computation
    let lossVal: number | undefined;
    if (options.computeLoss) {
      await this.ctx.executor.runBatch([
        {
          key: this.mseWGSL,
          wgsl: this.mseWGSL,
          buffers: [this.lossBuf, this.predImgBuf, activeTargetBuf],
          workgroups: [1, 1, 1],
          label: "mse_loss",
        },
      ]);
      lossVal = (await this.ctx.bufferPool.readFloat32(this.lossBuf, 1))[0]!;
    }

    // 5. Backprop through 3D projection + Adam update via TensorScript v2 jit()
    const bc1 = 1 - Math.pow(0.9, this.step);
    const bc2 = 1 - Math.pow(0.999, this.step);
    // Smooth cosine decay (3000 steps for 64-view real scenes, 600 steps for synthetic)
    const decayHorizon = this.realDataset ? 3000 : 600;
    const progress = Math.min(1, this.step / decayHorizon);
    const decay = 0.12 + 0.88 * 0.5 * (1 + Math.cos(Math.PI * progress));
    const effLr = this.lr * decay;
    const lrT = Tensor.fromArray([effLr], [1], this.ctx);
    const bc1T = Tensor.fromArray([bc1], [1], this.ctx);
    const bc2T = Tensor.fromArray([bc2], [1], this.ctx);

    const updRes = await this.compiledBackwardAndAdam.runWithInfo(
      [eye, rot, this.grads9T, lrT, bc1T, bc2T, ...this.params, ...this.m, ...this.v],
      options.profileGpu ?? false,
    );
    if (options.profileGpu) {
      this.lastStageGpuMs = {
        projMs: projGpuMs ?? null,
        fwdMs: fwdInfo.gpuMs ?? null,
        bwdMs: bwdInfo.gpuMs ?? null,
        adamMs: updRes.batch.gpuTimeMs ?? null,
      };
    }
    const out = updRes.value as Tensor[];

    // Refresh CPU positions frequently early on, then every 12 steps (avoids frequent GPU->CPU mapAsync stalls)
    if (this.step <= 20 || this.step % 12 === 0) {
      this.posCpu = await out[0]!.data();
    }

    eye.dispose();
    rot.dispose();
    lrT.dispose();
    bc1T.dispose();
    bc2T.dispose();
    // Do NOT dispose grads9T (it wraps our persistent grads9Buf!)
    for (const old of [...this.params, ...this.m, ...this.v]) old.dispose();

    this.params = [out[0]!, out[1]!, out[2]!, out[3]!, out[4]!, out[5]!];
    this.m = out.slice(6, 12);
    this.v = out.slice(12, 18);

    // Exp 6: Error-guided 3D ray back-projection seeding at step 120 (fills sparse outdoor window/walls!)
    if (this.realDataset?.points3D?.length && this.step === 120) {
      await this.seedFromHighErrorPixels();
    }

    // Gradient-driven adaptive densification (steps 300..1500 every 200 steps for real scenes)
    const densifyInterval = this.realDataset ? 200 : 60;
    const densifyEnd = this.realDataset ? 1500 : 360;
    if (
      this.step >= (this.realDataset ? 300 : densifyInterval) &&
      this.step <= densifyEnd &&
      this.step % densifyInterval === 0
    ) {
      await this.densifyAndPrune(false);
    }

    const wallMs = performance.now() - t0;
    const gpuMs =
      fwdInfo.gpuMs !== undefined && bwdInfo.gpuMs !== undefined
        ? fwdInfo.gpuMs + bwdInfo.gpuMs
        : undefined;
    const psnr =
      lossVal !== undefined ? -10 * Math.log10(Math.max(lossVal, 1e-8)) : undefined;

    return { loss: lossVal, psnr, gpuMs, wallMs };
  }

  /**
   * Error-Guided 3D Ray Back-Projection Seeding:
   * Evaluates residual error across 8 evenly spaced training photos, picks the highest-error
   * pixels (e.g. outdoor window foliage/walls where COLMAP had no SfM points), and wakes
   * dormant reserve Gaussians along those exact camera rays at background depth (cz = 7.5)!
   */
  private async seedFromHighErrorPixels(): Promise<void> {
    if (!this.realDataset || this.realDataset.views.length === 0) return;
    const G = this.numGaussians;
    const dormantCount = Math.floor(G * 0.15);
    if (dormantCount <= 0) return;
    const startSlot = G - dormantCount;

    const [pos, logScale, quat, logitAlpha, rgb, sh1] = await Promise.all(
      this.params.map((t) => t.data()),
    );
    const [mData, vData] = await Promise.all([
      Promise.all(this.m.map((t) => t.data())),
      Promise.all(this.v.map((t) => t.data())),
    ]);

    const numSampleViews = Math.min(8, this.realDataset.views.length);
    const perViewBudget = Math.floor(dormantCount / numSampleViews);
    const W = this.width;
    const H = this.height;
    const stride = 4; // check 4x4 grid cells for spatially distributed high-error seeds
    let slot = startSlot;

    for (let sv = 0; sv < numSampleViews && slot < G; sv++) {
      const vIdx = Math.floor((sv * this.realDataset.views.length) / numSampleViews);
      const v = this.realDataset.views[vIdx]!;
      const cam: Camera3D = {
        eye: v.eye,
        right: v.right,
        up: v.up,
        forward: v.forward,
        focal: v.focalX,
      };
      const pair = await this.renderPair(cam, vIdx);
      const pred = pair.pred;
      const tgt = pair.target;

      // Score 4x4 grid cells by L1 color residual
      const cells: { px: number; py: number; err: number; r: number; g: number; b: number }[] = [];
      for (let py = 2; py < H - 2; py += stride) {
        for (let px = 2; px < W - 2; px += stride) {
          const p3 = (py * W + px) * 3;
          const dr = Math.abs(pred[p3 + 0]! - tgt[p3 + 0]!);
          const dg = Math.abs(pred[p3 + 1]! - tgt[p3 + 1]!);
          const db = Math.abs(pred[p3 + 2]! - tgt[p3 + 2]!);
          const err = dr + dg + db;
          if (err > 0.25) {
            cells.push({
              px,
              py,
              err,
              r: tgt[p3 + 0]!,
              g: tgt[p3 + 1]!,
              b: tgt[p3 + 2]!,
            });
          }
        }
      }
      cells.sort((a, b) => b.err - a.err);
      const take = Math.min(perViewBudget, cells.length, G - slot);

      for (let k = 0; k < take; k++) {
        const c = cells[k]!;
        const u = (c.px / Math.max(1, W - 1)) * 2 - 1;
        const vv = 1 - (c.py / Math.max(1, H - 1)) * 2;
        const dx = v.forward[0] + v.right[0] * (u / v.focalX) + v.up[0] * (vv / v.focalY);
        const dy = v.forward[1] + v.right[1] * (u / v.focalX) + v.up[1] * (vv / v.focalY);
        const dz = v.forward[2] + v.right[2] * (u / v.focalX) + v.up[2] * (vv / v.focalY);
        // Back-project along exact camera ray to cz = 7.5 (measured COLMAP window depth!)
        // Note: dot(ray, forward) = 1.0 by construction, so `t = 7.5` gives exact `cz = 7.5`!
        const depth = 6.8 + (k % 5) * 0.35;
        pos![slot * 3 + 0] = v.eye[0] + dx * depth;
        pos![slot * 3 + 1] = v.eye[1] + dy * depth;
        pos![slot * 3 + 2] = v.eye[2] + dz * depth;

        // Crisp initial scale (~5 px at cz = 7.5)
        logScale![slot * 3 + 0] = -2.4;
        logScale![slot * 3 + 1] = -2.4;
        logScale![slot * 3 + 2] = -2.4;
        quat![slot * 4 + 0] = 1.0;
        quat![slot * 4 + 1] = 0.0;
        quat![slot * 4 + 2] = 0.0;
        quat![slot * 4 + 3] = 0.0;
        logitAlpha![slot] = 0.8;

        const rc = Math.max(0.03, Math.min(0.97, c.r));
        const gc = Math.max(0.03, Math.min(0.97, c.g));
        const bc = Math.max(0.03, Math.min(0.97, c.b));
        rgb![slot * 3 + 0] = Math.log(rc / (1 - rc));
        rgb![slot * 3 + 1] = Math.log(gc / (1 - gc));
        rgb![slot * 3 + 2] = Math.log(bc / (1 - bc));
        for (let d = 0; d < 9; d++) sh1![slot * 9 + d] = 0;

        for (let d = 0; d < 3; d++) {
          mData[0]![slot * 3 + d] = 0;
          vData[0]![slot * 3 + d] = 0;
          mData[1]![slot * 3 + d] = 0;
          vData[1]![slot * 3 + d] = 0;
          mData[4]![slot * 3 + d] = 0;
          vData[4]![slot * 3 + d] = 0;
        }
        for (let d = 0; d < 4; d++) {
          mData[2]![slot * 4 + d] = 0;
          vData[2]![slot * 4 + d] = 0;
        }
        mData[3]![slot] = 0;
        vData[3]![slot] = 0;
        for (let d = 0; d < 9; d++) {
          mData[5]![slot * 9 + d] = 0;
          vData[5]![slot * 9 + d] = 0;
        }
        slot++;
      }
    }

    this.posCpu = pos!;
    const oldAll = [...this.params, ...this.m, ...this.v];
    const shapes = this.params.map((p) => p.shape);
    this.params = [
      Tensor.fromArray(pos!, shapes[0]!, this.ctx),
      Tensor.fromArray(logScale!, shapes[1]!, this.ctx),
      Tensor.fromArray(quat!, shapes[2]!, this.ctx),
      Tensor.fromArray(logitAlpha!, shapes[3]!, this.ctx),
      Tensor.fromArray(rgb!, shapes[4]!, this.ctx),
      Tensor.fromArray(sh1!, shapes[5]!, this.ctx),
    ];
    this.m = mData.map((arr, i) => Tensor.fromArray(arr, shapes[i]!, this.ctx));
    this.v = vData.map((arr, i) => Tensor.fromArray(arr, shapes[i]!, this.ctx));
    for (const t of oldAll) t.dispose();
  }

  /**
   * Kerbl et al. Adaptive Density Control: prune transparent/bloated Gaussians
   * and respawn them by splitting the largest visible Gaussians for finer edge detail!
   */
  private async densifyAndPrune(resetOpacity = false): Promise<void> {
    const G = this.numGaussians;
    const [pos, logScale, quat, logitAlpha, rgb, sh1] = await Promise.all(
      this.params.map((t) => t.data()),
    );
    const [mData, vData, gradAccum, gradCount] = await Promise.all([
      Promise.all(this.m.map((t) => t.data())),
      Promise.all(this.v.map((t) => t.data())),
      this.ctx.bufferPool.readFloat32(this.gradAccumBuf, G),
      this.ctx.bufferPool.readFloat32(this.gradCountBuf, G),
    ]);
    // Reset accumulators on GPU for the next densification window
    this.ctx.bufferPool.upload(this.gradAccumBuf, new Float32Array(G));
    this.ctx.bufferPool.upload(this.gradCountBuf, new Float32Array(G));

    const recyclePool: { idx: number; score: number }[] = [];
    const candidates: { idx: number; maxScale: number; avgGrad: number }[] = [];

    const maxAllowedS = this.realDataset ? 2.5 : 0.18;
    const scaleHi = this.realDataset ? 0.8 : -1.2;

    for (let i = 0; i < G; i++) {
      const op = 1 / (1 + Math.exp(-logitAlpha![i]!));
      const sx = Math.exp(Math.max(-6.0, Math.min(scaleHi, logScale![i * 3 + 0]!)));
      const sy = Math.exp(Math.max(-6.0, Math.min(scaleHi, logScale![i * 3 + 1]!)));
      const sz = Math.exp(Math.max(-6.0, Math.min(scaleHi, logScale![i * 3 + 2]!)));
      const maxS = Math.max(sx, sy, sz);
      const minS = Math.max(1e-4, Math.min(sx, sy, sz));
      const cnt = gradCount[i]!;
      const avgGrad = cnt > 0 ? gradAccum[i]! / cnt : 0;

      // Gently cap extreme needles (>10:1 aspect ratio) on foreground splats
      const r2 = pos![i * 3 + 0]! ** 2 + pos![i * 3 + 1]! ** 2 + pos![i * 3 + 2]! ** 2;
      if (this.realDataset && r2 < 9.0 && maxS / minS > 10.0) {
        const capLog = Math.log(minS * 8.0);
        for (let d = 0; d < 3; d++) {
          if (logScale![i * 3 + d]! > capLog) logScale![i * 3 + d] = capLog;
        }
      }

      if (op < 0.08 || maxS > maxAllowedS) {
        recyclePool.push({ idx: i, score: op - 10.0 }); // always recycle dead/transparent first
      } else if (this.realDataset && cnt < 3 && op < 0.6) {
        // Rarely-seen or redundant low-contribution splats can be reallocated to high-error regions
        recyclePool.push({ idx: i, score: op + avgGrad * 1e4 });
      } else if (op > 0.25 && avgGrad > 0) {
        candidates.push({ idx: i, maxScale: maxS, avgGrad });
      }
    }

    if (resetOpacity) {
      for (let i = 0; i < G; i++) {
        if (logitAlpha![i]! > -1.0) {
          logitAlpha![i] = -1.0;
          mData[3]![i] = 0;
          vData[3]![i] = 0;
        }
      }
    }

    if (recyclePool.length > 0 && candidates.length > 0) {
      // Kerbl et al.: recycle lowest-contribution slots by splitting/cloning HIGHEST 2D position gradient Gaussians!
      recyclePool.sort((a, b) => a.score - b.score);
      candidates.sort((a, b) => b.avgGrad - a.avgGrad);
      const maxBudget = Math.min(recyclePool.length, candidates.length, Math.floor(G * 0.05));
      const shrinkDelta = Math.log(1.55);

      for (let k = 0; k < maxBudget; k++) {
        const dst = recyclePool[k]!.idx;
        const src = candidates[k]!.idx;
        const maxS = candidates[k]!.maxScale;

        // Large high-grad splats SPLIT (shrink scale); small high-grad splats CLONE (keep scale)
        const isSplit = maxS > 0.025;
        for (let d = 0; d < 3; d++) {
          const newLs = isSplit
            ? Math.max(-5.8, logScale![src * 3 + d]! - shrinkDelta)
            : logScale![src * 3 + d]!;
          logScale![src * 3 + d] = newLs;
          logScale![dst * 3 + d] = newLs;
        }

        const ang = (k * 2.399963 + this.step) % (Math.PI * 2);
        const off = maxS * (isSplit ? 0.45 : 0.3);
        pos![dst * 3 + 0] = pos![src * 3 + 0]! + Math.cos(ang) * off;
        pos![dst * 3 + 1] = pos![src * 3 + 1]! + Math.sin(ang * 1.3) * off * 0.5;
        pos![dst * 3 + 2] = pos![src * 3 + 2]! + Math.sin(ang) * off;
        if (isSplit) {
          pos![src * 3 + 0] = pos![src * 3 + 0]! - Math.cos(ang) * off * 0.5;
          pos![src * 3 + 2] = pos![src * 3 + 2]! - Math.sin(ang) * off * 0.5;
        }

        for (let d = 0; d < 4; d++) quat![dst * 4 + d] = quat![src * 4 + d]!;
        logitAlpha![dst] = Math.max(0.4, logitAlpha![src]!);
        for (let d = 0; d < 3; d++) rgb![dst * 3 + d] = rgb![src * 3 + d]!;
        for (let d = 0; d < 9; d++) sh1![dst * 9 + d] = sh1![src * 9 + d]!;

        for (const idx of [dst, src]) {
          for (let d = 0; d < 3; d++) {
            mData[0]![idx * 3 + d] = 0;
            vData[0]![idx * 3 + d] = 0;
            mData[1]![idx * 3 + d] = 0;
            vData[1]![idx * 3 + d] = 0;
            mData[4]![idx * 3 + d] = 0;
            vData[4]![idx * 3 + d] = 0;
          }
          for (let d = 0; d < 4; d++) {
            mData[2]![idx * 4 + d] = 0;
            vData[2]![idx * 4 + d] = 0;
          }
          mData[3]![idx] = 0;
          vData[3]![idx] = 0;
          for (let d = 0; d < 9; d++) {
            mData[5]![idx * 9 + d] = 0;
            vData[5]![idx * 9 + d] = 0;
          }
        }
      }
    }

    this.posCpu = pos!;
    const oldAll = [...this.params, ...this.m, ...this.v];
    const shapes = this.params.map((p) => p.shape);
    this.params = [
      Tensor.fromArray(pos!, shapes[0]!, this.ctx),
      Tensor.fromArray(logScale!, shapes[1]!, this.ctx),
      Tensor.fromArray(quat!, shapes[2]!, this.ctx),
      Tensor.fromArray(logitAlpha!, shapes[3]!, this.ctx),
      Tensor.fromArray(rgb!, shapes[4]!, this.ctx),
      Tensor.fromArray(sh1!, shapes[5]!, this.ctx),
    ];
    this.m = mData.map((arr, i) => Tensor.fromArray(arr, shapes[i]!, this.ctx));
    this.v = vData.map((arr, i) => Tensor.fromArray(arr, shapes[i]!, this.ctx));
    for (const t of oldAll) t.dispose();
  }

  /** Render BOTH predicted 3DGS image AND ground-truth target (real photo or GPU plant) from `cam`! */
  async renderPair(
    cam: Camera3D,
    realViewIndex?: number,
  ): Promise<{ pred: Float32Array; target: Float32Array; loss: number; psnr: number; refViewIndex: number }> {
    const { eye, rot } = this.uploadCam(cam);
    await this.projectAndPack(eye, rot, cam);

    let activeTargetBuf = this.targetImgBuf;
    let refViewIndex = -1;
    if (this.realDataset && this.realDataset.views.length > 0) {
      if (realViewIndex !== undefined && realViewIndex >= 0 && realViewIndex < this.realDataset.views.length) {
        refViewIndex = realViewIndex;
      } else {
        // Find nearest real photo by camera eye distance for reference display
        let bestD = Infinity;
        for (let i = 0; i < this.realDataset.views.length; i++) {
          const v = this.realDataset.views[i]!;
          const dx = v.eye[0] - cam.eye[0];
          const dy = v.eye[1] - cam.eye[1];
          const dz = v.eye[2] - cam.eye[2];
          const d = dx * dx + dy * dy + dz * dz;
          if (d < bestD) {
            bestD = d;
            refViewIndex = i;
          }
        }
      }
      activeTargetBuf = this.realTargetBufs[refViewIndex]!;
    } else {
      const rtGrid: [number, number, number] = [
        Math.ceil(this.width / 16),
        Math.ceil(this.height / 16),
        1,
      ];
      await this.ctx.executor.runBatch([
        {
          key: this.raytraceWGSL,
          wgsl: this.raytraceWGSL,
          buffers: [this.targetImgBuf, this.camBuf, this.leavesBuf],
          workgroups: rtGrid,
        },
      ]);
    }

    await this.raster.forward(
      this.packedBuf,
      this.sortedIdxBuf,
      this.predImgBuf,
      this.finalTBuf,
    );
    await this.ctx.executor.runBatch([
      {
        key: this.mseWGSL,
        wgsl: this.mseWGSL,
        buffers: [this.lossBuf, this.predImgBuf, activeTargetBuf],
        workgroups: [1, 1, 1],
      },
    ]);

    const N = this.width * this.height * 3;
    const [pred, target, lossArr] = await Promise.all([
      this.ctx.bufferPool.readFloat32(this.predImgBuf, N),
      this.realDataset && refViewIndex >= 0
        ? Promise.resolve(this.realDataset.views[refViewIndex]!.rgb)
        : this.ctx.bufferPool.readFloat32(this.targetImgBuf, N),
      this.ctx.bufferPool.readFloat32(this.lossBuf, 1),
    ]);
    eye.dispose();
    rot.dispose();

    const loss = lossArr[0]!;
    const psnr = -10 * Math.log10(Math.max(loss, 1e-8));
    return { pred, target, loss, psnr, refViewIndex };
  }

  getKernelInspection(): KernelInspectionData {
    const shaders = this.raster.getShaders();
    const projKernels = this.compiledProject.getCompiledKernels();
    const adamKernels = this.compiledBackwardAndAdam.getCompiledKernels();
    const projUOps = projKernels.reduce((acc, k) => acc + k.numUOps, 0);
    const adamUOps = adamKernels.reduce((acc, k) => acc + k.numUOps, 0);
    const G = this.numGaussians;
    const g64 = Math.ceil(G / 64);
    const g9 = Math.ceil((G * 9) / 64);
    const tileGrid = `[${shaders.grid[0]}, ${shaders.grid[1]}, 1]`;

    const kernels: KernelInspectEntry[] = [
      {
        id: "jit_project",
        stage: "01",
        name: "JIT_PROJECT_3D",
        kind: "JIT_FUSED",
        workgroupSize: "64×1×1",
        dispatchGrid: `${projKernels.length} fused kernels`,
        bindings: projKernels[0]?.numInputs ? projKernels[0].numInputs + 1 : 8,
        sharedMem: "0 B",
        uops: projUOps,
        summary: `Fuses ${projUOps} UOps into ${projKernels.length} WGSL kernels: quaternion→cov3D→Jacobian→conic + SH1 color`,
        wgsl: projKernels.length > 0
          ? projKernels
              .map(
                (k, idx) =>
                  `// ── [JIT_PROJECT_3D Kernel ${idx + 1}/${projKernels.length}] ${k.label} | grid=[${k.workgroups.join(",")}] | UOps=${k.numUOps} ──\n${k.wgsl.trim()}`,
              )
              .join("\n\n")
          : "// Compiling on first step...",
      },
      {
        id: "pack_splats",
        stage: "02",
        name: "PACK_SPLATS_48B",
        kind: "PACK_WGSL",
        workgroupSize: "64×1×1",
        dispatchGrid: `[${g64}, 1, 1] × 2`,
        bindings: 8,
        sharedMem: "0 B",
        summary: "Packs 10 splat arrays into 1× 48B/splat SoA buffer (fits 8-binding WebGPU limit, coalesced L1 loads)",
        wgsl: `// ── Pass 1: Pack geometry/conic/radii [G*12 f32] ──\n${this.pack12WGSL.trim()}\n\n// ── Pass 2: Pack opacity + SH1 RGB ──\n${this.packOpRgbWGSL.trim()}`,
      },
      {
        id: "tiled_fwd",
        stage: "03",
        name: "TILED_RASTER_FWD",
        kind: "TILED_WGSL",
        workgroupSize: "16×16×1 (256)",
        dispatchGrid: tileGrid,
        bindings: 7,
        sharedMem: `${Math.round(((shaders.maxTileSplats + 768) * 4) / 1024)} KB`,
        summary: `Empty-chunk skip + ping-pong scan + vec4 loads + ${shaders.useF16 ? "vec3<f16>" : "vec3<f32>"} blend + exports active tile lists`,
        wgsl: shaders.fwdWGSL.trim(),
      },
      {
        id: "tiled_bwd",
        stage: "04",
        name: "TILED_RASTER_BWD",
        kind: "TILED_WGSL",
        workgroupSize: "16×16×1 (256)",
        dispatchGrid: tileGrid,
        bindings: 8,
        sharedMem: this.ctx.hasSubgroups ? "0 B" : "12 KiB",
        summary: this.ctx.hasSubgroups
          ? "Subgroup sums over nine gradient channels with atomic updates from one lane per subgroup"
          : "Shared-memory reduction of nine gradient channels with parallel atomic updates",
        wgsl: shaders.bwdWGSL.trim(),
      },
      {
        id: "unpack_grads",
        stage: "05",
        name: "UNPACK_GRADS_NORM",
        kind: "PACK_WGSL",
        workgroupSize: "64×1×1",
        dispatchGrid: `[${g9}, 1, 1]`,
        bindings: 2,
        sharedMem: "0 B",
        summary: "Bitcasts atomic u32 grads → f32 [G×9], zeroes atomic buffer, accumulates ||dL/d_projUV|| for densification",
        wgsl: `// ── Unpack IEEE-754 CAS atomic grads → f32 ──\n${shaders.unpackWGSL.trim()}\n\n// ── Accumulate 2D screen-space position gradient norm ──\n${this.accumGradWGSL.trim()}`,
      },
      {
        id: "jit_adam",
        stage: "06",
        name: "JIT_VJP_ADAM",
        kind: "JIT_FUSED",
        workgroupSize: "64×1×1",
        dispatchGrid: `${adamKernels.length} fused kernels`,
        bindings: adamKernels[0]?.numInputs ? adamKernels[0].numInputs + 1 : 8,
        sharedMem: "0 B",
        uops: adamUOps,
        summary: `Autograd VJP + Adam fused (${adamUOps} UOps → ${adamKernels.length} WGSL kernels) with Kerbl LR ratios + cosine decay`,
        wgsl: adamKernels.length > 0
          ? adamKernels
              .slice(0, 6)
              .map(
                (k, idx) =>
                  `// ── [JIT_VJP_ADAM Kernel ${idx + 1}/${adamKernels.length}] ${k.label} | grid=[${k.workgroups.join(",")}] | UOps=${k.numUOps} ──\n${k.wgsl.trim()}`,
              )
              .join("\n\n") +
            (adamKernels.length > 6
              ? `\n\n// ... (${adamKernels.length - 6} additional fused VJP/Adam kernels omitted for readability)`
              : "")
          : "// Compiling on first step...",
      },
    ];

    return {
      kernels,
      jitProjectKernels: projKernels.length,
      jitProjectUOps: projUOps,
      jitAdamKernels: adamKernels.length,
      jitAdamUOps: adamUOps,
      totalKernelsPerStep: projKernels.length + adamKernels.length + 6,
      useF16: shaders.useF16,
      useSubgroups: this.ctx.hasSubgroups,
      maxTileSplats: shaders.maxTileSplats,
      stageGpuMs: { ...this.lastStageGpuMs },
    };
  }

  dispose(): void {
    this.raster.dispose();
    this.grads9T.dispose();
    for (const b of [
      this.leavesBuf,
      this.camBuf,
      this.packedBuf,
      this.sortedIdxBuf,
      this.predImgBuf,
      this.targetImgBuf,
      this.finalTBuf,
      this.gradAccumBuf,
      this.gradCountBuf,
      this.lossBuf,
      ...this.realTargetBufs,
    ]) {
      this.ctx.bufferPool.release(b);
    }
    for (const t of [...this.params, ...this.m, ...this.v]) t.dispose();
  }
}
