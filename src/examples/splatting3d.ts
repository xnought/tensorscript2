import { grad, jit, type RuntimeContext, Tensor } from "../index.js";

export interface Camera3D {
  readonly eye: [number, number, number];
  readonly right: [number, number, number];
  readonly up: [number, number, number];
  readonly forward: [number, number, number];
  readonly focal: number;
}

export interface Splat3DConfig {
  readonly width: number;
  readonly height: number;
  readonly numGaussians: number;
  readonly lr: number;
}

export interface Splat3DStepResult {
  readonly loss: number;
  readonly psnr: number;
  readonly viewIdx: number;
  readonly kernels: number;
  readonly gpuMs?: number;
  readonly wallMs: number;
}

/** Create a look-at camera orbiting the origin at `(radius, azimuth, elevation)`. */
export function makeOrbitCamera(
  azimuth: number,
  elevation: number,
  radius = 3.0,
  focal = 1.75,
): Camera3D {
  const cosE = Math.cos(elevation);
  const eye: [number, number, number] = [
    radius * cosE * Math.sin(azimuth),
    radius * Math.sin(elevation),
    radius * cosE * Math.cos(azimuth),
  ];
  const fl = Math.hypot(eye[0], eye[1], eye[2]);
  const forward: [number, number, number] = [-eye[0] / fl, -eye[1] / fl, -eye[2] / fl];

  const rx = -forward[2];
  const ry = 0;
  const rz = forward[0];
  const rl = Math.hypot(rx, ry, rz) || 1;
  const right: [number, number, number] = [rx / rl, ry / rl, rz / rl];

  const up: [number, number, number] = [
    right[1] * forward[2] - right[2] * forward[1],
    right[2] * forward[0] - right[0] * forward[2],
    right[0] * forward[1] - right[1] * forward[0],
  ];

  return { eye, right, up, forward, focal };
}

// ============================================================================
// Classic 3D Potted Plant Scene (Terracotta Pot + Soil + Stem + 24 3D Leaves)
// ============================================================================

interface Leaf3D {
  /** Center of the elliptical 3D leaf blade */
  center: [number, number, number];
  /** Local orthonormal basis: tangent u (length), tangent v (width), normal n */
  u: [number, number, number];
  v: [number, number, number];
  n: [number, number, number];
  len: number;
  wid: number;
  color: [number, number, number];
}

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

function buildPlantLeaves(): Leaf3D[] {
  const leaves: Leaf3D[] = [];
  const goldenAngle = 2.399963229728653; // ~137.5 deg natural phyllotaxis!
  const numLeaves = 24;

  for (let i = 0; i < numLeaves; i++) {
    const t = i / (numLeaves - 1); // 0 = bottom outer leaves, 1 = top crown leaves
    const angle = i * goldenAngle;
    const ca = Math.cos(angle);
    const sa = Math.sin(angle);

    // Height along stem from y = -0.05 (just above soil) up to y = 0.72
    const stemY = -0.05 + t * 0.74;
    // Outer leaves droop slightly, upper leaves point upward
    const pitch = -0.25 + t * 1.15;
    const len = 0.34 - t * 0.14;
    const wid = 0.14 - t * 0.04;

    const u = normalize3(ca * Math.cos(pitch), Math.sin(pitch), sa * Math.cos(pitch));
    const side = normalize3(-sa, 0, ca);
    const n = normalize3(...cross3(side, u));
    const v = normalize3(...cross3(u, n));

    // Offset leaf center outward from stem along u
    const offset = len * 0.85 + 0.04;
    const center: [number, number, number] = [
      u[0] * offset,
      stemY + u[1] * offset * 0.7,
      u[2] * offset,
    ];

    // Natural lush green variation (darker emerald lower, brighter lime-green crown)
    const r = 0.12 + t * 0.22;
    const g = 0.48 + t * 0.34;
    const b = 0.14 + t * 0.08;

    leaves.push({ center, u, v, n, len, wid, color: [r, g, b] });
  }
  return leaves;
}

const PLANT_LEAVES: readonly Leaf3D[] = buildPlantLeaves();
const BG_COLOR: [number, number, number] = [0.07, 0.09, 0.13];

/**
 * Raytrace the 3D Potted Plant from any camera angle into `[H * W * 3]` Float32Array.
 */
export function raytraceScene3D(
  cam: Camera3D,
  width: number,
  height: number,
): Float32Array {
  const out = new Float32Array(width * height * 3);
  const [lx, ly, lz] = normalize3(0.55, 0.78, 0.45);

  for (let y = 0; y < height; y++) {
    const v = 1 - (y / (height - 1)) * 2;
    for (let x = 0; x < width; x++) {
      const u = (x / (width - 1)) * 2 - 1;
      const [dx, dy, dz] = normalize3(
        cam.forward[0] * cam.focal + cam.right[0] * u + cam.up[0] * v,
        cam.forward[1] * cam.focal + cam.right[1] * u + cam.up[1] * v,
        cam.forward[2] * cam.focal + cam.right[2] * u + cam.up[2] * v,
      );

      let bestT = Infinity;
      let hitColor: [number, number, number] | null = null;
      let hitNormal: [number, number, number] = [0, 1, 0];

      const ox = cam.eye[0];
      const oy = cam.eye[1];
      const oz = cam.eye[2];

      // 1. Terracotta Pot (tapered frustum from y = -0.82 to y = -0.14, r = 0.28..0.42)
      const potY0 = -0.82;
      const potY1 = -0.14;
      const r0 = 0.28;
      const r1 = 0.42;
      const k = (r1 - r0) / (potY1 - potY0);
      const aC = dx * dx + dz * dz - k * k * dy * dy;
      const b0 = r0 + k * (oy - potY0);
      const bC = 2 * (ox * dx + oz * dz - k * b0 * dy);
      const cC = ox * ox + oz * oz - b0 * b0;
      const disc = bC * bC - 4 * aC * cC;
      if (disc > 0 && Math.abs(aC) > 1e-6) {
        const sq = Math.sqrt(disc);
        for (const t of [(-bC - sq) / (2 * aC), (-bC + sq) / (2 * aC)]) {
          if (t > 0.1 && t < bestT) {
            const hy = oy + dy * t;
            if (hy >= potY0 && hy <= potY1) {
              const hx = ox + dx * t;
              const hz = oz + dz * t;
              bestT = t;
              const isRim = hy > potY1 - 0.1;
              hitColor = isRim ? [0.84, 0.42, 0.24] : [0.76, 0.35, 0.19];
              const rad = Math.hypot(hx, hz) || 1;
              hitNormal = normalize3(hx / rad, -k, hz / rad);
            }
          }
        }
      }

      // 2. Dark soil disc at top of pot (y = -0.15) & pot bottom (y = -0.82)
      if (Math.abs(dy) > 1e-5) {
        const tSoil = (-0.15 - oy) / dy;
        if (tSoil > 0.1 && tSoil < bestT) {
          const hx = ox + dx * tSoil;
          const hz = oz + dz * tSoil;
          if (hx * hx + hz * hz <= 0.41 * 0.41) {
            bestT = tSoil;
            hitColor = [0.22, 0.14, 0.09];
            hitNormal = [0, 1, 0];
          }
        }
        const tBot = (potY0 - oy) / dy;
        if (tBot > 0.1 && tBot < bestT) {
          const hx = ox + dx * tBot;
          const hz = oz + dz * tBot;
          if (hx * hx + hz * hz <= r0 * r0) {
            bestT = tBot;
            hitColor = [0.62, 0.28, 0.15];
            hitNormal = [0, -1, 0];
          }
        }
      }

      // 3. Central woody stem cylinder (r = 0.045, y = -0.16 .. 0.65)
      const aS = dx * dx + dz * dz;
      const bS = 2 * (ox * dx + oz * dz);
      const cS = ox * ox + oz * oz - 0.045 * 0.045;
      const dS = bS * bS - 4 * aS * cS;
      if (dS > 0 && aS > 1e-6) {
        const t = (-bS - Math.sqrt(dS)) / (2 * aS);
        if (t > 0.1 && t < bestT) {
          const hy = oy + dy * t;
          if (hy >= -0.16 && hy <= 0.65) {
            const hx = ox + dx * t;
            const hz = oz + dz * t;
            bestT = t;
            hitColor = [0.34, 0.24, 0.14];
            hitNormal = normalize3(hx, 0, hz);
          }
        }
      }

      // 4. 24 3D Elliptical Leaves (ray-plane intersection + ellipse test!)
      for (const leaf of PLANT_LEAVES) {
        const denom = dx * leaf.n[0] + dy * leaf.n[1] + dz * leaf.n[2];
        if (Math.abs(denom) < 1e-5) continue;
        const t =
          ((leaf.center[0] - ox) * leaf.n[0] +
            (leaf.center[1] - oy) * leaf.n[1] +
            (leaf.center[2] - oz) * leaf.n[2]) /
          denom;
        if (t <= 0.1 || t >= bestT) continue;

        const rx = ox + dx * t - leaf.center[0];
        const ry = oy + dy * t - leaf.center[1];
        const rz = oz + dz * t - leaf.center[2];
        const lu = (rx * leaf.u[0] + ry * leaf.u[1] + rz * leaf.u[2]) / leaf.len;
        const lv = (rx * leaf.v[0] + ry * leaf.v[1] + rz * leaf.v[2]) / leaf.wid;
        if (lu * lu + lv * lv <= 1.0) {
          bestT = t;
          // Subtle central leaf vein highlight
          const vein = Math.exp(-lv * lv * 22.0) * 0.14;
          hitColor = [
            Math.min(1, leaf.color[0] + vein * 0.8),
            Math.min(1, leaf.color[1] + vein),
            Math.min(1, leaf.color[2] + vein * 0.4),
          ];
          const flip = denom > 0 ? -1 : 1;
          hitNormal = [leaf.n[0] * flip, leaf.n[1] * flip, leaf.n[2] * flip];
        }
      }

      const idx = (y * width + x) * 3;
      if (!hitColor) {
        out[idx + 0] = BG_COLOR[0];
        out[idx + 1] = BG_COLOR[1];
        out[idx + 2] = BG_COLOR[2];
      } else {
        const ndl = Math.max(0, hitNormal[0] * lx + hitNormal[1] * ly + hitNormal[2] * lz);
        const shade = 0.3 + 0.7 * ndl;
        out[idx + 0] = Math.min(1, hitColor[0] * shade);
        out[idx + 1] = Math.min(1, hitColor[1] * shade);
        out[idx + 2] = Math.min(1, hitColor[2] * shade);
      }
    }
  }
  return out;
}

/**
 * Sample noisy SfM-like 3D initialization points around the plant's bounding geometry
 * (mirroring real 3DGS initialization from a sparse COLMAP point cloud!).
 */
function samplePlantSfMPoints(G: number, seed: number): Float32Array {
  const pos = new Float32Array(G * 3);
  let x = seed | 0 || 123456789;
  const rand = () => {
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    return (x >>> 0) / 4294967296;
  };

  const potCount = Math.floor(G * 0.35);
  for (let i = 0; i < G; i++) {
    if (i < potCount) {
      // Sample around terracotta pot & soil
      const ang = rand() * Math.PI * 2;
      const y = -0.82 + rand() * 0.68;
      const r = (0.28 + ((y + 0.82) / 0.68) * 0.14) * (0.85 + rand() * 0.3);
      pos[i * 3 + 0] = Math.cos(ang) * r;
      pos[i * 3 + 1] = y;
      pos[i * 3 + 2] = Math.sin(ang) * r;
    } else {
      // Sample around the foliage canopy & stem
      const leaf = PLANT_LEAVES[(i - potCount) % PLANT_LEAVES.length]!;
      const jitter = 0.18;
      pos[i * 3 + 0] = leaf.center[0] + (rand() * 2 - 1) * jitter;
      pos[i * 3 + 1] = leaf.center[1] + (rand() * 2 - 1) * jitter;
      pos[i * 3 + 2] = leaf.center[2] + (rand() * 2 - 1) * jitter;
    }
  }
  return pos;
}

export function computeDepthOrderMask(
  posCpu: Float32Array,
  cam: Camera3D,
  G: number,
): Float32Array {
  const depths = new Float32Array(G);
  for (let i = 0; i < G; i++) {
    const rx = posCpu[i * 3 + 0]! - cam.eye[0];
    const ry = posCpu[i * 3 + 1]! - cam.eye[1];
    const rz = posCpu[i * 3 + 2]! - cam.eye[2];
    depths[i] = rx * cam.forward[0] + ry * cam.forward[1] + rz * cam.forward[2];
  }
  const mask = new Float32Array(G * G);
  for (let j = 0; j < G; j++) {
    const dj = depths[j]!;
    for (let g = 0; g < G; g++) {
      if (dj < depths[g]!) {
        mask[j * G + g] = 1.0;
      }
    }
  }
  return mask;
}

/**
 * Full Kerbl et al. (SIGGRAPH 2023) Differentiable 3D Gaussian Splatting renderer!
 */
export function renderSplats3DJit(
  gridU: Tensor, // [H*W, 1]
  gridV: Tensor, // [H*W, 1]
  bgColor: Tensor, // [1, 3]
  camEye: Tensor, // [1, 3]
  camRot: Tensor, // [3, 3]
  depthMask: Tensor, // [G, G]
  pos: Tensor, // [G, 3]
  logScale: Tensor, // [G, 3]
  quat: Tensor, // [G, 4]
  logitAlpha: Tensor, // [1, G]
  rgb: Tensor, // [G, 3]
  focal: number,
  H: number,
  W: number,
  G: number,
): Tensor {
  const camPos = pos.sub(camEye).matmul(camRot);
  const cx = camPos.shrink([[0, G], [0, 1]]).reshape([1, G]);
  const cy = camPos.shrink([[0, G], [1, 2]]).reshape([1, G]);
  const cz = camPos.shrink([[0, G], [2, 3]]).reshape([1, G]);

  const zClamped = cz.clamp(0.3, 20.0);
  const invZ = zClamped.recip();
  const fInvZ = invZ.mul(focal);
  const projU = cx.mul(fInvZ);
  const projV = cy.mul(fInvZ);

  // Normalized quaternion -> 3x3 rotation * anisotropic scale
  const qNorm = quat.square().sum(-1, true).add(1e-8).sqrt();
  const q = quat.div(qNorm);
  const qw = q.shrink([[0, G], [0, 1]]).reshape([1, G]);
  const qx = q.shrink([[0, G], [1, 2]]).reshape([1, G]);
  const qy = q.shrink([[0, G], [2, 3]]).reshape([1, G]);
  const qz = q.shrink([[0, G], [3, 4]]).reshape([1, G]);

  const sc = logScale.clamp(-4.4, -0.5).exp();
  const sx = sc.shrink([[0, G], [0, 1]]).reshape([1, G]);
  const sy = sc.shrink([[0, G], [1, 2]]).reshape([1, G]);
  const sz = sc.shrink([[0, G], [2, 3]]).reshape([1, G]);

  const r00 = qy.square().add(qz.square()).mul(-2).add(1).mul(sx);
  const r01 = qx.mul(qy).sub(qw.mul(qz)).mul(2).mul(sy);
  const r02 = qx.mul(qz).add(qw.mul(qy)).mul(2).mul(sz);

  const r10 = qx.mul(qy).add(qw.mul(qz)).mul(2).mul(sx);
  const r11 = qx.square().add(qz.square()).mul(-2).add(1).mul(sy);
  const r12 = qy.mul(qz).sub(qw.mul(qx)).mul(2).mul(sz);

  const r20 = qx.mul(qz).sub(qw.mul(qy)).mul(2).mul(sx);
  const r21 = qy.mul(qz).add(qw.mul(qx)).mul(2).mul(sy);
  const r22 = qx.square().add(qy.square()).mul(-2).add(1).mul(sz);

  const w00 = camRot.shrink([[0, 1], [0, 1]]);
  const w01 = camRot.shrink([[0, 1], [1, 2]]);
  const w02 = camRot.shrink([[0, 1], [2, 3]]);
  const w10 = camRot.shrink([[1, 2], [0, 1]]);
  const w11 = camRot.shrink([[1, 2], [1, 2]]);
  const w12 = camRot.shrink([[1, 2], [2, 3]]);
  const w20 = camRot.shrink([[2, 3], [0, 1]]);
  const w21 = camRot.shrink([[2, 3], [1, 2]]);
  const w22 = camRot.shrink([[2, 3], [2, 3]]);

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

  const p00 = fInvZ.mul(t00).add(j02.mul(t20));
  const p01 = fInvZ.mul(t01).add(j02.mul(t21));
  const p02 = fInvZ.mul(t02).add(j02.mul(t22));

  const p10 = fInvZ.mul(t10).add(j12.mul(t20));
  const p11 = fInvZ.mul(t11).add(j12.mul(t21));
  const p12 = fInvZ.mul(t12).add(j12.mul(t22));

  const lowPass = (0.5 / W) * (0.5 / W);
  const covA = p00.square().add(p01.square()).add(p02.square()).add(lowPass);
  const covB = p00.mul(p10).add(p01.mul(p11)).add(p02.mul(p12));
  const covC = p10.square().add(p11.square()).add(p12.square()).add(lowPass);

  const det = covA.mul(covC).sub(covB.square()).clamp(1e-8, 1e8);
  const invDet = det.recip();
  const conicA = covC.mul(invDet);
  const conicB = covB.neg().mul(invDet);
  const conicC = covA.mul(invDet);

  const du = gridU.sub(projU);
  const dv = gridV.sub(projV);
  const dist2 = conicA
    .mul(du.square())
    .add(conicB.mul(du).mul(dv).mul(2.0))
    .add(conicC.mul(dv.square()));

  const inFront = cz.mul(20.0).sub(5.0).sigmoid();
  const alpha = dist2
    .mul(-0.5)
    .exp()
    .mul(logitAlpha.sigmoid())
    .mul(inFront)
    .clamp(0.0, 0.99);

  const logOneMinusA = alpha.neg().add(1.0).clamp(1e-4, 1.0).log();
  const transmittance = logOneMinusA.matmul(depthMask).exp();

  const weights = transmittance.mul(alpha);
  const fgRgb = weights.matmul(rgb.sigmoid());
  const bgWeight = weights.sum(-1, true).clamp(0.0, 1.0).neg().add(1.0);

  return fgRgb.add(bgWeight.mul(bgColor)).reshape([H, W, 3]).clamp(0.0, 1.0);
}

/**
 * Multi-view Differentiable 3D Gaussian Splatting trainer for the 3D Potted Plant!
 * Supports training at `width x height` (e.g. 96x96) and rendering live novel views
 * at higher resolution `renderSize x renderSize` (e.g. 160x160)!
 */
export class Splat3DTrainer {
  readonly width: number;
  readonly height: number;
  readonly renderSize: number;
  readonly numGaussians: number;
  lr: number;

  private readonly ctx: RuntimeContext;
  private readonly gridU: Tensor;
  private readonly gridV: Tensor;
  private readonly renderGridU: Tensor;
  private readonly renderGridV: Tensor;
  private readonly bgColor: Tensor;
  private readonly cameras: Camera3D[];
  private readonly viewTargets: Tensor[];
  private viewOrder: number[];
  readonly viewTargetArrays: Float32Array[];

  private params: [Tensor, Tensor, Tensor, Tensor, Tensor];
  private m: Tensor[];
  private v: Tensor[];
  private posCpu: Float32Array;
  private step = 0;

  private readonly compiledTrainStep: ReturnType<typeof jit>;
  private readonly compiledRenderView: ReturnType<typeof jit>;

  constructor(
    config: Splat3DConfig,
    ctx: RuntimeContext,
    numViews = 36,
    renderSize = 144,
  ) {
    this.width = config.width;
    this.height = config.height;
    this.renderSize = renderSize;
    this.numGaussians = config.numGaussians;
    this.lr = config.lr;
    this.ctx = ctx;

    const { width: W, height: H, numGaussians: G } = this;

    const makeGrid = (gw: number, gh: number) => {
      const gu = new Float32Array(gh * gw);
      const gv = new Float32Array(gh * gw);
      for (let y = 0; y < gh; y++) {
        const v = 1 - (y / (gh - 1)) * 2;
        for (let x = 0; x < gw; x++) {
          gu[y * gw + x] = (x / (gw - 1)) * 2 - 1;
          gv[y * gw + x] = v;
        }
      }
      return {
        u: Tensor.fromArray(gu, [gh * gw, 1], ctx),
        v: Tensor.fromArray(gv, [gh * gw, 1], ctx),
      };
    };

    const trainGrid = makeGrid(W, H);
    const dispGrid = makeGrid(renderSize, renderSize);
    this.gridU = trainGrid.u;
    this.gridV = trainGrid.v;
    this.renderGridU = dispGrid.u;
    this.renderGridV = dispGrid.v;
    this.bgColor = Tensor.fromArray(BG_COLOR, [1, 3], ctx);

    // 36 Fibonacci-sphere viewpoints around the Potted Plant
    this.cameras = [];
    this.viewTargets = [];
    this.viewTargetArrays = [];
    const goldenAngle = Math.PI * (3 - Math.sqrt(5));
    for (let i = 0; i < numViews; i++) {
      const y = 0.85 - ((i + 0.5) / numViews) * 1.45; // bias slightly above equator to see leaves + pot
      const el = Math.asin(Math.max(-0.6, Math.min(0.85, y)));
      const az = goldenAngle * i;
      const cam = makeOrbitCamera(az, el, 3.0, 1.75);
      const rgb = raytraceScene3D(cam, W, H);
      this.cameras.push(cam);
      this.viewTargetArrays.push(rgb);
      this.viewTargets.push(Tensor.fromArray(rgb, [H, W, 3], ctx));
    }
    this.viewOrder = this.makeShuffledOrder(numViews, 1);

    const init = this.createInitialState(42);
    this.params = init.params;
    this.m = init.m;
    this.v = init.v;
    this.posCpu = init.posCpu;

    const lrMults = [0.22, 1.0, 0.6, 2.5, 2.2];

    this.compiledTrainStep = jit(
      (
        targetT: Tensor,
        camEye: Tensor,
        camRot: Tensor,
        depthMask: Tensor,
        lrT: Tensor,
        bc1T: Tensor,
        bc2T: Tensor,
        p0: Tensor,
        p1: Tensor,
        p2: Tensor,
        p3: Tensor,
        p4: Tensor,
        m0: Tensor,
        m1: Tensor,
        m2: Tensor,
        m3: Tensor,
        m4: Tensor,
        v0: Tensor,
        v1: Tensor,
        v2: Tensor,
        v3: Tensor,
        v4: Tensor,
      ) => {
        const params = [p0, p1, p2, p3, p4];
        const ms = [m0, m1, m2, m3, m4];
        const vs = [v0, v1, v2, v3, v4];

        const pred = renderSplats3DJit(
          this.gridU,
          this.gridV,
          this.bgColor,
          camEye,
          camRot,
          depthMask,
          p0,
          p1,
          p2,
          p3,
          p4,
          1.75,
          H,
          W,
          G,
        );
        const loss = pred.mseLoss(targetT);
        const grads = grad(loss, params);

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
          const pi = params[i]!.sub(mHat.mul(effLr).div(vHat.sqrt().add(eps)));
          newParams.push(pi);
          newM.push(mi);
          newV.push(vi);
        }
        return [loss, ...newParams, ...newM, ...newV];
      },
      ctx,
    );

    this.compiledRenderView = jit(
      (
        camEye: Tensor,
        camRot: Tensor,
        depthMask: Tensor,
        p0: Tensor,
        p1: Tensor,
        p2: Tensor,
        p3: Tensor,
        p4: Tensor,
      ) =>
        renderSplats3DJit(
          this.renderGridU,
          this.renderGridV,
          this.bgColor,
          camEye,
          camRot,
          depthMask,
          p0,
          p1,
          p2,
          p3,
          p4,
          1.75,
          renderSize,
          renderSize,
          G,
        ),
      ctx,
    );
  }

  private makeShuffledOrder(n: number, seed: number): number[] {
    const arr = Array.from({ length: n }, (_, i) => i);
    let x = (seed * 2654435761) | 0 || 12345;
    for (let i = n - 1; i > 0; i--) {
      x ^= x << 13;
      x ^= x >>> 17;
      x ^= x << 5;
      const j = (x >>> 0) % (i + 1);
      const tmp = arr[i]!;
      arr[i] = arr[j]!;
      arr[j] = tmp;
    }
    return arr;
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

    const posCpu = samplePlantSfMPoints(G, seed);
    const logScale = new Float32Array(G * 3);
    const quat = new Float32Array(G * 4);
    const logitAlpha = new Float32Array(G);
    const rgb = new Float32Array(G * 3);

    for (let i = 0; i < G; i++) {
      logScale[i * 3 + 0] = -2.5 + (rand() - 0.5) * 0.3;
      logScale[i * 3 + 1] = -2.5 + (rand() - 0.5) * 0.3;
      logScale[i * 3 + 2] = -2.5 + (rand() - 0.5) * 0.3;
      quat[i * 4 + 0] = 1.0;
      quat[i * 4 + 1] = (rand() - 0.5) * 0.15;
      quat[i * 4 + 2] = (rand() - 0.5) * 0.15;
      quat[i * 4 + 3] = (rand() - 0.5) * 0.15;
      logitAlpha[i] = 0.8 + (rand() - 0.5) * 0.4;
      rgb[i * 3 + 0] = (rand() - 0.5) * 0.6;
      rgb[i * 3 + 1] = (rand() - 0.5) * 0.6;
      rgb[i * 3 + 2] = (rand() - 0.5) * 0.6;
    }

    const params: [Tensor, Tensor, Tensor, Tensor, Tensor] = [
      Tensor.fromArray(posCpu, [G, 3], this.ctx),
      Tensor.fromArray(logScale, [G, 3], this.ctx),
      Tensor.fromArray(quat, [G, 4], this.ctx),
      Tensor.fromArray(logitAlpha, [1, G], this.ctx),
      Tensor.fromArray(rgb, [G, 3], this.ctx),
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

  get numViews(): number {
    return this.cameras.length;
  }

  private cameraToTensors(cam: Camera3D): {
    eye: Tensor;
    rot: Tensor;
    depthMask: Tensor;
  } {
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
    const maskArr = computeDepthOrderMask(this.posCpu, cam, this.numGaussians);
    const depthMask = Tensor.fromArray(
      maskArr,
      [this.numGaussians, this.numGaussians],
      this.ctx,
    );
    return { eye, rot, depthMask };
  }

  reset(seed = 42): void {
    for (const t of [...this.params, ...this.m, ...this.v]) t.dispose();
    const init = this.createInitialState(seed);
    this.params = init.params;
    this.m = init.m;
    this.v = init.v;
    this.posCpu = init.posCpu;
    this.step = 0;
    this.viewOrder = this.makeShuffledOrder(this.cameras.length, seed);
  }

  async trainStep(
    options: { profileGpu?: boolean } = {},
  ): Promise<Splat3DStepResult> {
    const t0 = performance.now();
    this.step++;
    const slot = (this.step - 1) % this.cameras.length;
    if (slot === 0 && this.step > 1) {
      this.viewOrder = this.makeShuffledOrder(
        this.cameras.length,
        Math.floor(this.step / this.cameras.length) + 1,
      );
    }
    const viewIdx = this.viewOrder[slot]!;
    const cam = this.cameras[viewIdx]!;
    const targetT = this.viewTargets[viewIdx]!;

    const { eye, rot, depthMask } = this.cameraToTensors(cam);
    const bc1 = 1 - Math.pow(0.9, this.step);
    const bc2 = 1 - Math.pow(0.999, this.step);
    const effLr = this.lr * Math.max(0.15, Math.pow(0.9975, this.step));
    const lrT = Tensor.fromArray([effLr], [1], this.ctx);
    const bc1T = Tensor.fromArray([bc1], [1], this.ctx);
    const bc2T = Tensor.fromArray([bc2], [1], this.ctx);

    const res = await this.compiledTrainStep.runWithInfo(
      [targetT, eye, rot, depthMask, lrT, bc1T, bc2T, ...this.params, ...this.m, ...this.v],
      options.profileGpu ?? this.ctx.hasTimestampQuery,
    );
    const out = res.value as Tensor[];
    const lossT = out[0]!;
    const lossVal = (await lossT.data())[0]!;

    if (this.step % 2 === 0) {
      this.posCpu = await out[1]!.data();
    }

    const wallMs = performance.now() - t0;

    eye.dispose();
    rot.dispose();
    depthMask.dispose();
    lrT.dispose();
    bc1T.dispose();
    bc2T.dispose();
    lossT.dispose();
    for (const old of [...this.params, ...this.m, ...this.v]) old.dispose();

    this.params = [out[1]!, out[2]!, out[3]!, out[4]!, out[5]!];
    this.m = out.slice(6, 11);
    this.v = out.slice(11, 16);

    const psnr = -10 * Math.log10(Math.max(lossVal, 1e-8));
    return {
      loss: lossVal,
      psnr,
      viewIdx,
      kernels: res.batch.dispatches,
      gpuMs: res.batch.gpuTimeMs,
      wallMs,
    };
  }

  /** Render at crisp `renderSize x renderSize` (default 144x144) from any orbit camera! */
  async renderCamera(cam: Camera3D): Promise<Float32Array> {
    const { eye, rot, depthMask } = this.cameraToTensors(cam);
    const res = await this.compiledRenderView.runWithInfo(
      [eye, rot, depthMask, ...this.params],
      false,
    );
    const imgT = res.value as Tensor;
    const data = await imgT.data();
    eye.dispose();
    rot.dispose();
    depthMask.dispose();
    imgT.dispose();
    return data;
  }

  dispose(): void {
    this.gridU.dispose();
    this.gridV.dispose();
    this.renderGridU.dispose();
    this.renderGridV.dispose();
    this.bgColor.dispose();
    for (const vt of this.viewTargets) vt.dispose();
    for (const t of [...this.params, ...this.m, ...this.v]) t.dispose();
  }
}
