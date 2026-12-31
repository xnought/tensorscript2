import { afterAll, beforeAll, describe, expect, it } from "vitest";
import {
  buildPlantRaytracerWGSL,
  TiledSplatRasterizer,
} from "../src/compiler/splatRaster.js";
import {
  initWebGPU,
  makeOrbitCamera,
  raytraceScene3D,
  type RuntimeContext,
} from "../src/index.js";

/**
 * Pure JS reference for tiled forward rasterizer (f64 precision for finite-diff gradcheck!).
 */
function cpuSplatForward64(
  packed: Float64Array,
  sortedIdx: Uint32Array,
  W: number,
  H: number,
  G: number,
): Float64Array {
  const out = new Float64Array(W * H * 3);
  const bg = [0.07, 0.09, 0.13];
  for (let py = 0; py < H; py++) {
    const v = 1 - (py / (H - 1)) * 2;
    for (let px = 0; px < W; px++) {
      const u = (px / (W - 1)) * 2 - 1;
      let cR = 0;
      let cG = 0;
      let cB = 0;
      let T = 1.0;
      for (let k = 0; k < G; k++) {
        const g = sortedIdx[k]!;
        const b = g * 12;
        const du = u - packed[b + 0]!;
        const dv = v - packed[b + 1]!;
        const power =
          -0.5 *
          (packed[b + 2]! * du * du +
            2 * packed[b + 3]! * du * dv +
            packed[b + 4]! * dv * dv);
        if (power > -12 && power <= 0) {
          const a = Math.min(0.99, packed[b + 7]! * Math.exp(power));
          if (a > 0.0005) {
            const w = T * a;
            cR += w * packed[b + 8]!;
            cG += w * packed[b + 9]!;
            cB += w * packed[b + 10]!;
            T *= 1 - a;
            if (T < 0.001) break;
          }
        }
      }
      const p = (py * W + px) * 3;
      out[p + 0] = Math.max(0, Math.min(1, cR + T * bg[0]!));
      out[p + 1] = Math.max(0, Math.min(1, cG + T * bg[1]!));
      out[p + 2] = Math.max(0, Math.min(1, cB + T * bg[2]!));
    }
  }
  return out;
}

describe("Tiled 16x16 3DGS Forward & Backward Rasterizer Verification", () => {
  let ctx: RuntimeContext;

  beforeAll(async () => {
    ctx = await initWebGPU({ maxStorageBuffersPerShader: 8 });
  });

  afterAll(() => {
    ctx.destroy();
  });

  it.each([false, true])("checks forward and backward against f64, subgroups requested=%s", async (sg) => {
    const W = 24;
    const H = 24;
    const G = 4;

    // 4 overlapping anisotropic 2D Gaussians with distinct depths & colors
    const packed64 = new Float64Array(G * 12);
    const splats = [
      { u: -0.15, v: 0.1, cA: 22, cB: 4, cC: 18, op: 0.65, r: 0.9, g: 0.3, b: 0.2 },
      { u: 0.1, v: -0.05, cA: 15, cB: -5, cC: 25, op: 0.72, r: 0.2, g: 0.85, b: 0.35 },
      { u: 0.0, v: 0.0, cA: 12, cB: 2, cC: 14, op: 0.55, r: 0.25, g: 0.45, b: 0.95 },
      { u: 0.35, v: 0.3, cA: 30, cB: 0, cC: 30, op: 0.8, r: 0.95, g: 0.8, b: 0.15 },
    ];
    for (let i = 0; i < G; i++) {
      const s = splats[i]!;
      const b = i * 12;
      packed64[b + 0] = s.u;
      packed64[b + 1] = s.v;
      packed64[b + 2] = s.cA;
      packed64[b + 3] = s.cB;
      packed64[b + 4] = s.cC;
      // Generous 3-sigma bounding radius covering the whole tile
      packed64[b + 5] = 1.5;
      packed64[b + 6] = 1.5;
      packed64[b + 7] = s.op;
      packed64[b + 8] = s.r;
      packed64[b + 9] = s.g;
      packed64[b + 10] = s.b;
    }

    const sortedIdx = new Uint32Array([2, 0, 1, 3]);
    const target = new Float32Array(W * H * 3);
    for (let i = 0; i < target.length; i++) target[i] = ((i * 37) % 100) / 100;

    const raster = new TiledSplatRasterizer(W, H, G, { ...ctx, hasSubgroups: sg && ctx.hasSubgroups });
    const packedBuf = ctx.bufferPool.acquireStorage(G * 12 * 4);
    const sortedBuf = ctx.bufferPool.acquireStorage(G * 4);
    const imgBuf = ctx.bufferPool.acquireStorage(W * H * 3 * 4);
    const finalTBuf = ctx.bufferPool.acquireStorage(W * H * 4);
    const targetBuf = ctx.bufferPool.acquireStorage(W * H * 3 * 4);
    const gradsBuf = ctx.bufferPool.acquireStorage(G * 9 * 4);

    ctx.bufferPool.upload(packedBuf, new Float32Array(packed64));
    ctx.bufferPool.upload(sortedBuf, sortedIdx);
    ctx.bufferPool.upload(targetBuf, target);

    // 1. Verify Forward against f64 CPU reference
    await raster.forward(packedBuf, sortedBuf, imgBuf, finalTBuf);
    const gpuImg = await ctx.bufferPool.readFloat32(imgBuf, W * H * 3);
    const cpuImg = cpuSplatForward64(packed64, sortedIdx, W, H, G);
    for (let i = 0; i < gpuImg.length; i++) {
      expect(Math.abs(gpuImg[i]! - cpuImg[i]!)).toBeLessThan(1e-4);
    }

    // 2. Verify Backward (all 9 grads per Gaussian) against f64 central finite differences!
    await raster.backward(packedBuf, sortedBuf, imgBuf, targetBuf, finalTBuf, gradsBuf);
    const gpuGrads = await ctx.bufferPool.readFloat32(gradsBuf, G * 9);

    const mseLoss64 = (p: Float64Array) => {
      const pred = cpuSplatForward64(p, sortedIdx, W, H, G);
      let s = 0;
      for (let i = 0; i < pred.length; i++) {
        const d = pred[i]! - target[i]!;
        s += d * d;
      }
      return s / pred.length;
    };

    // Map grad slot 0..8 -> packed slot [0,1,2,3,4,7,8,9,10]
    const packedSlots = [0, 1, 2, 3, 4, 7, 8, 9, 10];
    const eps = 1e-5;
    for (let g = 0; g < G; g++) {
      for (let k = 0; k < 9; k++) {
        const pIdx = g * 12 + packedSlots[k]!;
        const saved = packed64[pIdx]!;
        packed64[pIdx] = saved + eps;
        const fPlus = mseLoss64(packed64);
        packed64[pIdx] = saved - eps;
        const fMinus = mseLoss64(packed64);
        packed64[pIdx] = saved;

        const numGrad = (fPlus - fMinus) / (2 * eps);
        const gpuGrad = gpuGrads[g * 9 + k]!;
        const diff = Math.abs(gpuGrad - numGrad);
        const tol = 2e-4 + 2e-3 * Math.abs(numGrad);
        if (!(diff <= tol)) {
          throw new Error(
            `Tiled bwd gradcheck mismatch g=${g} param=${k}: gpu=${gpuGrad} vs num=${numGrad} (diff=${diff})`,
          );
        }
      }
    }

    raster.dispose();
    for (const b of [packedBuf, sortedBuf, imgBuf, finalTBuf, targetBuf, gradsBuf]) {
      ctx.bufferPool.release(b);
    }
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
  });

  it.each([false, true])("checks smooth-L1 + MSE gradients against f64, subgroups requested=%s", async (sg) => {
    const W = 20;
    const H = 20;
    const G = 3;
    const packed64 = new Float64Array(G * 12);
    const splats = [
      { u: -0.1, v: 0.08, cA: 800, cB: 120, cC: 900, op: 0.7, r: 0.8, g: 0.3, b: 0.2 },
      { u: 0.12, v: -0.05, cA: 1200, cB: -200, cC: 1500, op: 0.65, r: 0.2, g: 0.85, b: 0.3 },
      { u: 0.0, v: 0.0, cA: 400, cB: 50, cC: 500, op: 0.6, r: 0.3, g: 0.5, b: 0.9 },
    ];
    for (let i = 0; i < G; i++) {
      const s = splats[i]!;
      const b = i * 12;
      packed64[b + 0] = s.u;
      packed64[b + 1] = s.v;
      packed64[b + 2] = s.cA;
      packed64[b + 3] = s.cB;
      packed64[b + 4] = s.cC;
      packed64[b + 5] = 1.5;
      packed64[b + 6] = 1.5;
      packed64[b + 7] = s.op;
      packed64[b + 8] = s.r;
      packed64[b + 9] = s.g;
      packed64[b + 10] = s.b;
    }
    const sortedIdx = new Uint32Array([0, 1, 2]);
    const target = new Float32Array(W * H * 3);
    for (let i = 0; i < target.length; i++) target[i] = ((i * 53) % 100) / 100;

    const raster = new TiledSplatRasterizer(W, H, G, { ...ctx, hasSubgroups: sg && ctx.hasSubgroups }, "l1_mse");
    const packedBuf = ctx.bufferPool.acquireStorage(G * 12 * 4);
    const sortedBuf = ctx.bufferPool.acquireStorage(G * 4);
    const imgBuf = ctx.bufferPool.acquireStorage(W * H * 3 * 4);
    const finalTBuf = ctx.bufferPool.acquireStorage(W * H * 4);
    const targetBuf = ctx.bufferPool.acquireStorage(W * H * 3 * 4);
    const gradsBuf = ctx.bufferPool.acquireStorage(G * 9 * 4);

    ctx.bufferPool.upload(packedBuf, new Float32Array(packed64));
    ctx.bufferPool.upload(sortedBuf, sortedIdx);
    ctx.bufferPool.upload(targetBuf, target);

    await raster.forward(packedBuf, sortedBuf, imgBuf, finalTBuf);
    await raster.backward(packedBuf, sortedBuf, imgBuf, targetBuf, finalTBuf, gradsBuf);
    const gpuGrads = await ctx.bufferPool.readFloat32(gradsBuf, G * 9);

    const l1MseLoss64 = (p: Float64Array) => {
      const pred = cpuSplatForward64(p, sortedIdx, W, H, G);
      let s = 0;
      for (let i = 0; i < pred.length; i++) {
        const d = pred[i]! - target[i]!;
        s += 0.25 * d * d + 0.75 * Math.sqrt(d * d + 0.000064);
      }
      return s / pred.length;
    };

    const packedSlots = [0, 1, 2, 3, 4, 7, 8, 9, 10];
    const eps = 1e-5;
    for (let g = 0; g < G; g++) {
      for (let k = 0; k < 9; k++) {
        const pIdx = g * 12 + packedSlots[k]!;
        const saved = packed64[pIdx]!;
        packed64[pIdx] = saved + eps;
        const fPlus = l1MseLoss64(packed64);
        packed64[pIdx] = saved - eps;
        const fMinus = l1MseLoss64(packed64);
        packed64[pIdx] = saved;

        const numGrad = (fPlus - fMinus) / (2 * eps);
        const gpuGrad = gpuGrads[g * 9 + k]!;
        const diff = Math.abs(gpuGrad - numGrad);
        const tol = 1e-4 + 2e-3 * Math.abs(numGrad);
        if (!(diff <= tol)) {
          throw new Error(
            `l1_mse bwd gradcheck mismatch g=${g} param=${k}: gpu=${gpuGrad} vs num=${numGrad} (diff=${diff})`,
          );
        }
      }
    }

    raster.dispose();
    for (const b of [packedBuf, sortedBuf, imgBuf, finalTBuf, targetBuf, gradsBuf]) {
      ctx.bufferPool.release(b);
    }
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
  });

  it("GPU 3D Plant raytracer matches CPU raytraceScene3D", async () => {
    const W = 32;
    const H = 32;
    const cam = makeOrbitCamera(0.7, 0.3, 3.0, 1.75);
    const cpuImg = raytraceScene3D(cam, W, H);

    // Pack the 24 plant leaves identically to buildPlantLeaves()
    const goldenAngle = 2.399963229728653;
    const numLeaves = 24;
    const leafBufArr = new Float32Array(numLeaves * 16);
    const norm3 = (x: number, y: number, z: number): [number, number, number] => {
      const l = Math.hypot(x, y, z) || 1;
      return [x / l, y / l, z / l];
    };
    const cross3 = (a: [number, number, number], b: [number, number, number]): [number, number, number] => [
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0],
    ];
    for (let i = 0; i < numLeaves; i++) {
      const t = i / (numLeaves - 1);
      const ang = i * goldenAngle;
      const stemY = -0.05 + t * 0.74;
      const pitch = -0.25 + t * 1.15;
      const len = 0.34 - t * 0.14;
      const wid = 0.14 - t * 0.04;
      const u = norm3(Math.cos(ang) * Math.cos(pitch), Math.sin(ang) * 0 + Math.sin(pitch), Math.sin(ang) * Math.cos(pitch));
      const side = norm3(-Math.sin(ang), 0, Math.cos(ang));
      const n = norm3(...cross3(side, u));
      const v = norm3(...cross3(u, n));
      const off = len * 0.85 + 0.04;
      const b = i * 16;
      leafBufArr[b + 0] = u[0] * off;
      leafBufArr[b + 1] = stemY + u[1] * off * 0.7;
      leafBufArr[b + 2] = u[2] * off;
      leafBufArr[b + 3] = len;
      leafBufArr[b + 4] = u[0];
      leafBufArr[b + 5] = u[1];
      leafBufArr[b + 6] = u[2];
      leafBufArr[b + 7] = wid;
      leafBufArr[b + 8] = v[0];
      leafBufArr[b + 9] = v[1];
      leafBufArr[b + 10] = v[2];
      leafBufArr[b + 12] = n[0];
      leafBufArr[b + 13] = n[1];
      leafBufArr[b + 14] = n[2];
    }

    const camArr = new Float32Array([
      cam.eye[0], cam.eye[1], cam.eye[2], cam.focal,
      cam.right[0], cam.right[1], cam.right[2], 0,
      cam.up[0], cam.up[1], cam.up[2], 0,
      cam.forward[0], cam.forward[1], cam.forward[2], 0,
    ]);

    const wgsl = buildPlantRaytracerWGSL(W, H, numLeaves);
    const outBuf = ctx.bufferPool.acquireStorage(W * H * 3 * 4);
    const camBuf = ctx.bufferPool.acquireStorage(16 * 4);
    const leavesBuf = ctx.bufferPool.acquireStorage(numLeaves * 16 * 4);
    ctx.bufferPool.upload(camBuf, camArr);
    ctx.bufferPool.upload(leavesBuf, leafBufArr);

    await ctx.executor.runBatch([
      {
        key: wgsl,
        wgsl,
        buffers: [outBuf, camBuf, leavesBuf],
        workgroups: [Math.ceil(W / 16), Math.ceil(H / 16), 1],
      },
    ]);
    const gpuImg = await ctx.bufferPool.readFloat32(outBuf, W * H * 3);
    for (let i = 0; i < cpuImg.length; i++) {
      expect(Math.abs(gpuImg[i]! - cpuImg[i]!)).toBeLessThan(1e-3);
    }

    for (const b of [outBuf, camBuf, leavesBuf]) ctx.bufferPool.release(b);
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
  });
});
