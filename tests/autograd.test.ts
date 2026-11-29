import { afterAll, beforeAll, describe, expect, it } from "vitest";
import {
  adamStep,
  computeDepthOrderMask,
  evalUOpCPU64,
  getLiveBufferCount,
  grad,
  initWebGPU,
  jit,
  makeOrbitCamera,
  renderSplats3DJit,
  type RuntimeContext,
  Tensor,
} from "../src/index.js";

/**
 * IEEE-754 float64 central finite-difference gradcheck!
 * Projects `fn(...inputs)` against a fixed random cotangent `v` so we verify
 * full Vector-Jacobian Products for arbitrary-shaped outputs.
 */
async function gradcheck(
  fn: (...inputs: Tensor[]) => Tensor,
  inputs: Tensor[],
  ctx: RuntimeContext,
  eps = 1e-5,
  atol = 1e-3,
  rtol = 1e-3,
  extraBuffers: Tensor[] = [],
): Promise<void> {
  // Read input data + any captured constant buffers to f64
  const inputData = new Map<number, Float64Array>();
  const inputIds: number[] = [];
  for (const inp of inputs) {
    const id = (inp.uop.arg as { bufferId: number }).bufferId;
    inputIds.push(id);
    inputData.set(id, new Float64Array(await inp.data()));
  }
  for (const eb of extraBuffers) {
    const id = (eb.uop.arg as { bufferId: number }).bufferId;
    inputData.set(id, new Float64Array(await eb.data()));
  }

  // Build scalar loss = sum(fn(...inputs) * proj)
  const out = fn(...inputs);
  const proj = Tensor.rand(out.shape, 999, ctx);
  const projId = (proj.uop.arg as { bufferId: number }).bufferId;
  inputData.set(projId, new Float64Array(await proj.data()));

  const scalarLoss = out.mul(proj).sum();
  const lossUOp = scalarLoss.uop;

  // Analytical GPU gradients
  const analyticalTensors = grad(scalarLoss, inputs);
  await Tensor.realizeAll(analyticalTensors);
  const analyticalDatas = await Promise.all(analyticalTensors.map((g) => g.data()));

  // Numerical f64 central-difference gradients
  for (let argIdx = 0; argIdx < inputs.length; argIdx++) {
    const id = inputIds[argIdx]!;
    const orig = inputData.get(id)!;
    const gpuGrad = analyticalDatas[argIdx]!;
    expect(gpuGrad.length).toBe(orig.length);

    for (let j = 0; j < orig.length; j++) {
      const saved = orig[j]!;
      orig[j] = saved + eps;
      const fPlus = evalUOpCPU64(lossUOp, inputData)[0]!;
      orig[j] = saved - eps;
      const fMinus = evalUOpCPU64(lossUOp, inputData)[0]!;
      orig[j] = saved;

      const numGrad = (fPlus - fMinus) / (2 * eps);
      const aGrad = gpuGrad[j]!;
      const diff = Math.abs(aGrad - numGrad);
      const tol = atol + rtol * Math.abs(numGrad);
      if (diff > tol) {
        throw new Error(
          `gradcheck failed on arg[${argIdx}][${j}]: gpu=${aGrad}, numerical=${numGrad} (diff=${diff}, tol=${tol})`,
        );
      }
    }
  }

  proj.dispose();
  for (const g of analyticalTensors) g.dispose();
}

describe("Phase 5: Functional Autograd & f64 Gradcheck Verification", () => {
  let ctx: RuntimeContext;

  beforeAll(async () => {
    ctx = await initWebGPU({ maxStorageBuffersPerShader: 8 });
  });

  afterAll(() => {
    ctx.destroy();
  });

  it("passes f64 gradcheck for elementwise unary & binary ops (including div, pow, sigmoid, tanh)", async () => {
    // Keep values away from 0/discontinuities for finite-diff stability
    const a = Tensor.fromArray([0.7, 1.3, 2.1, 0.5, 1.8, 0.9], [2, 3], ctx);
    const b = Tensor.fromArray([1.2, 0.6, 1.5, 2.0, 0.8, 1.4], [2, 3], ctx);

    await gradcheck(
      (x, y) =>
        x
          .div(y)
          .add(x.mul(y).sin())
          .sub(y.cos().exp())
          .add(x.sqrt().log())
          .add(x.pow(2.5))
          .add(y.recip().sigmoid())
          .add(x.sub(1.0).tanh()),
      [a, b],
      ctx,
    );

    a.dispose();
    b.dispose();
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
  });

  it("passes f64 gradcheck for movement ops & broadcast bias (fixing v1 expand bug!)", async () => {
    const x = Tensor.rand([4, 3], 10, ctx);
    const bias = Tensor.rand([1, 3], 11, ctx);
    const scale = Tensor.rand([3], 12, ctx);

    await gradcheck(
      (inp, b, s) =>
        inp
          .add(b)
          .mul(s)
          .T.pad([
            [1, 0],
            [0, 1],
          ])
          .shrink([
            [0, 3],
            [1, 5],
          ])
          .reshape([6, 2]),
      [x, bias, scale],
      ctx,
    );

    x.dispose();
    bias.dispose();
    scale.dispose();
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
  });

  it("passes f64 gradcheck for reductions, softmax, and layerNorm", async () => {
    const x = Tensor.rand([3, 5], 20, ctx);

    await gradcheck((t) => t.softmax(-1), [x], ctx);
    await gradcheck((t) => t.layerNorm(-1, 1e-4), [x], ctx);
    await gradcheck((t) => t.max(-1).add(t.sum(-1)), [x], ctx);

    x.dispose();
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
  });

  it("passes f64 gradcheck for diamond DAGs, matmul (NN/TN/NT), and 4D batched attention", async () => {
    const a = Tensor.rand([4, 5], 30, ctx);
    const b = Tensor.rand([5, 3], 31, ctx);
    const bias = Tensor.rand([1, 3], 32, ctx);

    // Residual diamond + matmul + bias + relu
    await gradcheck(
      (x, w, bi) => {
        const h = x.matmul(w).add(bi).relu();
        return h.mul(h).add(h.sin());
      },
      [a, b, bias],
      ctx,
    );

    // Transposed matmul (A.T @ B)
    const aT = Tensor.rand([5, 4], 33, ctx);
    await gradcheck((x, w) => x.T.matmul(w), [aT, b], ctx);

    // 4D Batched attention backward
    const q = Tensor.rand([2, 2, 3, 4], 34, ctx);
    const k = Tensor.rand([2, 2, 3, 4], 35, ctx);
    const v = Tensor.rand([2, 2, 3, 4], 36, ctx);
    await gradcheck(
      (qq, kk, vv) => qq.matmul(kk.T).mul(0.5).softmax(-1).matmul(vv),
      [q, k, v],
      ctx,
    );

    for (const t of [a, b, bias, aT, q, k, v]) t.dispose();
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
  });

  it("passes f64 gradcheck for differentiable 2D Gaussian Splatting renderer", async () => {
    // 4x4 grid, 3 anisotropic rotated 2D Gaussians
    const H = 4;
    const W = 4;
    const G = 3;
    const gxArr = new Float32Array(H * W);
    const gyArr = new Float32Array(H * W);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        gxArr[y * W + x] = (x / (W - 1)) * 2 - 1;
        gyArr[y * W + x] = (y / (H - 1)) * 2 - 1;
      }
    }
    const gridX = Tensor.fromArray(gxArr, [H, W, 1], ctx);
    const gridY = Tensor.fromArray(gyArr, [H, W, 1], ctx);

    const mx = Tensor.fromArray([-0.3, 0.2, 0.5], [1, 1, G], ctx);
    const my = Tensor.fromArray([0.1, -0.4, 0.2], [1, 1, G], ctx);
    const logSx = Tensor.fromArray([-1.0, -0.8, -1.2], [1, 1, G], ctx);
    const logSy = Tensor.fromArray([-0.9, -1.1, -0.7], [1, 1, G], ctx);
    const theta = Tensor.fromArray([0.3, -0.5, 0.8], [1, 1, G], ctx);
    const color = Tensor.rand([1, 1, G, 3], 40, ctx);

    await gradcheck(
      (x0, y0, lsx, lsy, th, col) => {
        const dx = gridX.sub(x0);
        const dy = gridY.sub(y0);
        const c = th.cos();
        const s = th.sin();
        const rx = dx.mul(c).add(dy.mul(s));
        const ry = dy.mul(c).sub(dx.mul(s));
        const invSx = lsx.neg().exp();
        const invSy = lsy.neg().exp();
        const q = rx.mul(invSx).square().add(ry.mul(invSy).square());
        const weight = q.mul(-0.5).exp().unsqueeze(-1); // [H, W, G, 1]
        return weight.mul(col.sigmoid()).sum(-2); // [H, W, 3]
      },
      [mx, my, logSx, logSy, theta, color],
      ctx,
      1e-5,
      2e-3,
      2e-3,
      [gridX, gridY],
    );

    for (const t of [gridX, gridY, mx, my, logSx, logSy, theta, color]) t.dispose();
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
  });

  it("passes f64 gradcheck for differentiable 3D Gaussian Splatting (3D projection + front-to-back transmittance)", async () => {
    const H = 4;
    const W = 4;
    const G = 3;
    const gu = new Float32Array(H * W);
    const gv = new Float32Array(H * W);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        gu[y * W + x] = (x / (W - 1)) * 2 - 1;
        gv[y * W + x] = 1 - (y / (H - 1)) * 2;
      }
    }
    const gridU = Tensor.fromArray(gu, [H * W, 1], ctx);
    const gridV = Tensor.fromArray(gv, [H * W, 1], ctx);
    const bg = Tensor.fromArray([0.06, 0.08, 0.13], [1, 3], ctx);

    const cam = makeOrbitCamera(0.4, 0.2, 3.2, 1.6);
    const camEye = Tensor.fromArray(cam.eye, [1, 3], ctx);
    const camRot = Tensor.fromArray(
      [
        cam.right[0], cam.up[0], cam.forward[0],
        cam.right[1], cam.up[1], cam.forward[1],
        cam.right[2], cam.up[2], cam.forward[2],
      ],
      [3, 3],
      ctx,
    );

    const posArr = new Float32Array([-0.2, 0.1, 0.3, 0.3, -0.2, -0.1, 0.0, 0.25, -0.4]);
    const depthMask = Tensor.fromArray(computeDepthOrderMask(posArr, cam, G), [G, G], ctx);

    const pos = Tensor.fromArray(posArr, [G, 3], ctx);
    const logScale = Tensor.fromArray(
      [-2.1, -2.3, -2.0, -1.9, -2.2, -2.1, -2.0, -1.8, -2.2],
      [G, 3],
      ctx,
    );
    const quat = Tensor.fromArray(
      [1, 0.1, -0.05, 0.08, 1, -0.1, 0.12, -0.04, 1, 0.05, 0.07, -0.1],
      [G, 4],
      ctx,
    );
    const logitAlpha = Tensor.fromArray([0.4, -0.2, 0.6], [1, G], ctx);
    const rgb = Tensor.rand([G, 3], 77, ctx);

    await gradcheck(
      (p, ls, q, la, col) =>
        renderSplats3DJit(
          gridU,
          gridV,
          bg,
          camEye,
          camRot,
          depthMask,
          p,
          ls,
          q,
          la,
          col,
          1.6,
          H,
          W,
          G,
        ),
      [pos, logScale, quat, logitAlpha, rgb],
      ctx,
      1e-5,
      3e-3,
      3e-3,
      [gridU, gridV, bg, camEye, camRot, depthMask],
    );

    for (const t of [
      gridU,
      gridV,
      bg,
      camEye,
      camRot,
      depthMask,
      pos,
      logScale,
      quat,
      logitAlpha,
      rgb,
    ]) {
      t.dispose();
    }
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
  });

  it("overfits a synthetic batch with jit(MLP + autograd + Adam) and 0 GPU leaks", async () => {
    const X = Tensor.rand([16, 8], 50, ctx);
    const Y = Tensor.rand([16, 4], 51, ctx);

    let w1 = Tensor.rand([8, 16], 52, ctx);
    let b1 = Tensor.zeros([1, 16], ctx);
    let w2 = Tensor.rand([16, 4], 53, ctx);
    let b2 = Tensor.zeros([1, 4], ctx);
    await Tensor.realizeAll([b1, b2]);

    let m = [
      Tensor.zeros([8, 16], ctx),
      Tensor.zeros([1, 16], ctx),
      Tensor.zeros([16, 4], ctx),
      Tensor.zeros([1, 4], ctx),
    ];
    let v = [
      Tensor.zeros([8, 16], ctx),
      Tensor.zeros([1, 16], ctx),
      Tensor.zeros([16, 4], ctx),
      Tensor.zeros([1, 4], ctx),
    ];
    await Tensor.realizeAll([...m, ...v]);

    let stepNum = 1;
    const trainStep = jit(
      (
        x: Tensor,
        y: Tensor,
        p0: Tensor,
        p1: Tensor,
        p2: Tensor,
        p3: Tensor,
        m0: Tensor,
        m1: Tensor,
        m2: Tensor,
        m3: Tensor,
        v0: Tensor,
        v1: Tensor,
        v2: Tensor,
        v3: Tensor,
      ) => {
        const params = [p0, p1, p2, p3];
        const pred = x.matmul(p0).add(p1).relu().matmul(p2).add(p3);
        const loss = pred.mseLoss(y);
        const grads = grad(loss, params);
        const upd = adamStep(params, grads, [m0, m1, m2, m3], [v0, v1, v2, v3], stepNum, 0.05);
        return [loss, ...upd.params, ...upd.m, ...upd.v];
      },
      ctx,
    );

    let firstLoss = 0;
    let lastLoss = 0;

    for (let s = 1; s <= 40; s++) {
      stepNum = s;
      const out = await trainStep(X, Y, w1, b1, w2, b2, m[0]!, m[1]!, m[2]!, m[3]!, v[0]!, v[1]!, v[2]!, v[3]!);
      const lossVal = (await out[0]!.data())[0]!;
      if (s === 1) firstLoss = lossVal;
      lastLoss = lossVal;

      // Dispose old state & loss
      out[0]!.dispose();
      for (const old of [w1, b1, w2, b2, ...m, ...v]) old.dispose();
      w1 = out[1]!;
      b1 = out[2]!;
      w2 = out[3]!;
      b2 = out[4]!;
      m = [out[5]!, out[6]!, out[7]!, out[8]!];
      v = [out[9]!, out[10]!, out[11]!, out[12]!];
    }

    expect(lastLoss).toBeLessThan(firstLoss * 0.15);

    for (const t of [X, Y, w1, b1, w2, b2, ...m, ...v]) t.dispose();
    expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
    expect(getLiveBufferCount()).toBe(0);
  });
});
