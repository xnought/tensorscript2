import { shapesEqual } from "../ir/uop.js";
import { TensorProgram } from "../compiler/program.js";
import { lowerAttention, lowerConv, lowerLinear, lowerNorm, lowerResize } from "../compiler/vision.js";

import type { Tensor } from "../tensor.js";

// Build overlapping windows using only Tensor views. Repeating an axis and
// adding one to its row pitch shifts the start by one per kernel position.
function windows(x: Tensor, k: number, stride: number) {
  const [outer, len, inner] = x.shape as [number, number, number];
  const count = Math.floor((len - k) / stride) + 1;
  return x
    .unsqueeze(1)
    .expand([outer, k, len, inner])
    .reshape([outer, k * len, inner])
    .pad([
      [0, 0],
      [0, k],
      [0, 0],
    ])
    .reshape([outer, k, len + 1, inner])
    .shrink([
      [0, outer],
      [0, k],
      [0, count * stride],
      [0, inner],
    ])
    .reshape([outer, k, count, stride, inner])
    .shrink([
      [0, outer],
      [0, k],
      [0, count],
      [0, 1],
      [0, inner],
    ])
    .reshape([outer, k, count, inner]);
}

/** HWC image to [output pixels, K*K*C], with no explicit window buffer until materialization. */
export function unfold2d(x: Tensor, k: number, stride: number, pad = 0) {
  const [h, w, c] = x.shape as [number, number, number];
  if (
    x.ndim !== 3 ||
    !Number.isInteger(k) ||
    k < 1 ||
    !Number.isInteger(stride) ||
    stride < 1 ||
    stride > k ||
    !Number.isInteger(pad) ||
    pad < 0 ||
    Math.min(w, h) + 2 * pad < k
  )
    throw Error("Invalid unfold2d shape or parameters");
  if (!pad && k === stride && h % k === 0 && w % k === 0) {
    return x
      .reshape([h / k, k, w / k, k, c])
      .permute([0, 2, 1, 3, 4])
      .reshape([(h * w) / k / k, k * k * c]);
  }
  const H = h + 2 * pad,
    W = w + 2 * pad;
  const oh = Math.floor((H - k) / stride) + 1,
    ow = Math.floor((W - k) / stride) + 1;
  const a = x.pad([
    [pad, pad],
    [pad, pad],
    [0, 0],
  ]);
  const rows = windows(a.reshape([1, H, W * c]), k, stride);
  return windows(rows.reshape([k * oh, W, c]), k, stride)
    .reshape([k, oh, k, ow, c])
    .permute([1, 3, 0, 2, 4])
    .reshape([oh * ow, k * k * c]);
}

/** GELU via the same error function approximation as the packed linear epilogue. */
export function geluErf(x: Tensor) {
  const z = x.abs().mul(Math.SQRT1_2);
  const t = z.mul(0.3275911).add(1).recip();
  const p = t
    .mul(1.061405429)
    .sub(1.453152027)
    .mul(t)
    .add(1.421413741)
    .mul(t)
    .sub(0.284496736)
    .mul(t)
    .add(0.254829592)
    .mul(t);
  const e = p.mul(z.square().minimum(80).neg().exp()).neg().add(1);
  return x.mul(0.5).mul(x.lt(0).where(e.neg(), e).add(1));
}

export function selfAttention(q: Tensor, k: Tensor, v: Tensor, heads: number) {
  const [rows, dim] = q.shape as [number, number];
  if (
    q.ndim !== 2 ||
    !shapesEqual(q.shape, k.shape) ||
    !shapesEqual(q.shape, v.shape) ||
    !Number.isInteger(heads) ||
    heads < 1 ||
    dim % heads
  )
    throw Error("Expected matching [tokens, heads * channels] tensors");
  const d = dim / heads;
  const split = (x: Tensor) => x.reshape([rows, heads, d]).permute([1, 0, 2]);
  return split(q)
    .matmul(split(k).T)
    .mul(1 / Math.sqrt(d))
    .softmax(-1)
    .matmul(split(v))
    .permute([1, 0, 2])
    .reshape([rows, dim]);
}

/** Transposed convolution with kernel size == stride, IOHW weights. */
export function expand2d(x: Tensor, weight: Tensor, bias: Tensor) {
  const [h, w, c] = x.shape as [number, number, number];
  const [, co, k] = weight.shape as [number, number, number, number];
  if (
    x.ndim !== 3 ||
    weight.ndim !== 4 ||
    weight.shape[0] !== c ||
    k !== weight.shape[3] ||
    !shapesEqual(bias.shape, [co])
  )
    throw Error("Expected HWC input, square IOHW kernel and channel bias");
  return x
    .reshape([h * w, c])
    .matmul(weight.reshape([c, co * k * k]))
    .reshape([h, w, co, k, k])
    .permute([0, 3, 1, 4, 2])
    .reshape([h * k, w * k, co])
    .add(bias);
}

/** Separable, align-corners interpolation matrix [target, source]. */
export function interpolation(src: number, dst: number) {
  const data = new Float32Array(src * dst);
  for (let i = 0; i < dst; i++) {
    const x = (i * (src - 1)) / Math.max(1, dst - 1),
      j = Math.floor(x);
    data[i * src + j] = 1 - (x - j);
    if (j + 1 < src) data[i * src + j + 1] = x - j;
  }
  return data;
}

/** Reusable inference blocks. Always trace ordinary Tensor math first. */
export class VisionProgram extends TensorProgram {
  linear(x: Tensor, weight: Tensor, bias: Tensor, gelu = false) {
    if (x.ndim !== 2 || weight.ndim !== 2 || !shapesEqual(bias.shape, [weight.shape[0]!]))
      throw Error("Expected matrix inputs and channel bias");
    const y = x.matmul(weight.T).add(bias);
    return this.block(
      gelu ? geluErf(y) : y,
      this.isConstant(weight) ? (out) => lowerLinear(this, out, x, weight, bias, gelu) : undefined,
    );
  }
  norm(x: Tensor, w: Tensor, b: Tensor, eps = 1e-6) {
    if (x.ndim !== 2 || !shapesEqual(w.shape, [x.shape[1]!]) || !shapesEqual(w.shape, b.shape))
      throw Error("Expected matrix and channel affine parameters");
    return this.block(x.layerNorm(-1, eps).mul(w).add(b), (out) => lowerNorm(this, out, x, w, b, eps));
  }
  attention(q: Tensor, k: Tensor, v: Tensor, heads: number) {
    const expr = selfAttention(q, k, v, heads);
    return this.block(
      expr,
      q.shape[1]! / heads === 64 ? (out) => lowerAttention(this, out, q, k, v, heads) : undefined,
    );
  }
  conv(x: Tensor, weight: Tensor, bias?: Tensor, stride = 1, pad = 1, relu = false, skip?: Tensor) {
    const [h, w, ci] = x.shape as [number, number, number];
    const [co, channels, k, kw] = weight.shape as [number, number, number, number];
    if (
      x.ndim !== 3 ||
      weight.ndim !== 4 ||
      ci !== channels ||
      k !== kw ||
      (bias && !shapesEqual(bias.shape, [co]))
    )
      throw Error("Expected HWC input and square OIHW kernel");
    const cols = unfold2d(x, k, stride, pad);
    const matrix = weight.permute([0, 2, 3, 1]).reshape([co, k * k * ci]);
    const dim = (n: number) => Math.floor((n + 2 * pad - k) / stride) + 1;
    let y = cols.matmul(matrix.T).reshape([dim(h), dim(w), co]);
    if (bias) y = y.add(bias);
    if (relu) y = y.relu();
    if (skip && !shapesEqual(y.shape, skip.shape)) throw Error("Residual shape mismatch");
    if (skip) y = y.add(skip);
    const fast =
      this.isConstant(weight) &&
      (k === 3 ? pad === 1 && stride <= 2 && !(skip && relu) && ci % 2 === 0 : !relu && !skip);
    return this.block(
      y,
      fast ? (out) => lowerConv(this, out, x, cols, weight, bias, stride, relu, skip) : undefined,
    );
  }
  resize(x: Tensor, H: number, W: number) {
    const [h, w, c] = x.shape as [number, number, number];
    if (x.ndim !== 3 || ![H, W].every((n) => Number.isInteger(n) && n > 0))
      throw Error("Expected an HWC image and positive output dimensions");
    const rows = this.constant([H, h], () => interpolation(h, H));
    const cols = this.constant([W, w], () => interpolation(w, W));
    const y = rows.matmul(x.reshape([h, w * c])).reshape([H, w, c]);
    const expr = cols
      .matmul(y.permute([1, 0, 2]).reshape([w, H * c]))
      .reshape([W, H, c])
      .permute([1, 0, 2]);
    return this.block(expr, H > 1 && W > 1 ? (out) => lowerResize(this, out, x) : undefined);
  }
}
