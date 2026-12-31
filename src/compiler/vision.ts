// Optional lowerings for the Tensor expressions in nn/vision.ts. New schedules
// belong here rather than in a particular model's forward pass.
import type { Tensor } from "../tensor.js";
import { f32ToF16 } from "../llm/gguf.js";
import { packLinearTiledF16U32 } from "../diffusion/safetensors.js";
import {
  compileF16Conv2d3x3IR,
  compileF16LinearIR,
  compileLayerNormIR,
  compileLinearSplitReduceIR,
  compileMultiHeadAttnIR,
  planLinear,
} from "../diffusion/kernels.js";
import { TensorProgram } from "./program.js";

function pack(data: Float32Array, shape: readonly number[], tiled: boolean) {
  const [co, ci, h = 1, w = 1] = shape as [number, number, number?, number?];
  const K = ci * h * w;
  const half = new Uint16Array(data.length);
  for (let o = 0; o < co; o++)
    for (let c = 0; c < ci; c++)
      for (let p = 0; p < h * w; p++) {
        half[o * K + p * ci + c] = f32ToF16(data[o * K + c * h * w + p]!);
      }
  return tiled ? packLinearTiledF16U32(half, co, K) : new Uint32Array(half.buffer);
}

export function lowerLinear(
  g: TensorProgram,
  out: Tensor,
  x: Tensor,
  weight: Tensor,
  bias?: Tensor,
  gelu = false,
) {
  const [rows, K] = x.shape as [number, number];
  const N = weight.shape[0]!;
  const b = g.packed(weight, (data) => pack(data, weight.shape, true));
  const act = gelu ? "gelu_erf" : "none";
  const { rowThreads, kSplit, workgroups } = planLinear(rows, K, N);
  const inputs = bias ? [bias] : [];
  if (kSplit > 1) {
    const partials = g.input([kSplit, rows, N]);
    g.shader(
      partials,
      [x, b],
      compileF16LinearIR(rows, K, N, false, "none", undefined, kSplit, rowThreads, "tiled").wgsl,
      workgroups,
    );
    g.shader(out, [partials, ...inputs], compileLinearSplitReduceIR(rows, N, kSplit, !!bias, act).wgsl, [
      Math.ceil((rows * N) / 256),
      1,
      1,
    ]);
  } else {
    g.shader(
      out,
      [x, b, ...inputs],
      compileF16LinearIR(rows, K, N, !!bias, act, undefined, 1, rowThreads, "tiled").wgsl,
      workgroups,
    );
  }
}

export function lowerConv(
  g: TensorProgram,
  out: Tensor,
  x: Tensor,
  cols: Tensor,
  weight: Tensor,
  bias: Tensor | undefined,
  stride: number,
  relu: boolean,
  skip?: Tensor,
) {
  const [H, W, ci] = x.shape as [number, number, number];
  const [co, , k] = weight.shape as [number, number, number, number];
  const rows = cols.shape[0]!;
  // For a long dot product and few output tiles, parallelize K. Reuse the
  // original Tensor expression for window extraction, including padding.
  if (!relu && !skip && (k !== 3 || (k * k * ci >= 2048 && rows <= 512))) {
    lowerLinear(g, out, g.lowerTensor(cols), weight, bias);
    return;
  }
  const b = g.packed(weight, (data) => pack(data, weight.shape, false));
  g.shader(
    out,
    [x, b, ...(bias ? [bias] : []), ...(skip ? [skip] : [])],
    compileF16Conv2d3x3IR(H, W, ci, co, stride, !!bias, relu, !!skip).wgsl,
    [Math.ceil(co / (co <= 64 ? 64 : 128)), Math.ceil(rows / 64), 1],
  );
}

export function lowerNorm(g: TensorProgram, out: Tensor, x: Tensor, w: Tensor, b: Tensor, eps: number) {
  const [rows, c] = x.shape as [number, number];
  g.shader(out, [x, w, b], compileLayerNormIR(rows, c, eps).wgsl, [rows, 1, 1]);
}
export function lowerAttention(g: TensorProgram, out: Tensor, q: Tensor, k: Tensor, v: Tensor, heads: number) {
  const [n, c] = q.shape as [number, number];
  const sg = g.ctx.hasSubgroups && c / heads === 64;
  g.shader(out, [q, k, v], compileMultiHeadAttnIR(n, n, heads, c / heads, false, false, sg).wgsl, [
    Math.ceil(n / (sg ? 4 : 64)),
    heads,
    1,
  ]);
}

// Specialize the two sparse interpolation matrices into four loads per pixel.
export function lowerResize(g: TensorProgram, out: Tensor, x: Tensor) {
  const [h, w, c] = x.shape as [number, number, number];
  const [H, W] = out.shape as [number, number];
  const count = H * W * c;
  g.shader(
    out,
    [x],
    `@group(0) @binding(0) var<storage,read_write> dst:array<f32>;
 @group(0) @binding(1) var<storage,read> a:array<f32>;
 @compute @workgroup_size(256)
 fn main(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;
 if(i>=${count}u){return;}
  let x=f32((i/${c}u)%${W}u)*${(w - 1) / (W - 1)};
 let y=f32(i/${W * c}u)*${(h - 1) / (H - 1)};
 let j=(u32(y)*${w}u+u32(x))*${c}u+i%${c}u;
 let dx=select(${c}u,0u,u32(x)>=${w - 1}u);
 let dy=select(${c * w}u,0u,u32(y)>=${h - 1}u);
 dst[i]=mix(mix(a[j],a[j+dx],fract(x)),mix(a[j+dy],a[j+dy+dx],fract(x)),fract(y));
 }`,
    [Math.ceil(count / 256), 1, 1],
  );
}
