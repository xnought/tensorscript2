// DINOv2 learned positions are defined on a 37x37 grid. Match torch bicubic
// (half-pixel centers, border replication, a=-0.75), once per input shape.
export function positions(src: Float32Array, cls: Float32Array, w: number, h: number) {
  const dst = new Float32Array((w * h + 1) * 384);
  for (let k = 0; k < 384; k++) dst[k] = src[k]! + cls[k]!;
  function taps(i: number, n: number) {
    const p = ((i + 0.5) * 37) / n - 0.5;
    return [-1, 0, 1, 2].map((offset) => {
      const j = Math.floor(p) + offset;
      const t = Math.abs(j - p);
      return {
        index: Math.max(0, Math.min(36, j)),
        weight: t <= 1 ? 1 + t * t * (1.25 * t - 2.25) : 3 + t * (-6 + t * (3.75 - 0.75 * t)),
      };
    });
  }
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const start = (1 + y * w + x) * 384;
      for (const b of taps(y, h))
        for (const a of taps(x, w)) {
          const base = (1 + b.index * 37 + a.index) * 384;
          for (let c = 0; c < 384; c++) dst[start + c] = dst[start + c]! + src[base + c]! * a.weight * b.weight;
        }
    }
  return dst;
}

// Small NHWC kernels, with a single output binding and read-only inputs.
export function elementwise(n: number, inputs: string[], expr: string) {
  return `@group(0) @binding(0) var<storage, read_write> dst:array<f32>;
${inputs.map((name, i) => `@group(0) @binding(${i + 1}) var<storage,read> ${name}:array<f32>;`).join("\n")}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;
 if(i>=${n}u){return;}
 ${expr}
}`;
}
export function patchify(w: number) {
  return `let p=i/588u;
 let x=(p%${w / 14}u)*14u+(i/3u)%14u;
 let y=(p/${w / 14}u)*14u+(i/42u)%14u;
 dst[i]=rgb[(y*${w}u+x)*3u+i%3u];`;
}
export function bilinear(w: number, h: number, W: number, H: number, c: number) {
  return `let x=f32((i/${c}u)%${W}u)*${(w - 1) / (W - 1)};
 let y=f32(i/${W * c}u)*${(h - 1) / (H - 1)};
 let j=(u32(y)*${w}u+u32(x))*${c}u+i%${c}u;
 let dx=select(${c}u,0u,u32(x)>=${w - 1}u);
 let dy=select(${c * w}u,0u,u32(y)>=${h - 1}u);
 dst[i]=mix(mix(a[j],a[j+dx],fract(x)),mix(a[j+dy],a[j+dy+dx],fract(x)),fract(y));`;
}
// Non-overlapping transposed convolution (kernel == stride). PyTorch IOHW.
export function expand(w: number, c: number, s: number) {
  return `let x=(i/${c}u)%${w * s}u;
 let y=i/${w * s * c}u;
 let a0=((y/${s}u)*${w}u+x/${s}u)*${c}u;
 let k0=(i%${c}u)*${s * s}u+(y%${s}u)*${s}u+x%${s}u;
 var sum=bias[i%${c}u];
 for(var k=0u;k<${c}u;k++){sum+=a[a0+k]*weight[k0+k*${c * s * s}u];}
 dst[i]=sum;`;
}
