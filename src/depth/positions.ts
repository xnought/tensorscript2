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
