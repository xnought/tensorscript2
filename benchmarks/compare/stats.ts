/** Warm latency and unscaled median absolute deviation in milliseconds. */
export function latency(samples: number[]) {
  if (!samples.length || samples.some((n) => !Number.isFinite(n) || n <= 0)) {
    throw Error("Expected positive, finite timings");
  }
  const median = (xs: number[]) => {
    const sorted = [...xs].sort((a, b) => a - b);
    return (sorted[(sorted.length - 1) >> 1]! + sorted[sorted.length >> 1]!) / 2;
  };
  const ms = median(samples);
  return { ms, mad: median(samples.map((x) => Math.abs(x - ms))) };
}

export function formatMs(ms: number, mad: number) {
  const format = (value: number) => (Math.round(value * 1000 + 1e-9) / 1000).toFixed(3);
  return `${format(ms)} ± ${format(mad)}`;
}
