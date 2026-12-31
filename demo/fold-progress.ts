/** Count unique checkpoint bytes, including out-of-order parallel reads.
 * ZIP metadata probes and alignment slack can overlap neighboring ranges. */
export class RangeProgress {
  private readonly ranges: [number, number][] = [];
  private covered = 0;

  constructor(private readonly total: number) {}

  add(start: number, length: number): number {
    let end = start + length;
    if (start < 0 || length < 0 || end > this.total) throw Error("Invalid checkpoint range");
    let i = 0;
    while (i < this.ranges.length && this.ranges[i]![1] < start) i++;
    const first = i;
    while (i < this.ranges.length && this.ranges[i]![0] <= end) {
      const [lo, hi] = this.ranges[i++]!;
      this.covered -= hi - lo;
      start = Math.min(start, lo);
      end = Math.max(end, hi);
    }
    this.ranges.splice(first, i - first, [start, end]);
    this.covered += end - start;
    return this.covered;
  }
}
