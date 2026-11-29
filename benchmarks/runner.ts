import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { dirname } from "node:path";
import type { RuntimeContext } from "../src/runtime/device.js";

export type BenchTier = "quick" | "medium" | "long";

export interface BenchCase {
  id: string;
  name: string;
  tier: BenchTier;
  category: string;
  /** Approximate bytes read+written by optimal fused kernel (for effective GB/s). */
  bytes?: number;
  /** Approximate FLOPs (for effective GFLOP/s). */
  flops?: number;
  /** Number of warm iterations (defaults by tier). */
  runs?: number;
  /** Setup inputs once; returns `{ run, verify?, teardown }` */
  setup(ctx: RuntimeContext): Promise<{
    /** Execute one iteration and return `{ dispatches, gpuTimeMs? }`. */
    run(profileGpu: boolean): Promise<{ dispatches: number; gpuTimeMs?: number }>;
    /** Optional correctness check run once before timing. */
    verify?(): Promise<void>;
    teardown(): void;
  }>;
}

export interface BenchResult {
  id: string;
  name: string;
  tier: BenchTier;
  category: string;
  coldMs: number;
  warmMedianMs: number;
  warmP95Ms: number;
  gpuMinMs?: number;
  gpuMedianMs?: number;
  hostMs?: number;
  dispatches: number;
  gbPerSec?: number;
  gflopPerSec?: number;
}

function median(vals: number[]): number {
  const sorted = [...vals].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0
    ? (sorted[mid - 1]! + sorted[mid]!) / 2
    : sorted[mid]!;
}

function percentile(vals: number[], p: number): number {
  const sorted = [...vals].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.floor(sorted.length * p));
  return sorted[idx]!;
}

export async function runBenchmarks(
  cases: readonly BenchCase[],
  ctx: RuntimeContext,
  options: {
    tiers?: BenchTier[];
    filter?: string;
    runsOverride?: number;
    flushL2?: boolean;
    savePath?: string;
    comparePath?: string;
  } = {},
): Promise<BenchResult[]> {
  // Optional L2 cache flusher (Triton/tinygrad style): 8 MB dummy fill between runs
  let l2FlushBuf: ReturnType<typeof ctx.bufferPool.acquireStorage> | undefined;
  let l2FlushData: Uint32Array | undefined;
  if (options.flushL2) {
    l2FlushBuf = ctx.bufferPool.acquireStorage(8 * 1024 * 1024);
    l2FlushData = new Uint32Array(2 * 1024 * 1024);
  }
  const selected = cases.filter((c) => {
    if (options.tiers && options.tiers.length > 0 && !options.tiers.includes(c.tier)) {
      return false;
    }
    if (options.filter) {
      const f = options.filter.toLowerCase();
      return (
        c.id.toLowerCase().includes(f) ||
        c.name.toLowerCase().includes(f) ||
        c.category.toLowerCase().includes(f)
      );
    }
    return true;
  });

  let baseline: Map<string, BenchResult> | undefined;
  if (options.comparePath) {
    const raw = JSON.parse(readFileSync(options.comparePath, "utf-8")) as BenchResult[];
    baseline = new Map(raw.map((r) => [r.id, r]));
  }

  const results: BenchResult[] = [];

  for (const bench of selected) {
    process.stdout.write(`Running ${bench.id}... `);
    const harness = await bench.setup(ctx);
    try {
      if (harness.verify) {
        await harness.verify();
      }

      // Cold run (includes any uncached pipeline compile)
      const t0 = performance.now();
      const coldInfo = await harness.run(false);
      await ctx.executor.sync();
      const coldMs = performance.now() - t0;

      // Warmup
      await harness.run(false);
      await ctx.executor.sync();

      const runs =
        options.runsOverride ??
        bench.runs ??
        (bench.tier === "quick" ? 15 : bench.tier === "medium" ? 10 : 3);

      const wallTimes: number[] = [];
      const gpuTimes: number[] = [];

      for (let i = 0; i < runs; i++) {
        if (l2FlushBuf && l2FlushData) {
          ctx.bufferPool.upload(l2FlushBuf, l2FlushData);
          await ctx.executor.sync();
        }
        const s = performance.now();
        const info = await harness.run(ctx.hasTimestampQuery);
        await ctx.executor.sync();
        wallTimes.push(performance.now() - s);
        if (info.gpuTimeMs !== undefined) gpuTimes.push(info.gpuTimeMs);
      }

      const warmMedianMs = median(wallTimes);
      const warmP95Ms = percentile(wallTimes, 0.95);
      const gpuMinMs = gpuTimes.length > 0 ? Math.min(...gpuTimes) : undefined;
      const gpuMedianMs = gpuTimes.length > 0 ? median(gpuTimes) : undefined;
      const hostMs = gpuMedianMs !== undefined ? Math.max(0, warmMedianMs - gpuMedianMs) : undefined;
      const metricMs = gpuMinMs && gpuMinMs > 0 ? gpuMinMs : (gpuMedianMs ?? warmMedianMs);

      const gbPerSec =
        bench.bytes && metricMs > 0 ? bench.bytes / (metricMs * 1e6) : undefined;
      const gflopPerSec =
        bench.flops && metricMs > 0 ? bench.flops / (metricMs * 1e6) : undefined;

      results.push({
        id: bench.id,
        name: bench.name,
        tier: bench.tier,
        category: bench.category,
        coldMs,
        warmMedianMs,
        warmP95Ms,
        gpuMinMs,
        gpuMedianMs,
        hostMs,
        dispatches: coldInfo.dispatches,
        gbPerSec,
        gflopPerSec,
      });
      console.log(`done (${warmMedianMs.toFixed(3)} ms)`);
    } finally {
      harness.teardown();
    }
  }

  if (l2FlushBuf) ctx.bufferPool.release(l2FlushBuf);

  printTable(results, baseline);

  if (options.savePath) {
    mkdirSync(dirname(options.savePath), { recursive: true });
    writeFileSync(options.savePath, JSON.stringify(results, null, 2));
    console.log(`\nSaved results to ${options.savePath}`);
  }

  return results;
}

function printTable(results: BenchResult[], baseline?: Map<string, BenchResult>): void {
  const header = [
    "ID".padEnd(10),
    "Name".padEnd(36),
    "Kernels".padStart(7),
    "Wall ms".padStart(9),
    "GPU min".padStart(9),
    "Host ms".padStart(9),
    "Throughput".padStart(12),
    ...(baseline ? ["vs Base".padStart(10)] : []),
  ].join(" | ");

  console.log("\n" + header);
  console.log("-".repeat(header.length));

  for (const r of results) {
    const throughput = r.gflopPerSec
      ? `${r.gflopPerSec.toFixed(1)} GF/s`
      : r.gbPerSec
        ? `${r.gbPerSec.toFixed(1)} GB/s`
        : "-";

    let cmp = "";
    if (baseline) {
      const b = baseline.get(r.id);
      if (b) {
        const cur = r.gpuMinMs ?? r.warmMedianMs;
        const prev = b.gpuMinMs ?? b.warmMedianMs;
        const ratio = prev / cur;
        cmp = `${ratio.toFixed(2)}x`;
      } else {
        cmp = "new";
      }
    }

    const row = [
      r.id.padEnd(10),
      r.name.slice(0, 36).padEnd(36),
      String(r.dispatches).padStart(7),
      r.warmMedianMs.toFixed(3).padStart(9),
      (r.gpuMinMs !== undefined ? r.gpuMinMs.toFixed(3) : "-").padStart(9),
      (r.hostMs !== undefined ? r.hostMs.toFixed(3) : "-").padStart(9),
      throughput.padStart(12),
      ...(baseline ? [cmp.padStart(10)] : []),
    ].join(" | ");

    console.log(row);
  }
}
