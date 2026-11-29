import { initWebGPU } from "../src/index.js";
import { mediumBenchmarks } from "./medium.js";
import { quickBenchmarks } from "./quick.js";
import { type BenchTier, runBenchmarks } from "./runner.js";

function parseArgs(argv: string[]) {
  const tiers: BenchTier[] = [];
  let filter: string | undefined;
  let runsOverride: number | undefined;
  let flushL2 = false;
  let savePath: string | undefined;
  let comparePath: string | undefined;

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]!;
    if (arg === "--tier" && argv[i + 1]) {
      tiers.push(...(argv[++i]!.split(",") as BenchTier[]));
    } else if (arg === "--filter" && argv[i + 1]) {
      filter = argv[++i]!;
    } else if (arg === "--runs" && argv[i + 1]) {
      runsOverride = Number(argv[++i]!);
    } else if (arg === "--flush-l2") {
      flushL2 = true;
    } else if (arg === "--save" && argv[i + 1]) {
      savePath = argv[++i]!;
    } else if (arg === "--compare" && argv[i + 1]) {
      comparePath = argv[++i]!;
    }
  }
  return { tiers, filter, runsOverride, flushL2, savePath, comparePath };
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  const ctx = await initWebGPU({ maxStorageBuffersPerShader: 8 });

  console.log(
    `WebGPU initialized (timestamp-query: ${ctx.hasTimestampQuery}, f16: ${ctx.hasF16}, maxStorageBufs: ${ctx.maxStorageBuffersPerShader})`,
  );

  try {
    await runBenchmarks([...quickBenchmarks, ...mediumBenchmarks], ctx, opts);
    const pool = ctx.bufferPool.getStats();
    const exec = ctx.executor.getStats();
    console.log(
      `\nRuntime summary: activeBuffers=${pool.activeBuffers} (leaks=0? ${pool.activeBuffers === 0}), poolHits=${pool.poolHits}/${pool.poolHits + pool.poolMisses}, pipelineCacheHits=${exec.pipelineCacheHits}/${exec.pipelineCacheHits + exec.pipelineCacheMisses}`,
    );
  } finally {
    ctx.destroy();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
