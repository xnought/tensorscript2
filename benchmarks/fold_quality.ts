/**
 * Fold-quality sweep for the SimpleFold WebGPU engine: folds the demo presets under different
 * sampler settings and scores each result against the experimental C-alpha trace.
 *
 *   pnpm tsx benchmarks/fold_quality.ts [--presets trpcage,ubiquitin] [--steps 50,100,200,500] [--tau 0.01] [--seeds 0,1,2]
 */
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { FoldEngine } from "../src/fold/engine.js";
import { buildFoldFeatures, type ResidueTable } from "../src/fold/features.js";
import { caBondStats, scoreStructure } from "../src/fold/metrics.js";
import { f16ToF32 } from "../src/llm/gguf.js";
import { initWebGPU } from "../src/runtime/device.js";
import { createFileSource } from "../src/runtime/nodeFileSource.js";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const MODEL_DIR = resolve(ROOT, ".cache/models/simplefold");

function arg(name: string, fallback: string): string {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 && process.argv[i + 1] ? process.argv[i + 1]! : fallback;
}

function loadPresetEmbedding(id: string): Float32Array {
  const raw = readFileSync(resolve(MODEL_DIR, `presets/${id}.esm.f16`));
  const u16 = new Uint16Array(raw.buffer, raw.byteOffset, raw.byteLength / 2);
  return Float32Array.from(u16, f16ToF32);
}

async function main(): Promise<void> {
  const table = JSON.parse(readFileSync(resolve(ROOT, "demo/public/fold/residues.json"), "utf8")) as ResidueTable;
  const presets = (JSON.parse(readFileSync(resolve(ROOT, "demo/public/fold/presets.json"), "utf8")) as {
    presets: { id: string; sequence: string; ca: number[] }[];
  }).presets;
  const wanted = arg("presets", presets.map((p) => p.id).join(",")).split(",");
  const stepsList = arg("steps", "50,100,200,500").split(",").map(Number);
  const taus = arg("tau", "0.01").split(",").map(Number);
  const seeds = arg("seeds", "0,1,2").split(",").map(Number);
  const maxGain = Number(arg("max-gain", "Infinity"));

  const ctx = await initWebGPU({ enableTimestamps: true });
  const src = createFileSource(resolve(MODEL_DIR, "simplefold_100M.fp16.safetensors"));
  const engine = await FoldEngine.load(src, ctx);

  console.log("preset       L    steps  tau     TM (mean / best)   RMSD A (mean / best)  CA-CA A  ms/step  total s");
  for (const p of presets.filter((x) => wanted.includes(x.id))) {
    const feats = buildFoldFeatures(p.sequence, table);
    await engine.setSequence(feats, loadPresetEmbedding(p.id));
    for (const tau of taus) {
      for (const steps of stepsList) {
        let tmSum = 0, tmBest = 0, rmsdSum = 0, rmsdBest = Infinity, caSum = 0, msSum = 0, totalSum = 0;
        for (const seed of seeds) {
          const res = await engine.fold({ steps, tau, seed, maxGain });
          const ca = new Float32Array(feats.M * 3);
          for (let m = 0; m < feats.M; m++) ca.set(res.coords.subarray(feats.caIndex[m]! * 3, feats.caIndex[m]! * 3 + 3), m * 3);
          const sc = scoreStructure(ca, p.ca, feats.M);
          tmSum += sc.tm;
          tmBest = Math.max(tmBest, sc.tm);
          rmsdSum += sc.rmsd;
          rmsdBest = Math.min(rmsdBest, sc.rmsd);
          caSum += caBondStats(ca, feats.M).mean;
          msSum += res.stepMs;
          totalSum += res.totalMs;
        }
        const n = seeds.length;
        console.log(
          `${p.id.padEnd(11)} ${String(feats.M).padStart(3)}  ${String(steps).padStart(5)}  ${tau.toFixed(3).padEnd(6)}  ` +
            `${(tmSum / n).toFixed(3)} / ${tmBest.toFixed(3)}      ${(rmsdSum / n).toFixed(2).padStart(6)} / ${rmsdBest.toFixed(2).padStart(6)}       ` +
            `${(caSum / n).toFixed(2)}    ${(msSum / n).toFixed(1).padStart(5)}   ${(totalSum / n / 1000).toFixed(2)}`,
        );
      }
    }
  }
  engine.dispose();
  src.close();
  ctx.destroy();
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
