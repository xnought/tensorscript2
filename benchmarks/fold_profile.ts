/**
 * Per-kernel GPU profile of one SimpleFold sampler step (hardware `timestamp-query`).
 *
 *   pnpm tsx benchmarks/fold_profile.ts [--preset ubiquitin] [--runs 20] [--top 14]
 *
 * Prints the stage totals, every dispatch family ranked by GPU time (with achieved GFLOP/s for
 * the GEMMs), and unprofiled wall-clock ms/step for a full fold.
 */
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { FoldEngine } from "../src/fold/engine.js";
import { buildFoldFeatures, type ResidueTable } from "../src/fold/features.js";
import { centerCoords, gaussianSource, logTimesteps } from "../src/fold/sampler.js";
import { f16ToF32 } from "../src/llm/gguf.js";
import { initWebGPU } from "../src/runtime/device.js";
import { createFileSource } from "../src/runtime/nodeFileSource.js";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const MODEL_DIR = resolve(ROOT, ".cache/models/simplefold");

function arg(name: string, fallback: string): string {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 && process.argv[i + 1] ? process.argv[i + 1]! : fallback;
}

async function main(): Promise<void> {
  const presetId = arg("preset", "ubiquitin");
  const runs = Number(arg("runs", "20"));
  const top = Number(arg("top", "14"));
  const table = JSON.parse(readFileSync(resolve(ROOT, "demo/public/fold/residues.json"), "utf8")) as ResidueTable;
  const presets = (JSON.parse(readFileSync(resolve(ROOT, "demo/public/fold/presets.json"), "utf8")) as {
    presets: { id: string; sequence: string }[];
  }).presets;
  const preset = presets.find((p) => p.id === presetId);
  if (!preset) throw new Error(`unknown preset ${presetId}`);
  const raw = readFileSync(resolve(MODEL_DIR, `presets/${preset.id}.esm.f16`));
  const emb = Float32Array.from(new Uint16Array(raw.buffer, raw.byteOffset, raw.byteLength / 2), f16ToF32);

  const ctx = await initWebGPU({ enableTimestamps: true });
  const src = createFileSource(resolve(MODEL_DIR, "simplefold_100M.fp16.safetensors"));
  const engine = await FoldEngine.load(src, ctx);
  const feats = buildFoldFeatures(preset.sequence, table);
  await engine.setSequence(feats, emb);
  const steps = 20;
  const times = logTimesteps(steps);
  await engine.setSchedule(times.subarray(0, steps));
  const y = gaussianSource(0)(feats.N * 3);
  centerCoords(y, feats.atomPadMask);

  // Warm up pipelines, then take the per-kernel minimum over `runs` profiled evaluations.
  await engine.velocity(y, 10);
  const best = new Map<string, { stage: string; ms: number; count: number }>();
  let bestTotal = Infinity;
  for (let r = 0; r < runs; r++) {
    const res = await engine.velocity(y, 10, { profileGpu: true });
    if (!res.kernelGpuMs) throw new Error("timestamp-query unavailable");
    bestTotal = Math.min(bestTotal, res.gpuMs ?? Infinity);
    const sums = new Map<string, { stage: string; ms: number; count: number }>();
    for (const k of res.kernelGpuMs) {
      const family = `${k.stage}:${k.label.replace(/^(trunk)\d+_/, "$1_")}`;
      const cur = sums.get(family) ?? { stage: k.stage, ms: 0, count: 0 };
      cur.ms += k.ms;
      cur.count++;
      sums.set(family, cur);
    }
    for (const [key, v] of sums) {
      const prev = best.get(key);
      if (!prev || v.ms < prev.ms) best.set(key, v);
    }
  }

  const stageMs = new Map<string, number>();
  let sumMin = 0;
  for (const v of best.values()) {
    stageMs.set(v.stage, (stageMs.get(v.stage) ?? 0) + v.ms);
    sumMin += v.ms;
  }
  console.log(`\n${preset.id}: ${feats.M} residues, ${feats.N} atom tokens, ${engine.stepDispatchCount} dispatches/step`);
  console.log(`GPU ms/step: best whole step ${bestTotal.toFixed(2)}, sum of per-family minima ${sumMin.toFixed(2)}`);
  for (const [stage, ms] of stageMs) console.log(`  ${stage.padEnd(9)} ${ms.toFixed(2).padStart(7)} ms  ${((ms / sumMin) * 100).toFixed(0).padStart(3)}%`);

  // GEMM sizes for achieved-throughput estimates: rows x in x out per family
  const { M, N } = feats;
  const gemm: Record<string, [number, number, number]> = {
    "trunk:trunk_qkv": [M, 768, 2304],
    "trunk:trunk_attn_proj": [M, 768, 768],
    "trunk:trunk_mlp_w13": [M, 768, 4096],
    "trunk:trunk_mlp_w2": [M, 2048, 768],
    "trunk:esm_cat_latent": [M, 768, 768],
    "atom_enc:atom_pos_proj": [N, 771, 768],
    "atom_enc:atom_in_coord": [N, 768, 768],
    "atom_enc:context2atom": [N, 768, 256],
    "atom_enc:atom2latent": [N, 256, 768],
    "atom_enc:enc_qkv": [N, 256, 768],
    "atom_enc:enc_attn_proj": [N, 256, 256],
    "atom_enc:enc_mlp_w13": [N, 256, 1536],
    "atom_enc:enc_mlp_w2": [N, 768, 256],
    "atom_dec:latent2atom0": [N, 768, 768],
    "atom_dec:latent2atom3": [N, 768, 256],
    "atom_dec:dec_qkv": [N, 256, 768],
    "atom_dec:dec_attn_proj": [N, 256, 256],
    "atom_dec:dec_mlp_w13": [N, 256, 1536],
    "atom_dec:dec_mlp_w2": [N, 768, 256],
    "atom_dec:final_linear": [N, 256, 3],
  };
  console.log(`\n  ${"kernel family".padEnd(30)} ${"calls".padStart(5)} ${"GPU ms".padStart(8)} ${"share".padStart(6)}  ${"GEMM rows x K x N".padEnd(20)} GFLOP/s`);
  const ranked = [...best.entries()].sort((a, b) => b[1].ms - a[1].ms);
  let flopsTotal = 0;
  for (const [key, v] of ranked.slice(0, top)) {
    const g = gemm[key];
    let extra = "";
    if (g) {
      const flops = 2 * g[0] * g[1] * g[2] * v.count;
      extra = `${`${g[0]} x ${g[1]} x ${g[2]}`.padEnd(20)} ${(flops / (v.ms / 1000) / 1e9).toFixed(0)}`;
    }
    console.log(`  ${key.padEnd(30)} ${String(v.count).padStart(5)} ${v.ms.toFixed(3).padStart(8)} ${((v.ms / sumMin) * 100).toFixed(1).padStart(5)}%  ${extra}`);
  }
  for (const [key, v] of best) {
    const g = gemm[key];
    if (g) flopsTotal += 2 * g[0] * g[1] * g[2] * v.count;
  }
  console.log(`\n  GEMM work per step: ${(flopsTotal / 1e9).toFixed(1)} GFLOP -> ${(flopsTotal / (sumMin / 1000) / 1e9).toFixed(0)} GFLOP/s over the whole step`);

  // Unprofiled wall clock for full folds
  for (const n of [10, 50]) {
    await engine.fold({ steps: n, seed: 1, maxGain: 1 });
    const res = await engine.fold({ steps: n, seed: 0, maxGain: 1 });
    console.log(`  fold ${String(n).padStart(3)} steps: ${res.totalMs.toFixed(0).padStart(5)} ms wall (${res.stepMs.toFixed(2)} ms/step)`);
  }
  engine.dispose();
  const stats = ctx.bufferPool.getStats();
  console.log(`  activeBuffers=${stats.activeBuffers} (leaks=0? ${stats.activeBuffers === 0})`);
  src.close();
  ctx.destroy();
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
