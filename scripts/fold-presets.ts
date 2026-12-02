/**
 * Build the folding demo presets:
 *   1. Download experimental structures from the RCSB PDB and write
 *      `demo/public/fold/presets.json` (sequence + C-alpha trace per protein).
 *   2. If the converted ESM2-3B weights are present, embed every preset on WebGPU and write
 *      `.cache/models/simplefold/presets/<id>.esm.f16` (`[L, 2560]` fp16), so the browser demo
 *      can fold presets without downloading the 5.3 GiB language model.
 *
 *   pnpm tsx scripts/fold-presets.ts
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { FoldEngine } from "../src/fold/engine.js";
import { EsmEngine } from "../src/fold/esm.js";
import { AMINO_ACIDS } from "../src/fold/features.js";
import { f32ToF16 } from "../src/llm/gguf.js";
import { initWebGPU } from "../src/runtime/device.js";
import { createFileSource } from "../src/runtime/nodeFileSource.js";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const MODEL_DIR = resolve(ROOT, ".cache/models/simplefold");

const PRESETS = [
  { id: "trpcage", pdb: "1L2Y", chain: "A", name: "Trp-cage", note: "20-residue designed miniprotein" },
  { id: "villin", pdb: "1YRF", chain: "A", name: "Villin headpiece", note: "35-residue three-helix bundle" },
  { id: "gb1", pdb: "1PGA", chain: "A", name: "Protein G B1", note: "56 residues, helix packed on a 4-strand sheet" },
  { id: "ubiquitin", pdb: "1UBQ", chain: "A", name: "Ubiquitin", note: "76 residues, beta-grasp fold" },
  { id: "lysozyme", pdb: "1AKI", chain: "A", name: "Lysozyme", note: "129 residues, hen egg-white" },
  { id: "myoglobin", pdb: "1MBN", chain: "A", name: "Myoglobin", note: "153 residues, all-alpha globin" },
  { id: "t4lysozyme", pdb: "2LZM", chain: "A", name: "T4 lysozyme", note: "164 residues, two domains" },
  { id: "adk", pdb: "1AKE", chain: "A", name: "Adenylate kinase", note: "214 residues, closed state" },
] as const;

const THREE_TO_ONE: Record<string, string> = {
  ALA: "A", ARG: "R", ASN: "N", ASP: "D", CYS: "C", GLN: "Q", GLU: "E", GLY: "G", HIS: "H", ILE: "I",
  LEU: "L", LYS: "K", MET: "M", PHE: "F", PRO: "P", SER: "S", THR: "T", TRP: "W", TYR: "Y", VAL: "V",
};

function parseChain(pdb: string, chain: string): { sequence: string; ca: number[] } {
  let sequence = "";
  const ca: number[] = [];
  const seen = new Set<string>();
  for (const line of pdb.split("\n")) {
    if (line.startsWith("ENDMDL")) break;
    if (!line.startsWith("ATOM")) continue;
    if (line.substring(12, 16).trim() !== "CA") continue;
    if (line[21] !== chain) continue;
    const alt = line[16]!;
    if (alt !== " " && alt !== "A") continue;
    const resKey = line.substring(22, 27);
    if (seen.has(resKey)) continue;
    const aa = THREE_TO_ONE[line.substring(17, 20)];
    if (!aa) throw new Error(`non-standard residue ${line.substring(17, 20)} at ${resKey}`);
    seen.add(resKey);
    sequence += aa;
    ca.push(Number(line.substring(30, 38)), Number(line.substring(38, 46)), Number(line.substring(46, 54)));
  }
  return { sequence, ca };
}

async function main(): Promise<void> {
  const pdbCache = resolve(MODEL_DIR, "pdb");
  mkdirSync(pdbCache, { recursive: true });
  const out = [];
  for (const p of PRESETS) {
    const file = resolve(pdbCache, `${p.pdb}.pdb`);
    if (!existsSync(file)) {
      const res = await fetch(`https://files.rcsb.org/download/${p.pdb}.pdb`);
      if (!res.ok) throw new Error(`RCSB ${p.pdb}: HTTP ${res.status}`);
      writeFileSync(file, await res.text());
    }
    const { sequence, ca } = parseChain(readFileSync(file, "utf8"), p.chain);
    if ([...sequence].some((c) => !AMINO_ACIDS.includes(c))) throw new Error(`${p.id}: bad sequence`);
    // Flag chain breaks (consecutive C-alpha further apart than a peptide bond allows)
    let breaks = 0;
    for (let i = 3; i < ca.length; i += 3) {
      if (Math.hypot(ca[i]! - ca[i - 3]!, ca[i + 1]! - ca[i - 2]!, ca[i + 2]! - ca[i - 1]!) > 4.2) breaks++;
    }
    console.log(`${p.id.padEnd(11)} ${p.pdb}  L=${String(sequence.length).padStart(3)}  chain breaks=${breaks}`);
    out.push({ ...p, sequence, ca: ca.map((v) => Math.round(v * 1000) / 1000) });
  }
  const jsonPath = resolve(ROOT, "demo/public/fold/presets.json");
  writeFileSync(jsonPath, JSON.stringify({ source: "RCSB PDB (experimental C-alpha traces)", presets: out }));
  console.log(`wrote ${jsonPath}`);

  const esmPath = resolve(MODEL_DIR, "esm2_t36_3B.fp16.safetensors");
  const foldPath = resolve(MODEL_DIR, "simplefold_100M.fp16.safetensors");
  if (!existsSync(esmPath) || !existsSync(foldPath)) {
    console.log("ESM2-3B / SimpleFold weights not found; skipping preset embeddings.");
    return;
  }
  const ctx = await initWebGPU({ enableTimestamps: false });
  const esmSrc = createFileSource(esmPath);
  const foldSrc = createFileSource(foldPath);
  const fold = await FoldEngine.load(foldSrc, ctx);
  const esm = await EsmEngine.load(esmSrc, ctx);
  const presetDir = resolve(MODEL_DIR, "presets");
  mkdirSync(presetDir, { recursive: true });
  for (const p of out) {
    const res = await esm.embedSequence(p.sequence, fold.esmLayerWeights);
    const f16 = new Uint16Array(res.combined.length);
    for (let i = 0; i < f16.length; i++) f16[i] = f32ToF16(res.combined[i]!);
    writeFileSync(resolve(presetDir, `${p.id}.esm.f16`), new Uint8Array(f16.buffer));
    console.log(`${p.id.padEnd(11)} ESM2-3B ${res.tokens} tokens in ${res.ms.toFixed(0)} ms -> presets/${p.id}.esm.f16`);
  }
  esm.dispose();
  fold.dispose();
  esmSrc.close();
  foldSrc.close();
  ctx.destroy();
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
