/**
 * SimpleFold WebGPU engine vs the official PyTorch implementation.
 *
 * Needs the converted weights and a reference dump (see `scripts/simplefold_reference.py`):
 *   .cache/models/simplefold/simplefold_100M.fp16.safetensors
 *   .cache/models/simplefold/ref/trpcage.safetensors
 * The suite is skipped when they are absent (e.g. in CI).
 */
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import {
  decodeSafetensorF32,
  parseSafetensorsFromSource,
  readSafetensorBytes,
  type SafetensorsFile,
} from "../src/diffusion/safetensors.js";
import { FoldEngine } from "../src/fold/engine.js";
import { EsmEngine } from "../src/fold/esm.js";
import { buildFoldFeatures, type FoldFeatures, type ResidueTable } from "../src/fold/features.js";
import { centerCoords, emStep, logTimesteps } from "../src/fold/sampler.js";
import { assignSecondaryStructure, secondaryStructureString } from "../src/fold/secondary.js";
import { f16ToF32 } from "../src/llm/gguf.js";
import { initWebGPU, type RuntimeContext } from "../src/runtime/device.js";
import { createFileSource } from "../src/runtime/nodeFileSource.js";

const MODEL_DIR = resolve(__dirname, "../.cache/models/simplefold");
const WEIGHTS = resolve(MODEL_DIR, "simplefold_100M.fp16.safetensors");
const REF = resolve(MODEL_DIR, "ref/trpcage.safetensors");
const ESM_WEIGHTS = resolve(MODEL_DIR, "esm2_t36_3B.fp16.safetensors");
const HAVE = existsSync(WEIGHTS) && existsSync(REF);
const HAVE_ESM = HAVE && existsSync(ESM_WEIGHTS);

async function readRef(st: SafetensorsFile, key: string): Promise<Float32Array> {
  const info = st.tensors.get(key);
  if (!info) throw new Error(`missing ref tensor ${key}`);
  const raw = await readSafetensorBytes(st, info);
  if (info.dtype === "I32") return Float32Array.from(new Int32Array(raw.slice().buffer));
  return decodeSafetensorF32(raw, info);
}

/** Scale-free errors against the reference: [max |a - b| / rms(b), rms(a - b) / rms(b)]. */
function relErrs(a: Float32Array, b: Float32Array): [number, number] {
  expect(a.length).toBe(b.length);
  let mx = 0;
  let ss = 0;
  let se = 0;
  for (let i = 0; i < a.length; i++) {
    const e = Math.abs(a[i]! - b[i]!);
    mx = Math.max(mx, e);
    se += e * e;
    ss += b[i]! * b[i]!;
  }
  const rms = Math.sqrt(ss / a.length) + 1e-12;
  return [mx / rms, Math.sqrt(se / a.length) / rms];
}

function relErr(a: Float32Array, b: Float32Array): number {
  return relErrs(a, b)[0];
}

describe.skipIf(!HAVE)("SimpleFold-100M WebGPU vs PyTorch reference", () => {
  let ctx: RuntimeContext;
  let engine: FoldEngine;
  let ref: SafetensorsFile;
  let feats: FoldFeatures;
  let weightSrc: ReturnType<typeof createFileSource>;
  let refSrc: ReturnType<typeof createFileSource>;

  beforeAll(async () => {
    ctx = await initWebGPU({ enableTimestamps: true });
    weightSrc = createFileSource(WEIGHTS);
    refSrc = createFileSource(REF);
    ref = await parseSafetensorsFromSource(refSrc);
    engine = await FoldEngine.load(weightSrc, ctx);
    const table = JSON.parse(readFileSync(resolve(__dirname, "../demo/public/fold/residues.json"), "utf8")) as ResidueTable;
    feats = buildFoldFeatures("NLYIQWLKDGGPSSGRPPPS", table);
    await engine.setSequence(feats, await readRef(ref, "esm.combined"), { attnProbsBlock: 0 });
  }, 120_000);

  afterAll(() => {
    engine?.dispose();
    const stats = ctx.bufferPool.getStats();
    expect(stats.activeBuffers).toBe(0);
    weightSrc?.close();
    refSrc?.close();
    ctx.destroy();
  });

  it("builds the same input features as the Boltz featurizer", async () => {
    expect(feats.M).toBe(20);
    expect(feats.N).toBe(160);
    const cmp = async (key: string, got: ArrayLike<number>, tol = 0) => {
      const want = await readRef(ref, key);
      expect(got.length).toBe(want.length);
      let mx = 0;
      for (let i = 0; i < want.length; i++) mx = Math.max(mx, Math.abs(got[i]! - want[i]!));
      expect(mx, key).toBeLessThanOrEqual(tol);
    };
    await cmp("feat.ref_pos", feats.refPos, 1e-7);
    await cmp("feat.ref_charge", feats.refCharge);
    await cmp("feat.atom_pad_mask", feats.atomPadMask);
    await cmp("feat.ref_element", feats.refElement);
    await cmp("feat.ref_atom_name_chars", feats.refAtomNameChars);
    await cmp("feat.atom_to_token_idx", feats.atomToToken);
    await cmp("feat.ref_space_uid", feats.refSpaceUid);
    await cmp("feat.residue_index", feats.residueIndex);
    await cmp("feat.res_type", feats.resType);
  });

  it("matches every intermediate activation of one forward pass", async () => {
    const t = (await readRef(ref, "fwd.t"))[0]!;
    await engine.setSchedule(new Float32Array([t]));
    const pos = await readRef(ref, "fwd.noised_pos");
    const names = ["atom_coord", "atom_in", "enc_in", "enc_out", "atom_latent", "trunk_in", "dec_in", "dec_out"];
    for (let i = 0; i < 8; i++) names.push(`trunk${i}`);
    const res = await engine.velocity(pos, 0, { tapNames: names });
    const report: string[] = [];
    const errs = new Map<string, [number, number]>();
    for (const name of [...names, "velocity"]) {
      const got = name === "velocity" ? res.velocity : res.taps.get(name)!;
      const e = relErrs(got, await readRef(ref, `fwd.${name}`));
      errs.set(name, e);
      report.push(`${name.padEnd(12)} max ${e[0].toExponential(2)}  rms ${e[1].toExponential(2)}`);
    }
    console.log(`[fold] error / reference rms per tap:\n  ${report.join("\n  ")}`);
    for (const [name, e] of errs) {
      expect(e[1], `${name} rms`).toBeLessThan(2e-4);
      expect(e[0], `${name} max`).toBeLessThan(3e-3);
    }

    const probs = await engine.readAttnProbs();
    const pErr = relErr(probs, await readRef(ref, "fwd.trunk0_attn_probs"));
    expect(pErr).toBeLessThan(0.02);

    // Same answer through the single-submission fast path
    const fast = await engine.velocity(pos, 0, { profileGpu: true });
    expect(relErr(fast.velocity, res.velocity)).toBeLessThan(1e-5);
  });

  it("reproduces the reference sampler trajectory with the same noise", async () => {
    const N = feats.N;
    const times = await readRef(ref, "traj.timesteps");
    const steps = times.length - 1;
    const mine = logTimesteps(steps);
    for (let i = 0; i <= steps; i++) expect(Math.abs(mine[i]! - times[i]!)).toBeLessThan(2e-6);

    const epsAll = await readRef(ref, "traj.eps");
    const yRef = await readRef(ref, "traj.y");
    await engine.setSchedule(times.subarray(0, steps));
    let y: Float32Array = (await readRef(ref, "traj.init")).slice();
    let gpu = 0;
    const errs: number[] = [];
    const t0 = performance.now();
    for (let i = 0; i < steps; i++) {
      centerCoords(y, feats.atomPadMask);
      const res = await engine.velocity(y, i, { profileGpu: true });
      gpu += res.gpuMs ?? 0;
      y = emStep(y, res.velocity, epsAll.subarray(i * N * 3, (i + 1) * N * 3), times[i]!, times[i + 1]!, 0.01);
      errs.push(relErr(y, yRef.subarray(i * N * 3, (i + 1) * N * 3)));
    }
    const wall = performance.now() - t0;
    expect(errs[0]!).toBeLessThan(1e-4);
    expect(errs[9]!).toBeLessThan(1e-3);

    // Final structure in Angstrom: RMSD over real atoms against the PyTorch result (same frame, same noise)
    centerCoords(y, feats.atomPadMask);
    const final = await readRef(ref, "traj.final_angstrom");
    let ss = 0;
    for (let i = 0; i < feats.nAtoms * 3; i++) ss += (y[i]! * 16 - final[i]!) ** 2;
    const rmsd = Math.sqrt(ss / feats.nAtoms);
    let ca = 0;
    for (let m = 1; m < feats.M; m++) {
      const a = feats.caIndex[m - 1]! * 3;
      const b = feats.caIndex[m]! * 3;
      ca += Math.hypot(y[a]! - y[b]!, y[a + 1]! - y[b + 1]!, y[a + 2]! - y[b + 2]!) * 16;
    }
    console.log(
      `[fold] ${steps} steps: ${(wall / steps).toFixed(2)} ms/step wall, ${(gpu / steps).toFixed(2)} ms/step GPU, ` +
        `${engine.stepDispatchCount} dispatches/step | all-atom RMSD vs PyTorch ${rmsd.toFixed(3)} A | ` +
        `mean CA-CA ${(ca / (feats.M - 1)).toFixed(3)} A | step errs ${errs[0]!.toExponential(1)} -> ${errs[steps - 1]!.toExponential(1)}`,
    );
    expect(rmsd).toBeLessThan(0.05);
  }, 120_000);
});

describe.skipIf(!HAVE || !existsSync(resolve(MODEL_DIR, "presets/gb1.esm.f16")))("secondary structure of a fold", () => {
  it("finds protein G's four strands and its helix", async () => {
    const ctx = await initWebGPU({ enableTimestamps: false });
    const src = createFileSource(WEIGHTS);
    try {
      const table = JSON.parse(readFileSync(resolve(__dirname, "../demo/public/fold/residues.json"), "utf8")) as ResidueTable;
      const seq = "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE";
      const raw = readFileSync(resolve(MODEL_DIR, "presets/gb1.esm.f16"));
      const emb = Float32Array.from(new Uint16Array(raw.buffer, raw.byteOffset, raw.byteLength / 2), f16ToF32);
      const engine = await FoldEngine.load(src, ctx);
      const feats = buildFoldFeatures(seq, table);
      await engine.setSequence(feats, emb);
      const res = await engine.fold({ steps: 8, seed: 0, maxGain: 1 });
      const ss = secondaryStructureString(assignSecondaryStructure(feats, res.coords));
      // DSSP of 1PGA: strands ~2-8, 13-19, 42-46, 51-55 and a helix ~23-36
      expect(ss.slice(2, 7)).toBe("EEEEE");
      expect(ss.slice(13, 18)).toBe("EEEEE");
      expect(ss.slice(24, 34)).toBe("HHHHHHHHHH");
      expect(ss.slice(42, 45)).toBe("EEE");
      expect(ss.slice(51, 54)).toBe("EEE");
      // Gaussian noise has no secondary structure
      const noise = Float32Array.from({ length: feats.nAtoms * 3 }, (_, i) => Math.sin(i * 12.9898) * 20);
      expect(secondaryStructureString(assignSecondaryStructure(feats, noise))).toMatch(/^-+$/);
      engine.dispose();
      expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
    } finally {
      src.close();
      ctx.destroy();
    }
  }, 120_000);
});

describe.skipIf(!HAVE_ESM)("ESM2-3B WebGPU vs fair-esm reference", () => {
  it("matches individual hidden states and the SimpleFold layer mix", async () => {
    const ctx = await initWebGPU({ enableTimestamps: true });
    const src = createFileSource(ESM_WEIGHTS);
    const refSrc = createFileSource(REF);
    const foldSrc = createFileSource(WEIGHTS);
    try {
      const ref = await parseSafetensorsFromSource(refSrc);
      const seq = "NLYIQWLKDGGPSSGRPPPS";
      const t0 = performance.now();
      const esm = await EsmEngine.load(src, ctx);
      const loadMs = performance.now() - t0;
      expect(esm.numLayers).toBe(36);
      expect(esm.dim).toBe(2560);

      const layers = await readRef(ref, "esm.layers"); // [37, 20, 2560]
      const per = seq.length * 2560;
      const report: string[] = [];
      for (const l of [0, 1, 12, 24, 35, 36]) {
        const w = new Float32Array(37);
        w[l] = 1;
        const got = await esm.embedSequence(seq, w);
        const e = relErrs(got.combined, layers.subarray(l * per, (l + 1) * per));
        report.push(`layer ${String(l).padStart(2)}  max ${e[0].toExponential(2)}  rms ${e[1].toExponential(2)}`);
        expect(e[1], `layer ${l} rms`).toBeLessThan(2e-3);
      }

      const fold = await FoldEngine.load(foldSrc, ctx);
      const mixed = await esm.embedSequence(seq, fold.esmLayerWeights, { profileGpu: true });
      const e = relErrs(mixed.combined, await readRef(ref, "esm.combined"));
      console.log(
        `[esm] load ${(loadMs / 1000).toFixed(1)} s, ${(esm.vramBytes / 1073741824).toFixed(2)} GiB | ` +
          `${mixed.tokens} tokens: ${mixed.ms.toFixed(0)} ms wall, ${mixed.gpuMs?.toFixed(0)} ms GPU | ` +
          `mix max ${e[0].toExponential(2)} rms ${e[1].toExponential(2)}\n  ${report.join("\n  ")}`,
      );
      expect(e[1]).toBeLessThan(2e-3);
      fold.dispose();
      esm.dispose();
      expect(ctx.bufferPool.getStats().activeBuffers).toBe(0);
    } finally {
      src.close();
      refSrc.close();
      foldSrc.close();
      ctx.destroy();
    }
  }, 600_000);
});
