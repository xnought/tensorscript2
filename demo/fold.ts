import { highlightWGSL } from "./wgsl.js";
import { FoldEngine, type FoldKernelEntry, type FoldStage } from "../src/fold/engine.js";
import { EsmEngine } from "../src/fold/esm.js";
import {
  buildFoldFeatures,
  cleanSequence,
  type FoldFeatures,
  type ResidueTable,
  toPdb,
} from "../src/fold/features.js";
import { applySuperposition, caBondStats, scoreStructure, superpose } from "../src/fold/metrics.js";
import { assignSecondaryStructure, SS_HELIX, SS_STRAND } from "../src/fold/secondary.js";
import { createUrlGgufSource, f16ToF32, type GgufSource } from "../src/llm/gguf.js";
import { initWebGPU, type RuntimeContext } from "../src/runtime/device.js";

// ---------------------------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------------------------

/**
 * The models are read as published (PyTorch checkpoints, no conversion): a local copy under
 * `.cache/models/simplefold` if present, else `?weights=<base url>`, else a public Hugging Face
 * mirror of the original files (the publishers' own CDNs do not allow cross-origin requests).
 */
const LOCAL_BASE = "/models/simplefold";
const CUSTOM_BASE: string | null = new URLSearchParams(location.search).get("weights");
const HF_MIRROR = "https://huggingface.co/OneScience-Group/SimpleFold/resolve/main/weight";
interface WeightFile {
  readonly file: string;
  readonly remote: string;
}
const FOLD_FILE: WeightFile = { file: "simplefold_100M.ckpt", remote: `${HF_MIRROR}/simplefold_100M.ckpt` };
const ESM_FILE: WeightFile = { file: "esm2_t36_3B_UR50D.pt", remote: `${HF_MIRROR}/esm_models/esm2_t36_3B_UR50D.pt` };
const MAX_RESIDUES = 600;
const LIVE_STEPS = 8;

interface Preset {
  readonly id: string;
  readonly pdb: string;
  readonly name: string;
  readonly note: string;
  readonly sequence: string;
  readonly ca: number[];
}

interface Frame {
  readonly step: number;
  readonly t: number;
  /** Heavy-atom coordinates in Angstrom, `[nAtoms, 3]`. */
  readonly y: Float32Array;
  /** Model's clean-structure estimate in Angstrom. */
  readonly x1: Float32Array;
  attn: Float32Array | null;
}

interface FoldRun {
  readonly feats: FoldFeatures;
  readonly preset: Preset | null;
  readonly frames: Frame[];
  readonly steps: number;
  /** Fraction of long-range residue pairs in contact in the final structure (set when the fold completes). */
  contactChance: number | null;
  totalMs: number;
  stepMs: number;
  engineStepMs: number;
  gpuStepMs: number | null;
  esmMs: number;
  done: boolean;
}

const $ = <T extends HTMLElement>(id: string): T => document.getElementById(id) as T;

/** C-alpha trace `[M, 3]` from heavy-atom coordinates. */
function extractCa(feats: FoldFeatures, coords: Float32Array): Float32Array {
  const ca = new Float32Array(feats.M * 3);
  for (let m = 0; m < feats.M; m++) ca.set(coords.subarray(feats.caIndex[m]! * 3, feats.caIndex[m]! * 3 + 3), m * 3);
  return ca;
}

let ctx: RuntimeContext;
let engine: FoldEngine;
let esm: EsmEngine | null = null;
let esmLoading = false;
let table: ResidueTable;
let presets: Preset[] = [];
const embedCache = new Map<string, Float32Array>();
/** Where each cached embedding came from, for the readout. */
const embedSources = new Map<string, string>();

let run: FoldRun | null = null;
let selectedFrame = 0;
let trajMode: "yt" | "x1" = "yt";
let isFolding = false;
let pending: { live: boolean } | null = null;
let liveTyping = true;
let debounceTimer: number | null = null;
let playTimer: number | null = null;
/** Trunk block shown in the attention pane. Block 5 (index 4) is the most contact-like: its top long-range pairs are real contacts ~70% of the time. */
let attnBlock = 4;
let boundKey = "";
let inspectorMode: "ir" | "wgsl" = "ir";
let selectedKernel = "";
let foldCount = 0;
/** Sequence of the fold in flight, and whether a newer request wants it stopped. */
let foldingSequence = "";
let cancelFold = false;

// ---------------------------------------------------------------------------------------------
// Boot helpers
// ---------------------------------------------------------------------------------------------

function setBootStep(idx: number, state: "active" | "done" | "error", label: string): void {
  $(`bstep-${idx}`).className = `boot-step ${state}`;
  $(`bstat-${idx}`).textContent = label;
}

function setBootProgress(pct: number, msg: string): void {
  const c = Math.max(0, Math.min(100, pct));
  $("boot-bar").style.width = `${c}%`;
  $("boot-pct").textContent = `${Math.round(c)}%`;
  $("boot-msg").textContent = msg;
}

function setStatus(msg: string, isError = false): void {
  const el = $("status");
  el.textContent = msg;
  el.className = isError ? "err" : "";
}

async function urlExists(url: string): Promise<boolean> {
  try {
    const res = await fetch(url, { method: "HEAD", cache: "no-store" });
    return res.ok;
  } catch {
    return false;
  }
}

async function openWeights(w: WeightFile): Promise<GgufSource> {
  if (await urlExists(`${LOCAL_BASE}/${w.file}`)) return createUrlGgufSource(`${LOCAL_BASE}/${w.file}`);
  return createUrlGgufSource(CUSTOM_BASE ? `${CUSTOM_BASE}/${w.file}` : w.remote);
}

/**
 * Wrap a range source for big downloads: large reads are split into 8 MiB requests fetched up
 * to six at a time (much faster than one long request on a high-latency link), and every
 * completed request is reported so the UI can show bytes, speed and ETA.
 */
function chunkedSource(src: GgufSource, onBytes: (bytes: number) => void): GgufSource {
  const CHUNK = 8 * 1024 * 1024;
  const MAX_PARALLEL = 6;
  let active = 0;
  const waiters: (() => void)[] = [];
  const acquire = async (): Promise<void> => {
    if (active < MAX_PARALLEL) {
      active++;
      return;
    }
    // The releasing request hands its slot over, so `active` already counts this waiter.
    await new Promise<void>((r) => waiters.push(r));
  };
  const release = (): void => {
    const next = waiters.shift();
    if (next) next();
    else active--;
  };
  const one = async (offset: number, length: number): Promise<Uint8Array> => {
    await acquire();
    try {
      const bytes = await src.readRange(offset, length);
      onBytes(length);
      return bytes;
    } finally {
      release();
    }
  };
  return {
    byteLength: src.byteLength,
    async readRange(offset: number, length: number): Promise<Uint8Array> {
      if (length <= CHUNK) return one(offset, length);
      const out = new Uint8Array(length);
      const jobs: Promise<void>[] = [];
      for (let o = 0; o < length; o += CHUNK) {
        const n = Math.min(CHUNK, length - o);
        jobs.push(one(offset + o, n).then((part) => out.set(part, o)));
      }
      await Promise.all(jobs);
      return out;
    },
  };
}

async function fetchPresetEmbedding(p: Preset): Promise<Float32Array | null> {
  const cached = embedCache.get(p.sequence);
  if (cached) return cached;
  // Optional local cache written by scripts/fold-presets.ts (used when ESM2 is not loaded)
  const url = `${LOCAL_BASE}/presets/${p.id}.esm.f16`;
  if (!(await urlExists(url))) return null;
  const raw = new Uint16Array(await (await fetch(url)).arrayBuffer());
  if (raw.length !== p.sequence.length * 2560) return null;
  const emb = Float32Array.from(raw, f16ToF32);
  embedCache.set(p.sequence, emb);
  embedSources.set(p.sequence, "PRECOMPUTED");
  return emb;
}

// ---------------------------------------------------------------------------------------------
// 3D structure viewer (canvas 2D, depth-sorted C-alpha spline + heavy-atom cloud)
// ---------------------------------------------------------------------------------------------

const view = {
  yaw: 0.6,
  pitch: 0.25,
  zoom: 1,
  radius: 20,
  dragging: false,
  lastX: 0,
  lastY: 0,
  spin: true,
  showAtoms: true,
  showRef: true,
  showArcs: true,
  colorByDeviation: false,
  lastTs: 0,
};

/** Whether the selected frame is close enough to the experiment (< 3 A) to draw the overlay. */
let showRefOverlay = false;

interface AttnArc {
  readonly i: number;
  readonly j: number;
  /** Symmetrized attention, relative to the strongest pair (0..1). */
  readonly w: number;
  /** Whether the pair ends up in contact (< 8 A) in the final structure; null until the fold has finished. */
  readonly contact: boolean | null;
}

/** Minimum sequence separation for a pair to count as long-range. */
const ARC_MIN_SEPARATION = 6;
const arcPairCache = new WeakMap<Float32Array, [number, number, number][]>();

/**
 * Attention the trunk computed while looking at frame `idx`. Step s reads the coordinates of
 * frame s - 1, so that is the attention captured at the next frame (nearest capture otherwise).
 */
function attnForFrame(idx: number): { attn: Float32Array; step: number } | null {
  if (!run) return null;
  const n = run.frames.length;
  for (let i = Math.min(idx + 1, n - 1); i >= 0; i--) {
    const f = run.frames[i]!;
    if (f.attn) return { attn: f.attn, step: f.step };
  }
  for (const f of run.frames) if (f.attn) return { attn: f.attn, step: f.step };
  return null;
}

/** Top-L long-range pairs of a head-averaged `[M, M]` attention map, strongest first. */
function topAttentionPairs(attn: Float32Array, M: number): [number, number, number][] {
  const cached = arcPairCache.get(attn);
  if (cached) return cached;
  const pairs: [number, number, number][] = [];
  for (let i = 0; i < M; i++) {
    for (let j = i + ARC_MIN_SEPARATION; j < M; j++) pairs.push([i, j, (attn[i * M + j]! + attn[j * M + i]!) / 2]);
  }
  pairs.sort((a, b) => b[2] - a[2]);
  const top = pairs.slice(0, M);
  arcPairCache.set(attn, top);
  return top;
}
/** Per-frame derived geometry for the selected frame (recomputed only when the selection changes). */
let scene: {
  ca: Float32Array;
  atoms: Float32Array;
  atomRes: Int32Array;
  ref: Float32Array | null;
  deviation: Float32Array | null;
  targetRadius: number;
  /** Per-residue secondary structure (DSSP-style, recomputed for every displayed frame). */
  ss: Uint8Array;
  /** Strongest long-range attention pairs the model formed while looking at this frame. */
  arcs: AttnArc[];
} | null = null;

function residueColor(i: number, n: number, deviation: Float32Array | null): [number, number, number] {
  if (view.colorByDeviation && deviation) {
    const d = deviation[i]!;
    // <= 1 A green, 2 A amber, >= 4 A red
    if (d <= 1) return [126, 231, 135];
    if (d <= 2) {
      const u = d - 1;
      return [126 + 114 * u, 231 - 51 * u, 135 - 44 * u];
    }
    const u = Math.min(1, (d - 2) / 2);
    return [240 + 15 * u, 180 - 73 * u, 91 + 16 * u];
  }
  // N-terminus blue -> C-terminus red
  const h = 220 - (220 * i) / Math.max(1, n - 1);
  const c = 0.74;
  const x = c * (1 - Math.abs(((h / 60) % 2) - 1));
  let r = 0;
  let g = 0;
  let b = 0;
  if (h < 60) [r, g, b] = [c, x, 0];
  else if (h < 120) [r, g, b] = [x, c, 0];
  else if (h < 180) [r, g, b] = [0, c, x];
  else [r, g, b] = [0, x, c];
  const m = 0.24;
  return [(r + m) * 255, (g + m) * 255, (b + m) * 255];
}

function buildScene(): void {
  if (!run || run.frames.length === 0) {
    scene = null;
    return;
  }
  const f = run.frames[Math.min(selectedFrame, run.frames.length - 1)]!;
  const coords = trajMode === "x1" ? f.x1 : f.y;
  const { feats } = run;
  const M = feats.M;
  const ca = extractCa(feats, coords);
  let maxR = 0;
  for (let m = 0; m < M; m++) maxR = Math.max(maxR, Math.hypot(ca[m * 3]!, ca[m * 3 + 1]!, ca[m * 3 + 2]!));

  let ref: Float32Array | null = null;
  let deviation: Float32Array | null = null;
  if (run.preset) {
    const exp = run.preset.ca;
    const sp = superpose(exp, ca, M);
    // Only overlay the experiment once the sample resembles it; superposing onto noise is meaningless.
    showRefOverlay = sp.rmsd < 3;
    ref = applySuperposition(exp, M, sp);
    deviation = new Float32Array(M);
    for (let m = 0; m < M; m++) {
      deviation[m] = Math.hypot(ref[m * 3]! - ca[m * 3]!, ref[m * 3 + 1]! - ca[m * 3 + 1]!, ref[m * 3 + 2]! - ca[m * 3 + 2]!);
    }
  }
  const atomRes = feats.atomToToken.subarray(0, feats.nAtoms);

  const ss = assignSecondaryStructure(feats, coords);

  const arcs: AttnArc[] = [];
  const seen = attnForFrame(Math.min(selectedFrame, run.frames.length - 1));
  if (seen) {
    const top = topAttentionPairs(seen.attn, M);
    const finalCa = run.contactChance !== null ? extractCa(feats, run.frames[run.frames.length - 1]!.y) : null;
    const strongest = top[0]?.[2] || 1;
    for (const [i, j, w] of top) {
      const contact = finalCa
        ? Math.hypot(finalCa[i * 3]! - finalCa[j * 3]!, finalCa[i * 3 + 1]! - finalCa[j * 3 + 1]!, finalCa[i * 3 + 2]! - finalCa[j * 3 + 2]!) < 8
        : null;
      arcs.push({ i, j, w: w / strongest, contact });
    }
  }
  scene = { ca, atoms: coords, atomRes, ref, deviation, targetRadius: Math.max(7, maxR * 1.18), ss, arcs };
}

function drawView(ts: number): void {
  const canvas = $<HTMLCanvasElement>("view-canvas");
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.round(canvas.clientWidth * dpr);
  const h = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const g = canvas.getContext("2d")!;
  g.fillStyle = "#000";
  g.fillRect(0, 0, w, h);
  const dt = view.lastTs ? Math.min(0.1, (ts - view.lastTs) / 1000) : 0;
  view.lastTs = ts;
  if (view.spin && !view.dragging) view.yaw += dt * 0.35;

  if (scene) {
    view.radius += (scene.targetRadius - view.radius) * Math.min(1, dt * 8);
    const R = view.radius / view.zoom;
    const scale = (Math.min(w, h) * 0.5) / R;
    const cy = Math.cos(view.yaw);
    const sy = Math.sin(view.yaw);
    const cp = Math.cos(view.pitch);
    const sp = Math.sin(view.pitch);
    const project = (x: number, y: number, z: number): [number, number, number] => {
      const x1 = cy * x + sy * z;
      const z1 = -sy * x + cy * z;
      const y2 = cp * y - sp * z1;
      const z2 = sp * y + cp * z1;
      const persp = 1 / (1 - z2 / (R * 5));
      return [w / 2 + x1 * scale * persp, h / 2 - y2 * scale * persp, z2];
    };
    const depthShade = (z: number): number => 0.42 + 0.58 * Math.max(0, Math.min(1, (z / R + 1) / 2));

    const { ca, atoms, atomRes, ref, deviation } = scene;
    const M = ca.length / 3;

    // Experimental C-alpha trace, superposed onto the prediction
    if (ref && view.showRef && showRefOverlay) {
      g.strokeStyle = "rgba(199, 236, 208, 0.42)";
      g.lineWidth = 1.2 * dpr;
      g.setLineDash([4 * dpr, 3 * dpr]);
      g.beginPath();
      for (let m = 0; m < M; m++) {
        const [px, py] = project(ref[m * 3]!, ref[m * 3 + 1]!, ref[m * 3 + 2]!);
        if (m === 0) g.moveTo(px, py);
        else g.lineTo(px, py);
      }
      g.stroke();
      g.setLineDash([]);
    }

    // Heavy atoms
    if (view.showAtoms) {
      const nA = atoms.length / 3;
      const size = Math.max(1.5, 1.7 * dpr);
      for (let a = 0; a < nA; a++) {
        const [px, py, pz] = project(atoms[a * 3]!, atoms[a * 3 + 1]!, atoms[a * 3 + 2]!);
        const [r, gg, b] = residueColor(atomRes[a]!, M, deviation);
        const sh = depthShade(pz) * 0.62;
        g.fillStyle = `rgb(${(r * sh) | 0}, ${(gg * sh) | 0}, ${(b * sh) | 0})`;
        g.fillRect(px - size / 2, py - size / 2, size, size);
      }
    }

    // C-alpha trace as a depth-sorted Catmull-Rom spline
    const sub = M > 400 ? 2 : 4;
    const segs: { x0: number; y0: number; x1: number; y1: number; z: number; res: number }[] = [];
    const pt = (i: number, d: number): number => ca[Math.max(0, Math.min(M - 1, i)) * 3 + d]!;
    let prev: [number, number, number] | null = null;
    for (let i = 0; i < M - 1; i++) {
      for (let sIdx = 0; sIdx <= sub; sIdx++) {
        if (i > 0 && sIdx === 0) continue;
        const u = sIdx / sub;
        const u2 = u * u;
        const u3 = u2 * u;
        const p: [number, number, number] = [0, 0, 0];
        for (let d = 0; d < 3; d++) {
          const p0 = pt(i - 1, d);
          const p1 = pt(i, d);
          const p2 = pt(i + 1, d);
          const p3 = pt(i + 2, d);
          p[d] = 0.5 * (2 * p1 + (p2 - p0) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2 + (3 * p1 - p0 - 3 * p2 + p3) * u3);
        }
        const q = project(p[0], p[1], p[2]);
        if (prev) segs.push({ x0: prev[0], y0: prev[1], x1: q[0], y1: q[1], z: (prev[2] + q[2]) / 2, res: u < 0.5 ? i : i + 1 });
        prev = q;
      }
    }
    segs.sort((a, b) => a.z - b.z);
    g.lineCap = "round";
    // A slimmer, dimmer backbone while arcs are shown keeps them readable
    const slim = view.showArcs ? 0.75 : 1;
    const baseWidth = Math.max(1.4, Math.min(5.5, (scale * 1.25) / dpr)) * dpr * slim;
    for (const s of segs) {
      const sh = depthShade(s.z) * (view.showArcs ? 0.85 : 1);
      const [r, gg, b] = residueColor(s.res, M, deviation);
      g.strokeStyle = "rgba(0, 0, 0, 0.85)";
      g.lineWidth = baseWidth + 2 * dpr;
      g.beginPath();
      g.moveTo(s.x0, s.y0);
      g.lineTo(s.x1, s.y1);
      g.stroke();
      g.strokeStyle = `rgb(${(r * sh) | 0}, ${(gg * sh) | 0}, ${(b * sh) | 0})`;
      g.lineWidth = baseWidth;
      g.beginPath();
      g.moveTo(s.x0, s.y0);
      g.lineTo(s.x1, s.y1);
      g.stroke();
    }
    // Attention arcs: the residue pairs the trunk attends across the chain, drawn on top of the
    // backbone where those residues currently are. Green pairs end up in contact in the final
    // fold, amber ones do not.
    if (view.showArcs) {
      g.globalCompositeOperation = "lighter";
      for (const arc of scene.arcs) {
        const a = project(ca[arc.i * 3]!, ca[arc.i * 3 + 1]!, ca[arc.i * 3 + 2]!);
        const b = project(ca[arc.j * 3]!, ca[arc.j * 3 + 1]!, ca[arc.j * 3 + 2]!);
        // Weak pairs fade out so the strongest contacts read first
        const alpha = 0.1 + 0.75 * arc.w * arc.w;
        g.strokeStyle = arc.contact === false ? `rgba(255, 176, 64, ${alpha})` : `rgba(190, 255, 205, ${alpha})`;
        g.lineWidth = (0.8 + 1.5 * arc.w) * dpr;
        g.beginPath();
        g.moveTo(a[0], a[1]);
        g.lineTo(b[0], b[1]);
        g.stroke();
      }
      g.globalCompositeOperation = "source-over";
    }
  }
  requestAnimationFrame(drawView);
}

function wireViewer(): void {
  const stage = $("canvas-stage");
  stage.addEventListener("pointerdown", (e) => {
    view.dragging = true;
    view.lastX = e.clientX;
    view.lastY = e.clientY;
    stage.classList.add("dragging");
    stage.setPointerCapture(e.pointerId);
  });
  stage.addEventListener("pointermove", (e) => {
    if (!view.dragging) return;
    view.yaw += (e.clientX - view.lastX) * 0.01;
    view.pitch = Math.max(-1.5, Math.min(1.5, view.pitch + (e.clientY - view.lastY) * 0.01));
    view.lastX = e.clientX;
    view.lastY = e.clientY;
  });
  const end = (e: PointerEvent) => {
    view.dragging = false;
    stage.classList.remove("dragging");
    if (stage.hasPointerCapture(e.pointerId)) stage.releasePointerCapture(e.pointerId);
  };
  stage.addEventListener("pointerup", end);
  stage.addEventListener("pointercancel", end);
  stage.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      view.zoom = Math.max(0.4, Math.min(6, view.zoom * Math.exp(-e.deltaY * 0.0015)));
    },
    { passive: false },
  );
}

// ---------------------------------------------------------------------------------------------
// Internals panes
// ---------------------------------------------------------------------------------------------

function drawMatrix(canvas: HTMLCanvasElement, M: number, value: (i: number, j: number) => [number, number, number]): void {
  if (canvas.width !== M || canvas.height !== M) {
    canvas.width = M;
    canvas.height = M;
  }
  const g = canvas.getContext("2d")!;
  const img = g.createImageData(M, M);
  for (let i = 0; i < M; i++) {
    for (let j = 0; j < M; j++) {
      const [r, gg, b] = value(i, j);
      const o = (i * M + j) * 4;
      img.data[o] = r;
      img.data[o + 1] = gg;
      img.data[o + 2] = b;
      img.data[o + 3] = 255;
    }
  }
  g.putImageData(img, 0, 0);
}

/** Phosphor ramp: 0 -> black, 1 -> bright green. */
function ramp(v: number): [number, number, number] {
  const u = Math.max(0, Math.min(1, v));
  return [20 + 147 * u * u, 28 + 219 * u, 22 + 152 * u * u];
}

function renderInternals(): void {
  if (!run || !scene) return;
  const M = run.feats.M;
  const { ca } = scene;

  // 1. Residue-residue attention of one trunk block, as computed from the selected frame's coordinates
  const seen = attnForFrame(Math.min(selectedFrame, run.frames.length - 1));
  const attn = seen?.attn ?? null;
  const attnStep = seen?.step ?? 0;
  const attnCanvas = $<HTMLCanvasElement>("attn-canvas");
  let attnNote = "";
  if (attn) {
    const a = attn;
    // Symmetrize and normalize by the strongest pair at sequence separation >= 4, so the
    // long-range structure is not drowned out by the diagonal band.
    let mx = 1e-12;
    for (let i = 0; i < M; i++) for (let j = i + 4; j < M; j++) mx = Math.max(mx, (a[i * M + j]! + a[j * M + i]!) / 2);
    drawMatrix(attnCanvas, M, (i, j) => ramp(Math.sqrt(Math.min(1, (a[i * M + j]! + a[j * M + i]!) / 2 / mx))));
    // How many of the top-L long-range attention pairs are contacts (< 8 A) in the final predicted structure?
    if (run.contactChance !== null && scene.arcs.length > 0) {
      let hits = 0;
      for (const arc of scene.arcs) if (arc.contact) hits++;
      attnNote = ` · TOP-${scene.arcs.length} LONG-RANGE PAIRS IN CONTACT: ${Math.round((hits / scene.arcs.length) * 100)}% (CHANCE ${Math.round(run.contactChance * 100)}%)`;
    }
  } else {
    drawMatrix(attnCanvas, M, () => [3, 7, 5]);
  }

  // 2. C-alpha distance map: prediction above the diagonal, experiment below
  const exp = run.preset?.ca ?? null;
  const dist = (p: ArrayLike<number>, i: number, j: number): number =>
    Math.hypot(p[i * 3]! - p[j * 3]!, p[i * 3 + 1]! - p[j * 3 + 1]!, p[i * 3 + 2]! - p[j * 3 + 2]!);
  drawMatrix($<HTMLCanvasElement>("dist-canvas"), M, (i, j) => {
    const d = j >= i || !exp ? dist(ca, i, j) : dist(exp, i, j);
    return ramp(1 - d / 20);
  });
  $("dist-label").textContent = exp ? "PRED ◥ ◣ EXP" : "PREDICTED";

  // 3. Per-residue deviation from experiment, or motion since the previous frame
  const rc = $<HTMLCanvasElement>("resid-canvas");
  const g = rc.getContext("2d")!;
  g.fillStyle = "#030705";
  g.fillRect(0, 0, rc.width, rc.height);
  let values: Float32Array;
  let label: string;
  if (scene.deviation) {
    values = scene.deviation;
    label = "DEVIATION";
  } else {
    values = new Float32Array(M);
    const prevFrame = run.frames[Math.max(0, Math.min(selectedFrame, run.frames.length - 1) - 1)]!;
    const prevCoords = trajMode === "x1" ? prevFrame.x1 : prevFrame.y;
    for (let m = 0; m < M; m++) {
      const o = run.feats.caIndex[m]! * 3;
      values[m] = Math.hypot(ca[m * 3]! - prevCoords[o]!, ca[m * 3 + 1]! - prevCoords[o + 1]!, ca[m * 3 + 2]! - prevCoords[o + 2]!);
    }
    label = "MOTION / STEP";
  }
  let vmax = 0;
  for (const v of values) vmax = Math.max(vmax, v);
  const top = Math.max(1, Math.ceil(vmax));
  const pad = 14;
  const plotH = rc.height - pad * 2;
  const bw = (rc.width - pad * 2) / M;
  g.strokeStyle = "#17331e";
  g.lineWidth = 1;
  for (let k = 0; k <= 4; k++) {
    const y = pad + (plotH * k) / 4;
    g.beginPath();
    g.moveTo(pad, y + 0.5);
    g.lineTo(rc.width - pad, y + 0.5);
    g.stroke();
  }
  for (let m = 0; m < M; m++) {
    const hgt = (values[m]! / top) * plotH;
    const [r, gg, b] = residueColor(m, M, null);
    g.fillStyle = `rgb(${r | 0}, ${gg | 0}, ${b | 0})`;
    g.fillRect(pad + m * bw, pad + plotH - hgt, Math.max(1, bw - (bw > 3 ? 1 : 0)), hgt);
  }
  $("resid-label").textContent = label;
  $("resid-scale").textContent = `0 – ${top} Å`;
  $("internals-meta").textContent = `ATTN @ STEP ${attnStep}${attnNote}`;
}

// ---------------------------------------------------------------------------------------------
// Readouts
// ---------------------------------------------------------------------------------------------

function selectFrame(idx: number): void {
  if (!run || run.frames.length === 0) return;
  selectedFrame = Math.max(0, Math.min(run.frames.length - 1, idx));
  buildScene();
  const f = run.frames[selectedFrame]!;
  const slider = $<HTMLInputElement>("traj-slider");
  slider.max = String(Math.max(0, run.frames.length - 1));
  slider.value = String(selectedFrame);
  $("traj-label").textContent = f.step === 0 ? "t = 0.000 · GAUSSIAN NOISE" : `t = ${f.t.toFixed(3)} · STEP ${f.step}/${run.steps}`;
  let helix = 0;
  let strand = 0;
  if (scene) {
    for (const v of scene.ss) {
      if (v === SS_HELIX) helix++;
      else if (v === SS_STRAND) strand++;
    }
  }
  const pct = (n: number): number => Math.round((n / run!.feats.M) * 100);
  $("hud-step").textContent = `STEP ${f.step}/${run.steps} · HELIX ${pct(helix)}% · STRAND ${pct(strand)}%`;

  const scoreEl = $("hud-score");
  if (scene && run.preset) {
    const sc = scoreStructure(scene.ca, run.preset.ca, run.feats.M);
    scoreEl.textContent = `VS ${run.preset.pdb}: TM ${sc.tm.toFixed(3)} · RMSD ${sc.rmsd.toFixed(2)} Å`;
    scoreEl.className = `hud-pill${sc.tm < 0.5 ? " dim" : ""}`;
    $("m-tm").textContent = sc.tm.toFixed(3);
    $("m-rmsd").textContent = sc.rmsd.toFixed(2);
  } else if (scene) {
    const bond = caBondStats(scene.ca, run.feats.M);
    scoreEl.textContent = `MEAN Cα–Cα ${bond.mean.toFixed(2)} Å (IDEAL 3.80)`;
    scoreEl.className = "hud-pill dim";
    $("m-tm").textContent = "—";
    $("m-rmsd").textContent = "—";
  }
  renderInternals();
}

/** While folding, repaint the readouts at most once per animation frame (never once per sampler step). */
let liveFramePending = false;
function scheduleLiveFrame(): void {
  if (liveFramePending) return;
  liveFramePending = true;
  requestAnimationFrame(() => {
    liveFramePending = false;
    if (run && !run.done) selectFrame(run.frames.length - 1);
  });
}

const STAGE_LABELS: Record<string, string> = {
  atom_enc: "ATOM ENCODER",
  trunk: "RESIDUE TRUNK",
  atom_dec: "ATOM DECODER",
  linear: "· F16 GEMM",
  attention: "· ATTENTION",
  norm: "· LAYERNORM / ADALN",
  other: "· POOL / ROPE / SWIGLU",
};

function kernelClass(label: string): string {
  if (/attn$|attn_probs|head_mean/.test(label)) return "attention";
  if (/adaln|_ln$/.test(label)) return "norm";
  if (/qkv|proj|mlp_w|context2atom$|atom2latent$|latent2atom\d|final_linear|esm_cat_latent|atom_in_coord/.test(label)) return "linear";
  return "other";
}

async function renderProfile(): Promise<number | null> {
  const box = $("stages-box");
  const prof = await engine.profileLastStep();
  if (!prof) {
    box.innerHTML = `<div class="stage-row"><span class="stage-name">GPU TIME / STEP</span><div class="stage-track"></div><span class="stage-ms">NO TIMESTAMPS</span></div>`;
    return null;
  }
  const sums: Record<string, number> = {};
  for (const k of prof.kernels) {
    sums[k.stage] = (sums[k.stage] ?? 0) + k.ms;
    const cls = kernelClass(k.label);
    sums[cls] = (sums[cls] ?? 0) + k.ms;
  }
  const rows = ["atom_enc", "trunk", "atom_dec", "linear", "attention", "norm", "other"];
  box.innerHTML = "";
  const head = document.createElement("div");
  head.className = "stage-row";
  head.innerHTML = `<span class="stage-name" style="color: var(--green)">GPU TIME / STEP</span><div class="stage-name">${prof.kernels.length} DISPATCHES · HARDWARE TIMESTAMPS</div><span class="stage-ms">${prof.gpuMs.toFixed(2)} ms</span>`;
  box.appendChild(head);
  for (const key of rows) {
    const ms = sums[key] ?? 0;
    const row = document.createElement("div");
    row.className = "stage-row";
    row.innerHTML = `<span class="stage-name">${STAGE_LABELS[key]}</span><div class="stage-track"><div class="stage-fill" style="width: ${Math.min(100, (ms / Math.max(1e-6, prof.gpuMs)) * 100).toFixed(1)}%"></div></div><span class="stage-ms">${ms.toFixed(2)} ms</span>`;
    box.appendChild(row);
  }
  return prof.gpuMs;
}

function renderKernelInspector(): void {
  const entries: FoldKernelEntry[] = engine.getKernelInspection();
  const order: FoldStage[] = ["atom_enc", "trunk", "atom_dec", "prep"];
  entries.sort((a, b) => order.indexOf(a.stage) - order.indexOf(b.stage));
  $("kernel-count").textContent = `${new Set(entries.map((e) => e.wgsl)).size} SHADERS · ${engine.stepDispatchCount} DISPATCHES / STEP`;
  if (!entries.some((e) => e.id === selectedKernel)) {
    selectedKernel = entries.find((e) => e.id === "trunk_self_attn")?.id ?? entries[0]?.id ?? "";
  }
  const tabs = $("kernel-tabs");
  tabs.innerHTML = "";
  const seen = new Set<string>();
  for (const e of entries) {
    // One tab per kernel family keeps the strip readable.
    const key = e.name;
    if (seen.has(key) && e.id !== selectedKernel) continue;
    seen.add(key);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `kernel-tab${e.id === selectedKernel ? " active" : ""}`;
    btn.textContent = e.name;
    btn.addEventListener("click", () => {
      selectedKernel = e.id;
      renderKernelInspector();
    });
    tabs.appendChild(btn);
  }
  const cur = entries.find((e) => e.id === selectedKernel);
  const passes = $("k-opt-passes");
  passes.innerHTML = "";
  if (!cur) return;
  const wgBadge = document.createElement("span");
  wgBadge.className = "pass-badge";
  wgBadge.textContent = `DISPATCH [${cur.workgroups.join(", ")}]`;
  passes.appendChild(wgBadge);
  for (const p of cur.passes) {
    const b = document.createElement("span");
    b.className = "pass-badge";
    b.textContent = p;
    passes.appendChild(b);
  }
  if (inspectorMode === "ir") $("wgsl-view").textContent = cur.irText;
  else $("wgsl-view").innerHTML = highlightWGSL(cur.wgsl.trim());
}

function writeMetrics(extra: Record<string, unknown> = {}): void {
  if (!run) return;
  const last = run.frames[run.frames.length - 1];
  let tm: number | null = null;
  let rmsd: number | null = null;
  let caBond: number | null = null;
  if (last) {
    const M = run.feats.M;
    const ca = extractCa(run.feats, last.y);
    caBond = caBondStats(ca, M).mean;
    if (run.preset) {
      const sc = scoreStructure(ca, run.preset.ca, M);
      tm = sc.tm;
      rmsd = sc.rmsd;
    }
  }
  $("metrics").textContent = JSON.stringify({
    preset: run.preset?.id ?? null,
    residues: run.feats.M,
    atoms: run.feats.nAtoms,
    steps: run.steps,
    frames: run.frames.length,
    totalMs: Math.round(run.totalMs),
    msPerStep: Number(run.stepMs.toFixed(2)),
    engineMsPerStep: Number(run.engineStepMs.toFixed(2)),
    gpuMsPerStep: run.gpuStepMs === null ? null : Number(run.gpuStepMs.toFixed(2)),
    foldCount,
    esmMs: Math.round(run.esmMs),
    tm,
    rmsd,
    caBond,
    vramGiB: Number((((engine?.vramBytes ?? 0) + (esm?.vramBytes ?? 0)) / 1073741824).toFixed(3)),
    activeBuffers: ctx.bufferPool.getStats().activeBuffers,
    esmLoaded: esm !== null,
    ...extra,
  });
}

function updateLamps(): void {
  $("lamp-fold").className = `lamp${isFolding ? " busy" : ""}`;
  $("lamp-sg").className = `lamp${ctx.hasSubgroups ? " on" : ""}`;
  $("lamp-ts").className = `lamp${ctx.hasTimestampQuery ? " on" : ""}`;
  $("m-vram").textContent = ((engine.vramBytes + (esm?.vramBytes ?? 0)) / 1073741824).toFixed(2);
}

// ---------------------------------------------------------------------------------------------
// Folding
// ---------------------------------------------------------------------------------------------

function currentSequence(): { sequence: string; invalid: string[] } {
  return cleanSequence($<HTMLTextAreaElement>("seq-input").value);
}

function updateSeqInfo(): void {
  const { sequence, invalid } = currentSequence();
  const preset = presets.find((p) => p.sequence === sequence);
  $("seq-info").textContent = `${sequence.length} RESIDUES${preset ? ` · ${preset.name.toUpperCase()} (PDB ${preset.pdb})` : ""}`;
  document.querySelectorAll<HTMLButtonElement>(".preset-btn").forEach((b) => b.classList.toggle("active", b.dataset.id === preset?.id));
  if (invalid.length > 0) setStatus(`UNSUPPORTED RESIDUE CODES: ${invalid.join(" ")}`, true);
}

function stopPlayback(): void {
  if (playTimer !== null) {
    window.clearInterval(playTimer);
    playTimer = null;
  }
  $("btn-play").textContent = "▶ PLAY";
}

/** Animate the stored trajectory from `from` (or from the noise frame if already at the end). */
function startPlayback(from: number): void {
  stopPlayback();
  if (!run || run.frames.length < 2 || isFolding) return;
  const n = run.frames.length;
  let idx = from >= n - 1 ? 0 : from;
  $("btn-play").textContent = "■ STOP";
  playTimer = window.setInterval(() => {
    selectFrame(idx);
    if (idx >= n - 1) {
      stopPlayback();
      return;
    }
    idx++;
  }, Math.max(16, Math.min(260, 3600 / n)));
}

/** Folds that finish faster than this are replayed from noise so the whole trajectory can be watched. */
const AUTOPLAY_BELOW_MS = 2500;
let autoplayPending = false;

async function runFold(live: boolean): Promise<void> {
  // An explicit fold supersedes any queued live-typing fold (which would overwrite it with fewer steps).
  if (!live && debounceTimer !== null) {
    window.clearTimeout(debounceTimer);
    debounceTimer = null;
  }
  const { sequence, invalid } = currentSequence();
  // A live-typing fold never replaces a result (or a fold in flight) for the same sequence:
  // whitespace edits and type-then-undo must not swap a 200-step fold for a live one.
  if (live && sequence === (isFolding ? foldingSequence : run?.feats.sequence)) return;
  // Validate first: a request that cannot run must not cancel the fold in flight.
  if (invalid.length > 0) {
    setStatus(`UNSUPPORTED RESIDUE CODES: ${invalid.join(" ")}`, true);
    return;
  }
  if (sequence.length < 4) {
    setStatus("ENTER AT LEAST 4 RESIDUES", true);
    return;
  }
  if (sequence.length > MAX_RESIDUES) {
    setStatus(`SEQUENCE TOO LONG (${sequence.length} > ${MAX_RESIDUES} RESIDUES)`, true);
    return;
  }
  if (isFolding) {
    pending = { live: live && (pending?.live ?? true) };
    cancelFold = true;
    return;
  }

  isFolding = true;
  foldingSequence = sequence;
  cancelFold = false;
  delete document.body.dataset.error;
  stopPlayback();
  $<HTMLButtonElement>("btn-fold").disabled = true;
  updateLamps();
  try {
    const preset = presets.find((p) => p.sequence === sequence) ?? null;
    let esmMs = 0;
    // With ESM2-3B loaded every sequence (presets included) is embedded live; the precomputed
    // preset embeddings only cover the time before the 5.3 GiB language model has streamed in.
    let emb = embedCache.get(sequence) ?? null;
    let embSource = emb ? embedSources.get(sequence) ?? "CACHED" : "";
    if (!emb && !esm && preset) {
      emb = await fetchPresetEmbedding(preset);
      embSource = "PRECOMPUTED";
    }
    if (!emb) {
      if (!esm) {
        setStatus("CUSTOM SEQUENCES NEED THE ESM2-3B LANGUAGE MODEL, WHICH IS NOT LOADED (?esm=0 OR DOWNLOAD FAILED)", true);
        return;
      }
      setStatus(`ESM2-3B: EMBEDDING ${sequence.length} RESIDUES...`);
      const res = await esm.embedSequence(sequence, engine.esmLayerWeights);
      esmMs = res.ms;
      emb = res.combined;
      embSource = `LIVE ${res.ms.toFixed(0)} ms`;
      embedCache.set(sequence, emb);
      if (embedCache.size > 64) {
        const oldest = embedCache.keys().next().value!;
        embedCache.delete(oldest);
        embedSources.delete(oldest);
      }
    }

    const key = `${sequence}|${attnBlock}`;
    if (key !== boundKey) {
      boundKey = ""; // stays empty if the bind throws, so the next fold rebinds
      await engine.setSequence(buildFoldFeatures(sequence, table), emb, { attnProbsBlock: attnBlock });
      boundKey = key;
    }
    const feats = engine.features!;
    const steps = live ? LIVE_STEPS : Number($<HTMLSelectElement>("steps-select").value);
    const seed = Number($<HTMLInputElement>("seed-input").value) || 0;
    // Live folds always use the capped-gain sampler: the reference one diverges at 8 steps.
    const capped = live || $<HTMLSelectElement>("sampler-select").value === "capped";
    // Every step for short folds (the arcs animate with the trajectory), ~50 captures for long ones
    const attnEvery = steps <= 100 ? 1 : Math.ceil(steps / 50);
    const scale = feats.coordScale;
    const toAngstrom = (src: Float32Array): Float32Array => {
      const out = new Float32Array(feats.nAtoms * 3);
      for (let i = 0; i < out.length; i++) out[i] = src[i]! * scale;
      return out;
    };

    const thisRun: FoldRun = { feats, preset, frames: [], steps, contactChance: null, totalMs: 0, stepMs: 0, engineStepMs: 0, gpuStepMs: null, esmMs, done: false };
    run = thisRun;
    selectedFrame = 0;
    setStatus(`FOLDING ${sequence.length} RESIDUES · ${feats.nAtoms} ATOMS · ${steps} STEPS...`);
    embedSources.set(sequence, embSource.startsWith("LIVE") ? "LIVE" : embSource);
    $("output-meta").textContent = `${preset ? preset.name.toUpperCase() : "CUSTOM"} · ${feats.M} RES · ${feats.nAtoms} ATOMS · ESM2-3B ${embSource}`;

    const result = await engine.fold({
      steps,
      seed,
      tau: 0.01,
      maxGain: capped ? 1 : Number.POSITIVE_INFINITY,
      shouldStop: () => cancelFold,
      onStep: async (info) => {
        const frame: Frame = { step: info.step, t: info.tNext, y: toAngstrom(info.coords), x1: toAngstrom(info.x1), attn: null };
        if (info.step > 0 && (info.step % attnEvery === 0 || info.step === steps)) {
          frame.attn = await engine.readAttnProbs();
        }
        thisRun.frames.push(frame);
        scheduleLiveFrame();
      },
    });
    thisRun.totalMs = result.totalMs;
    thisRun.stepMs = result.stepMs;
    thisRun.engineStepMs = result.engineStepMs;
    $("m-total").textContent = result.totalMs.toFixed(0);
    $("m-step").textContent = result.stepMs.toFixed(1);
    if (result.steps < steps) {
      // Superseded by a newer request: leave it as an unfinished run (no contact stats, no metrics).
      selectFrame(thisRun.frames.length - 1);
      setStatus(`STOPPED AT STEP ${result.steps}/${steps}`);
      return;
    }
    thisRun.done = true;
    // Chance rate for the attention-contact readout: long-range pairs within 8 A in the final fold
    const finalCa = extractCa(feats, thisRun.frames[thisRun.frames.length - 1]!.y);
    let contacts = 0;
    let pairs = 0;
    for (let i = 0; i < feats.M; i++) {
      for (let j = i + ARC_MIN_SEPARATION; j < feats.M; j++) {
        pairs++;
        if (Math.hypot(finalCa[i * 3]! - finalCa[j * 3]!, finalCa[i * 3 + 1]! - finalCa[j * 3 + 1]!, finalCa[i * 3 + 2]! - finalCa[j * 3 + 2]!) < 8) contacts++;
      }
    }
    thisRun.contactChance = pairs > 0 ? contacts / pairs : 0;

    selectFrame(thisRun.frames.length - 1);
    setStatus(
      `FOLDED IN ${result.totalMs.toFixed(0)} ms (${result.stepMs.toFixed(1)} ms/STEP)${esmMs > 0 ? ` · ESM2-3B ${esmMs.toFixed(0)} ms` : ""}`,
    );
    thisRun.gpuStepMs = await renderProfile();
    renderKernelInspector();
    foldCount++;
    writeMetrics();
    autoplayPending = !live && result.totalMs < AUTOPLAY_BELOW_MS;
  } catch (err) {
    console.error("[FoldUI] fold failed:", err);
    setStatus(`ERROR: ${err instanceof Error ? err.message : String(err)}`, true);
    document.body.dataset.error = "true";
  } finally {
    isFolding = false;
    $<HTMLButtonElement>("btn-fold").disabled = false;
    updateLamps();
    const replay = autoplayPending;
    autoplayPending = false;
    if (pending) {
      const next = pending;
      pending = null;
      void runFold(next.live);
    } else if (replay) {
      startPlayback(0);
    }
  }
}

/** Stream ESM2-3B onto the GPU during boot, reporting bytes, speed and time left. */
async function loadEsm(onProgress: (pct: number, msg: string) => void): Promise<void> {
  if (esm || esmLoading) return;
  esmLoading = true;
  try {
    const raw = await openWeights(ESM_FILE);
    const totalMb = raw.byteLength / 1048576;
    const t0 = performance.now();
    let done = 0;
    const src = chunkedSource(raw, (bytes) => {
      done += bytes;
      const mb = done / 1048576;
      const rate = mb / Math.max(0.001, (performance.now() - t0) / 1000);
      const eta = Math.max(0, (totalMb - mb) / Math.max(rate, 0.01));
      const etaText = eta >= 90 ? `${Math.round(eta / 60)} MIN` : `${Math.round(eta)} S`;
      onProgress(
        (done / raw.byteLength) * 100,
        `STREAMING ESM2-3B: ${mb.toFixed(0)} / ${totalMb.toFixed(0)} MB · ${rate.toFixed(0)} MB/S · ${etaText} LEFT`,
      );
    });
    esm = await EsmEngine.load(src, ctx);
  } catch (err) {
    // Boot continues with the precomputed preset embeddings.
    console.warn("[FoldUI] ESM2 load failed:", err);
  } finally {
    esmLoading = false;
  }
}

// ---------------------------------------------------------------------------------------------
// Boot + wiring
// ---------------------------------------------------------------------------------------------

function setPreset(p: Preset): void {
  $<HTMLTextAreaElement>("seq-input").value = p.sequence;
  updateSeqInfo();
}

async function boot(): Promise<void> {
  try {
    setBootStep(0, "active", "INIT");
    setBootProgress(4, "INITIALIZING WEBGPU DEVICE...");
    ctx = await initWebGPU({ enableTimestamps: true });
    $("gpu-ts-badge").textContent = `TIMESTAMP QUERY: ${ctx.hasTimestampQuery ? "ON" : "OFF"} · SUBGROUPS: ${ctx.hasSubgroups ? "ON" : "OFF"}`;
    setBootStep(0, "done", ctx.hasSubgroups ? "SG+TS" : "READY");

    setBootStep(1, "active", "STREAM");
    setBootProgress(8, "OPENING SIMPLEFOLD-100M CHECKPOINT...");
    const src = await openWeights(FOLD_FILE);
    engine = await FoldEngine.load(src, ctx, (pct, msg) => setBootProgress(6 + pct * 0.2, msg));
    setBootStep(1, "done", `${(engine.vramBytes / 1048576).toFixed(0)} MiB`);

    setBootProgress(28, "LOADING RESIDUE CONFORMERS & PRESET PROTEINS...");
    const [tableJson, presetJson] = await Promise.all([
      fetch("./fold/residues.json").then((r) => r.json()),
      fetch("./fold/presets.json").then((r) => r.json()),
    ]);
    table = tableJson as ResidueTable;
    presets = (presetJson as { presets: Preset[] }).presets;

    const presetBox = $("presets");
    for (const p of presets) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-btn";
      btn.dataset.id = p.id;
      btn.title = `${p.note} · PDB ${p.pdb}`;
      btn.textContent = `${p.name.toUpperCase()} · ${p.sequence.length}`;
      btn.addEventListener("click", () => {
        setPreset(p);
        void runFold(false);
      });
      presetBox.appendChild(btn);
    }
    const blockSel = $<HTMLSelectElement>("attn-block");
    for (let i = 0; i < engine.trunkDepth; i++) {
      const opt = document.createElement("option");
      opt.value = String(i);
      opt.textContent = `BLOCK ${i + 1}/${engine.trunkDepth}`;
      blockSel.appendChild(opt);
    }
    attnBlock = Math.min(attnBlock, engine.trunkDepth - 1);
    blockSel.value = String(attnBlock);

    const params = new URLSearchParams(location.search);
    const startId = params.get("preset") ?? "ubiquitin";
    const start = presets.find((p) => p.id === startId) ?? presets[0]!;
    setPreset(start);

    // Everything the pipeline needs is loaded up front: the ESM2-3B language model too, so the
    // first fold is already embedded live. `?esm=0` (or a failed download) falls back to the
    // precomputed preset embeddings.
    setBootStep(2, "active", "STREAM");
    const wantEsm = params.get("esm") !== "0" && params.get("bench") !== "1";
    if (wantEsm) {
      await loadEsm((pct, msg) => setBootProgress(30 + pct * 0.6, msg));
    }
    if (esm) {
      setBootStep(2, "done", `${(esm.vramBytes / 1073741824).toFixed(2)} GiB`);
    } else {
      if (!(await fetchPresetEmbedding(start))) {
        throw new Error(`ESM2-3B is not loaded and presets/${start.id}.esm.f16 was not found (run scripts/fold-presets.ts)`);
      }
      setBootStep(2, "done", "PRESETS ONLY");
    }

    setBootStep(3, "active", "FOLD");
    setBootProgress(92, "COMPILING KERNEL IR & FOLDING...");
    updateLamps();
    requestAnimationFrame(drawView);
    await runFold(false);
    if (document.body.dataset.error === "true" || !run?.done) throw new Error($("status").textContent || "first fold failed");
    setBootStep(3, "done", "ONLINE");
    setBootProgress(100, "READY");

    const bootScreen = $("boot-screen");
    bootScreen.classList.add("boot-exit");
    window.setTimeout(() => bootScreen.classList.add("boot-hidden"), 280);
    if (params.get("bench") === "1") {
      // Holds the fold lock: the engine must not be re-bound by the UI while it is being timed.
      isFolding = true;
      try {
      // Host round-trip cost per sampler step: per-step submit + velocity readback vs one submission.
      const n = 24;
      await engine.fold({ steps: n, seed: 0, maxGain: 1 });
      const loop = await engine.fold({ steps: n, seed: 0, maxGain: 1 });
      await engine.measureBatchedStepMs(n);
      const batched = await engine.measureBatchedStepMs(n);
      // Cost of a length change (what live typing pays): bind + live fold for a sequence one
      // residue shorter, then the same again. Equal times mean no shader was recompiled.
      const seq = currentSequence().sequence;
      const emb = embedCache.get(seq)!;
      const shorter = seq.slice(0, -1);
      const timeFold = async (): Promise<number> => {
        const t0 = performance.now();
        await engine.setSequence(buildFoldFeatures(shorter, table), emb.subarray(0, shorter.length * 2560), { attnProbsBlock: attnBlock });
        await engine.fold({ steps: LIVE_STEPS, seed: 0, maxGain: 1 });
        return performance.now() - t0;
      };
      boundKey = ""; // the engine is about to be bound to a different sequence
      const coldMs = await timeFold();
      const warmMs = await timeFold();
      writeMetrics({
        bench: {
          perStepLoopMs: Number(loop.stepMs.toFixed(2)),
          oneSubmissionMs: Number(batched.toFixed(2)),
          newLengthFoldMs: Math.round(coldMs),
          sameLengthFoldMs: Math.round(warmMs),
        },
      });
      } finally {
        isFolding = false;
      }
    }
    document.body.dataset.ready = "true";
  } catch (err) {
    console.error("[FoldUI] Boot failed:", err);
    setBootStep(1, "error", "FAIL");
    setBootProgress(100, `ERROR: ${err instanceof Error ? err.message : String(err)}`);
    document.body.dataset.error = "true";
  }
}

wireViewer();

$("seq-form").addEventListener("submit", (e) => {
  e.preventDefault();
  void runFold(false);
});
$("seq-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    void runFold(false);
  }
});
$("seq-input").addEventListener("input", () => {
  setStatus("");
  updateSeqInfo();
  if (!liveTyping) return;
  if (debounceTimer !== null) window.clearTimeout(debounceTimer);
  debounceTimer = window.setTimeout(() => {
    const { sequence, invalid } = currentSequence();
    // Live folds only fire when the embedding is available without a 5 GiB download.
    const known = embedCache.has(sequence) || presets.some((p) => p.sequence === sequence) || esm !== null;
    if (invalid.length === 0 && sequence.length >= 4 && known) void runFold(true);
  }, 320);
});
$("btn-live").addEventListener("click", () => {
  liveTyping = !liveTyping;
  $("btn-live").textContent = `LIVE TYPE: ${liveTyping ? "ON" : "OFF"}`;
  $("btn-live").classList.toggle("toggle-on", liveTyping);
});
$("btn-rand-seed").addEventListener("click", () => {
  $<HTMLInputElement>("seed-input").value = String(Math.floor(Math.random() * 99999));
  void runFold(false);
});
$("steps-select").addEventListener("change", () => void runFold(false));
$("sampler-select").addEventListener("change", () => void runFold(false));
$("seed-input").addEventListener("change", () => void runFold(false));
$("attn-block").addEventListener("change", () => {
  attnBlock = Number($<HTMLSelectElement>("attn-block").value);
  void runFold(false);
});

$("traj-slider").addEventListener("input", () => {
  stopPlayback();
  selectFrame(Number($<HTMLInputElement>("traj-slider").value));
});
$("btn-play").addEventListener("click", () => {
  if (playTimer !== null) stopPlayback();
  else startPlayback(selectedFrame);
});

const toggle = (id: string, apply: (on: boolean) => void, initial: boolean): void => {
  let on = initial;
  $(id).addEventListener("click", () => {
    on = !on;
    $(id).classList.toggle("active", on);
    apply(on);
  });
};
toggle("opt-atoms", (on) => (view.showAtoms = on), true);
toggle("opt-ref", (on) => (view.showRef = on), true);
toggle("opt-arcs", (on) => (view.showArcs = on), true);
toggle("opt-spin", (on) => (view.spin = on), true);
toggle(
  "opt-dev",
  (on) => {
    view.colorByDeviation = on;
    $("hud-legend").textContent = on ? "≤1 Å GREEN · 2 Å AMBER · ≥4 Å RED" : "N-TERM ▮▮▮▮▮▮ C-TERM";
  },
  false,
);
const setTrajMode = (mode: "yt" | "x1"): void => {
  trajMode = mode;
  $("ttab-yt").classList.toggle("active", mode === "yt");
  $("ttab-x1").classList.toggle("active", mode === "x1");
  selectFrame(selectedFrame);
};
$("ttab-yt").addEventListener("click", () => setTrajMode("yt"));
$("ttab-x1").addEventListener("click", () => setTrajMode("x1"));

$("btn-pdb").addEventListener("click", () => {
  if (!run || run.frames.length === 0) return;
  const f = run.frames[Math.min(selectedFrame, run.frames.length - 1)]!;
  const blob = new Blob([toPdb(run.feats, trajMode === "x1" ? f.x1 : f.y, table)], { type: "chemical/x-pdb" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${run.preset?.id ?? "fold"}_step${f.step}.pdb`;
  a.click();
  URL.revokeObjectURL(a.href);
});

$("vtab-ir").addEventListener("click", () => {
  inspectorMode = "ir";
  $("vtab-ir").classList.add("active");
  $("vtab-wgsl").classList.remove("active");
  renderKernelInspector();
});
$("vtab-wgsl").addEventListener("click", () => {
  inspectorMode = "wgsl";
  $("vtab-wgsl").classList.add("active");
  $("vtab-ir").classList.remove("active");
  renderKernelInspector();
});

void boot();
