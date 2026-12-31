import { highlightWGSL } from "./wgsl.js";
import {
  DiffusionEngine,
  type DiffusionKernelEntry,
  type DiffusionResult,
  type DiffusionStepInternals,
} from "../src/diffusion/engine.js";
import { createUrlGgufSource, type GgufSource } from "../src/llm/gguf.js";
import { initWebGPU, type RuntimeContext } from "../src/runtime/device.js";

const HF_SD_TURBO = "https://huggingface.co/stabilityai/sd-turbo/resolve/main";
const HF_TAESD = "https://huggingface.co/madebyollin/taesd/resolve/main";

const $ = <T extends HTMLElement>(id: string): T => document.getElementById(id) as T;

// Standard Stable Diffusion 4-channel latent -> approximate RGB projection matrix
const LATENT_RGB_FACTORS: readonly [number, number, number][] = [
  [0.298, 0.207, 0.208],
  [0.187, 0.286, 0.173],
  [-0.158, 0.189, 0.264],
  [-0.184, -0.271, -0.473],
];

function setBootStep(idx: number, state: "active" | "done" | "error", label: string) {
  const el = $(`bstep-${idx}`);
  el.className = `boot-step ${state}`;
  $(`bstat-${idx}`).textContent = label;
}

function setBootProgress(pct: number, msg: string) {
  const c = Math.max(0, Math.min(100, pct));
  $("boot-bar").style.width = `${c}%`;
  $("boot-pct").textContent = `${Math.round(c)}%`;
  $("boot-msg").textContent = msg;
}

async function resolveAssetUrl(localUrl: string, remoteUrl: string): Promise<string> {
  try {
    const res = await fetch(localUrl, { method: "HEAD", cache: "no-store" });
    if (res.ok) return localUrl;
  } catch {
    // fallback to remote HuggingFace CDN
  }
  return remoteUrl;
}

async function openRangeSource(localUrl: string, remoteUrl: string): Promise<GgufSource> {
  const url = await resolveAssetUrl(localUrl, remoteUrl);
  return createUrlGgufSource(url);
}

// Reusable offscreen 16×16 canvas & 64×64 ImageData (zero per-hover/per-frame allocations!)
const hmTmpCanvas = document.createElement("canvas");
hmTmpCanvas.width = 16;
hmTmpCanvas.height = 16;
const hmTmpCtx = hmTmpCanvas.getContext("2d")!;
const hmTmpImg = hmTmpCtx.createImageData(16, 16);

/** Render a 64×64×4 NHWC latent (or predicted noise) tensor into a 64×64 canvas. */
function renderLatent4Ch(canvas: HTMLCanvasElement, data: Float32Array, scale = 0.22) {
  const ctx2d = canvas.getContext("2d")!;
  const img = ctx2d.createImageData(64, 64);
  for (let i = 0; i < 64 * 64; i++) {
    const c0 = data[i * 4 + 0]!;
    const c1 = data[i * 4 + 1]!;
    const c2 = data[i * 4 + 2]!;
    const c3 = data[i * 4 + 3]!;
    const r =
      (c0 * LATENT_RGB_FACTORS[0]![0] +
        c1 * LATENT_RGB_FACTORS[1]![0] +
        c2 * LATENT_RGB_FACTORS[2]![0] +
        c3 * LATENT_RGB_FACTORS[3]![0]) *
        scale +
      0.5;
    const g =
      (c0 * LATENT_RGB_FACTORS[0]![1] +
        c1 * LATENT_RGB_FACTORS[1]![1] +
        c2 * LATENT_RGB_FACTORS[2]![1] +
        c3 * LATENT_RGB_FACTORS[3]![1]) *
        scale +
      0.5;
    const b =
      (c0 * LATENT_RGB_FACTORS[0]![2] +
        c1 * LATENT_RGB_FACTORS[1]![2] +
        c2 * LATENT_RGB_FACTORS[2]![2] +
        c3 * LATENT_RGB_FACTORS[3]![2]) *
        scale +
      0.5;
    img.data[i * 4 + 0] = Math.max(0, Math.min(255, Math.round(r * 255)));
    img.data[i * 4 + 1] = Math.max(0, Math.min(255, Math.round(g * 255)));
    img.data[i * 4 + 2] = Math.max(0, Math.min(255, Math.round(b * 255)));
    img.data[i * 4 + 3] = 255;
  }
  ctx2d.putImageData(img, 0, 0);
}

/** Render a 16×16 token cross-attention map onto the 64×64 inspector and optional 512×512 overlay. */
function renderAttentionHeatmap(
  overlayCanvas: HTMLCanvasElement | null,
  miniCanvas: HTMLCanvasElement,
  map16: Float32Array,
  tokIdx: number | null,
) {
  const oCtx = overlayCanvas ? overlayCanvas.getContext("2d")! : null;
  const mCtx = miniCanvas.getContext("2d")!;
  if (oCtx && overlayCanvas) oCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);

  if (tokIdx === null) {
    mCtx.fillStyle = "#030705";
    mCtx.fillRect(0, 0, miniCanvas.width, miniCanvas.height);
    return;
  }

  const off = tokIdx * 256;
  let minV = Infinity;
  let maxV = -Infinity;
  for (let i = 0; i < 256; i++) {
    const v = map16[off + i] ?? 0;
    if (v < minV) minV = v;
    if (v > maxV) maxV = v;
  }
  const span = Math.max(1e-6, maxV - minV);

  for (let i = 0; i < 256; i++) {
    const t = Math.pow(Math.max(0, Math.min(1, ((map16[off + i] ?? 0) - minV) / span)), 0.85);
    hmTmpImg.data[i * 4 + 0] = Math.round(Math.min(255, t * 1.6 * 255));
    hmTmpImg.data[i * 4 + 1] = Math.round(Math.min(255, Math.pow(t, 0.7) * 240));
    hmTmpImg.data[i * 4 + 2] = Math.round(Math.max(0, (t - 0.65) * 2.8 * 255));
    hmTmpImg.data[i * 4 + 3] = Math.round(t * 235);
  }
  hmTmpCtx.putImageData(hmTmpImg, 0, 0);

  if (oCtx && overlayCanvas) {
    oCtx.imageSmoothingEnabled = true;
    oCtx.drawImage(hmTmpCanvas, 0, 0, overlayCanvas.width, overlayCanvas.height);
  }

  mCtx.fillStyle = "#030705";
  mCtx.fillRect(0, 0, miniCanvas.width, miniCanvas.height);
  mCtx.imageSmoothingEnabled = false;
  mCtx.drawImage(hmTmpCanvas, 0, 0, miniCanvas.width, miniCanvas.height);
}

function drawRgba(canvas: HTMLCanvasElement, rgba: Uint8ClampedArray) {
  const ctx2d = canvas.getContext("2d")!;
  const img = new ImageData(rgba as Uint8ClampedArray<ArrayBuffer>, 512, 512);
  ctx2d.putImageData(img, 0, 0);
}

let ctx: RuntimeContext | null = null;
let engine: DiffusionEngine | null = null;
let lastResult: DiffusionResult | null = null;
let selectedStepIdx = 0;
let pinnedTokenIdx: number | null = null;
let trajMode: "zt" | "x0" = "zt";
let animTimer: number | null = null;
let liveTypingEnabled = true;
let isGenerating = false;
let pendingRequest: { prompt: string; isLiveTyping: boolean } | null = null;
let debounceTimer: number | null = null;

function getSelectedStep(): DiffusionStepInternals | null {
  if (!lastResult || lastResult.stepHistory.length === 0) return null;
  const idx = Math.max(0, Math.min(selectedStepIdx, lastResult.stepHistory.length - 1));
  return lastResult.stepHistory[idx]!;
}

function updateActiveHighlights() {
  const chips = $("token-chips").children;
  for (let i = 0; i < chips.length; i++) {
    chips[i]!.classList.toggle("active", pinnedTokenIdx === i);
  }
  const thumbs = $("filmstrip").children;
  for (let i = 0; i < thumbs.length; i++) {
    thumbs[i]!.classList.toggle("active", selectedStepIdx === i);
  }
}

function stopTrajectoryAnim() {
  if (animTimer !== null) {
    window.clearInterval(animTimer);
    animTimer = null;
  }
  const btn = $("btn-play-traj");
  if (btn) btn.textContent = "▶ PLAY";
}

function toggleTrajectoryAnim() {
  if (isGenerating || !lastResult || lastResult.stepHistory.length <= 1) return;
  if (animTimer !== null) {
    stopTrajectoryAnim();
    return;
  }
  $("btn-play-traj").textContent = "■ STOP";
  selectedStepIdx = 0;
  inspectStep(lastResult.stepHistory[0]!);
  updateActiveHighlights();
  animTimer = window.setInterval(() => {
    if (isGenerating || !lastResult || lastResult.stepHistory.length <= 1) {
      stopTrajectoryAnim();
      return;
    }
    selectedStepIdx = (selectedStepIdx + 1) % lastResult.stepHistory.length;
    inspectStep(lastResult.stepHistory[selectedStepIdx]!);
    updateActiveHighlights();
  }, 420);
}

let kernelEntries: DiffusionKernelEntry[] = [];
let selectedKernelId = "";
let inspectorMode: "ir" | "wgsl" = "ir";

function renderKernelInspector() {
  if (!engine) return;
  kernelEntries = engine.getKernelInspection();
  $("kernel-count").textContent = `${kernelEntries.length} SHADERS`;
  if (!selectedKernelId && kernelEntries.length > 0) {
    selectedKernelId = kernelEntries.find((k) => k.id === "unet_self_attn")?.id ?? kernelEntries[0]!.id;
  }

  const tabsEl = $("kernel-tabs");
  tabsEl.innerHTML = "";
  for (const k of kernelEntries) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `kernel-tab${k.id === selectedKernelId ? " active" : ""}`;
    btn.textContent = k.name;
    btn.addEventListener("click", () => {
      selectedKernelId = k.id;
      renderKernelInspector();
    });
    tabsEl.appendChild(btn);
  }

  const active = kernelEntries.find((k) => k.id === selectedKernelId);
  const passesEl = $("k-opt-passes");
  passesEl.innerHTML = "";
  if (active) {
    for (const p of active.passes) {
      const span = document.createElement("span");
      span.className = "pass-badge";
      span.textContent = p;
      passesEl.appendChild(span);
    }
    if (inspectorMode === "ir") $("wgsl-view").textContent = active.irText;
    else $("wgsl-view").innerHTML = highlightWGSL(active.wgsl.trim());
  }
}

function inspectStep(step: DiffusionStepInternals) {
  const showRgba = trajMode === "zt" ? step.rgbaZt : step.rgba;
  const showLatent = trajMode === "zt" ? step.latentZt : step.latentX0;
  drawRgba($<HTMLCanvasElement>("main-canvas"), showRgba);
  renderLatent4Ch($<HTMLCanvasElement>("latent-canvas"), showLatent, 0.22);
  renderLatent4Ch($<HTMLCanvasElement>("noise-canvas"), step.predNoise, 0.28);
  $("hud-step").textContent = step.isInitNoise
    ? `STEP 0/${step.totalSteps} · PURE NOISE z_T · σ=${step.sigma.toFixed(2)}`
    : `STEP ${step.stepIndex}/${step.totalSteps} · t=${step.timestep} · σ=${step.sigma.toFixed(2)}`;

  const tokIdx = pinnedTokenIdx ?? findBestContentToken();
  renderAttentionHeatmap(
    $<HTMLCanvasElement>("heatmap-canvas"),
    $<HTMLCanvasElement>("attn-canvas"),
    step.crossAttnMap16,
    pinnedTokenIdx,
  );
  if (tokIdx !== null && lastResult) {
    const label = lastResult.tokenized.tokens[tokIdx] ?? `T${tokIdx}`;
    $("attn-tok-label").textContent = `ATTN: "${label}"`;
    // Always show the best content token in the mini 64×64 inspector even if main overlay is off!
    if (pinnedTokenIdx === null) {
      renderAttentionHeatmap(null, $<HTMLCanvasElement>("attn-canvas"), step.crossAttnMap16, tokIdx);
    }
  }
}

function findBestContentToken(): number | null {
  if (!lastResult) return null;
  const toks = lastResult.tokenized.tokens;
  const stop = new Set(["<BOS>", "<EOS>", "a", "an", "the", "of", "in", "on", "at", "with", "to", ","]);
  for (let i = 1; i < toks.length - 1; i++) {
    if (!stop.has(toks[i]!)) return i;
  }
  return toks.length > 2 ? 1 : null;
}

function renderTokensAndFilmstrip(res: DiffusionResult) {
  const chipsEl = $("token-chips");
  chipsEl.innerHTML = "";
  res.tokenized.tokens.forEach((tok, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `tok-chip${pinnedTokenIdx === idx ? " active" : ""}`;
    btn.textContent = tok;
    btn.addEventListener("mouseenter", () => {
      if (pinnedTokenIdx === null) {
        const st = getSelectedStep();
        if (!st) return;
        renderAttentionHeatmap($<HTMLCanvasElement>("heatmap-canvas"), $<HTMLCanvasElement>("attn-canvas"), st.crossAttnMap16, idx);
        $("hud-overlay").textContent = `ATTN OVERLAY: "${tok}"`;
        $("attn-tok-label").textContent = `ATTN: "${tok}"`;
      }
    });
    btn.addEventListener("mouseleave", () => {
      if (pinnedTokenIdx === null) {
        const st = getSelectedStep();
        if (!st) return;
        renderAttentionHeatmap($<HTMLCanvasElement>("heatmap-canvas"), $<HTMLCanvasElement>("attn-canvas"), st.crossAttnMap16, null);
        $("hud-overlay").textContent = "OVERLAY: NONE (CLICK TOKEN)";
      }
    });
    btn.addEventListener("click", () => {
      pinnedTokenIdx = pinnedTokenIdx === idx ? null : idx;
      const st = getSelectedStep();
      if (st) {
        renderAttentionHeatmap($<HTMLCanvasElement>("heatmap-canvas"), $<HTMLCanvasElement>("attn-canvas"), st.crossAttnMap16, pinnedTokenIdx);
        $("hud-overlay").textContent = pinnedTokenIdx !== null ? `PINNED ATTN: "${tok}"` : "OVERLAY: NONE (CLICK TOKEN)";
        $("attn-tok-label").textContent = pinnedTokenIdx !== null ? `ATTN: "${tok}"` : "CROSS-ATTN MAP";
        updateActiveHighlights();
      }
    });
    chipsEl.appendChild(btn);
  });

  const stripEl = $("filmstrip");
  stripEl.innerHTML = "";
  res.stepHistory.forEach((st, idx) => {
    const card = document.createElement("div");
    card.className = `step-thumb${idx === selectedStepIdx ? " active" : ""}`;
    const c = document.createElement("canvas");
    c.width = 512;
    c.height = 512;
    drawRgba(c, trajMode === "zt" ? st.rgbaZt : st.rgba);
    const meta = document.createElement("div");
    meta.className = "step-thumb-meta";
    meta.innerHTML = st.isInitNoise
      ? `<span>z_T NOISE</span><span>σ=${st.sigma.toFixed(1)}</span>`
      : `<span>S${st.stepIndex} · t=${st.timestep}</span><span>${Math.round(st.unetMs)}ms</span>`;
    card.appendChild(c);
    card.appendChild(meta);
    card.addEventListener("click", () => {
      stopTrajectoryAnim();
      selectedStepIdx = idx;
      inspectStep(st);
      updateActiveHighlights();
    });
    stripEl.appendChild(card);
  });
}

function updateTelemetry(res: DiffusionResult) {
  $("m-total").textContent = `${Math.round(res.totalMs)}`;
  $("m-unet").textContent = `${Math.round(res.unetTotalMs / res.steps)}`;
  $("m-decode").textContent = `${Math.round(res.decodeMs)}`;
  if (engine) $("m-vram").textContent = (engine.vramBytes / 1073741824).toFixed(2);

  const bd = res.unetBreakdownMs ?? {};
  const clipMs = res.clipGpuMs ?? res.clipMs;
  const convMs = bd["unet_conv"] ?? 0;
  const linMs = bd["unet_lin"] ?? 0;
  const saMs = bd["unet_sa"] ?? 0;
  const caMs = bd["unet_ca"] ?? 0;
  const decMs = res.decodeGpuMs ?? res.decodeMs;
  const maxBar = Math.max(1, clipMs, convMs, linMs, saMs, caMs, decMs);

  const setBar = (id: string, val: number) => {
    $(`st-${id}-bar`).style.width = `${Math.min(100, (val / maxBar) * 100)}%`;
    $(`st-${id}-ms`).textContent = `${val.toFixed(1)} ms`;
  };
  setBar("clip", clipMs);
  setBar("conv", convMs);
  setBar("lin", linMs);
  setBar("sa", saMs);
  setBar("ca", caMs);
  setBar("dec", decMs);
  $("st-dec-label").textContent = res.decoder === "vae" ? "FULL VAE DECODE" : "TAESD DECODE";
}

async function runGeneration(promptOverride?: string, isLiveTyping = false) {
  if (!engine) return;
  if (debounceTimer !== null) {
    window.clearTimeout(debounceTimer);
    debounceTimer = null;
  }
  const prompt = (promptOverride ?? $<HTMLTextAreaElement>("prompt-input").value).trim();
  if (!prompt) return;

  if (isGenerating) {
    // Preserve explicit non-live actions (4/6/8 steps, Full VAE, Presets, Seed) over debounced typing!
    if (!pendingRequest || !isLiveTyping || pendingRequest.isLiveTyping) {
      pendingRequest = { prompt, isLiveTyping };
    }
    return;
  }
  isGenerating = true;
  stopTrajectoryAnim();
  $<HTMLButtonElement>("btn-gen").disabled = true;
  $<HTMLButtonElement>("btn-play-traj").disabled = true;

  try {
    const steps = isLiveTyping ? 1 : Number($<HTMLSelectElement>("steps-select").value);
    const decoder = isLiveTyping
      ? "taesd"
      : ($<HTMLSelectElement>("decoder-select").value as "taesd" | "vae");
    const parsedSeed = Number($<HTMLInputElement>("seed-input").value);
    const seed = Number.isFinite(parsedSeed) ? parsedSeed : 42;

    const res = await engine.generate(prompt, {
      steps,
      seed,
      decoder,
      profileGpu: !isLiveTyping,
      onStep: (st) => {
        inspectStep(st);
      },
    });
    lastResult = res;
    selectedStepIdx = res.stepHistory.length - 1;
    if (pinnedTokenIdx !== null && pinnedTokenIdx >= res.tokenized.tokens.length) {
      pinnedTokenIdx = null;
    }
    inspectStep(res.stepHistory[selectedStepIdx]!);
    renderTokensAndFilmstrip(res);
    updateTelemetry(res);
    renderKernelInspector();
  } catch (err) {
    console.error("[DiffusionUI] Generation failed:", err);
  } finally {
    isGenerating = false;
    $<HTMLButtonElement>("btn-gen").disabled = false;
    $<HTMLButtonElement>("btn-play-traj").disabled = !lastResult || lastResult.stepHistory.length <= 1;
    if (pendingRequest !== null) {
      const next = pendingRequest;
      pendingRequest = null;
      void runGeneration(next.prompt, next.isLiveTyping);
    }
  }
}

async function boot() {
  try {
    setBootStep(0, "active", "INIT");
    setBootProgress(4, "INITIALIZING WEBGPU DEVICE...");
    ctx = await initWebGPU({ enableTimestamps: true });
    $("gpu-ts-badge").textContent = `TIMESTAMP QUERY: ${ctx.hasTimestampQuery ? "ON" : "OFF"} · SUBGROUPS: ${ctx.hasSubgroups ? "ON" : "OFF"}`;
    setBootStep(0, "done", ctx.hasSubgroups ? "SG+TS" : "READY");

    setBootStep(1, "active", "STREAM");
    setBootProgress(8, "FETCHING TOKENIZER & SAFETENSORS HEADERS...");
    const vocabUrl = await resolveAssetUrl("/models/sd-turbo/vocab.json", `${HF_SD_TURBO}/tokenizer/vocab.json`);
    const mergesUrl = await resolveAssetUrl("/models/sd-turbo/merges.txt", `${HF_SD_TURBO}/tokenizer/merges.txt`);
    const [vocabJson, mergesText] = await Promise.all([
      fetch(vocabUrl).then((r) => r.json()),
      fetch(mergesUrl).then((r) => r.text()),
    ]);

    const [textEncoder, unet, taesd, vae] = await Promise.all([
      openRangeSource("/models/sd-turbo/text_encoder.fp16.safetensors", `${HF_SD_TURBO}/text_encoder/model.fp16.safetensors`),
      openRangeSource("/models/sd-turbo/unet.fp16.safetensors", `${HF_SD_TURBO}/unet/diffusion_pytorch_model.fp16.safetensors`),
      openRangeSource("/models/sd-turbo/taesd_decoder.safetensors", `${HF_TAESD}/taesd_decoder.safetensors`),
      openRangeSource("/models/sd-turbo/vae.fp16.safetensors", `${HF_SD_TURBO}/vae/diffusion_pytorch_model.fp16.safetensors`),
    ]);

    engine = await DiffusionEngine.load(
      { vocabJson, mergesText, textEncoder, unet, taesd, vae },
      ctx,
      (pct, msg) => {
        setBootProgress(10 + pct * 0.8, msg);
        if (pct >= 88) {
          setBootStep(1, "done", "2.25 GB");
          setBootStep(2, "active", "STREAM");
        }
      },
    );
    setBootStep(2, "done", "READY");
    setBootStep(3, "active", "WARMUP");
    setBootProgress(93, "COMPILING KERNEL IR & RUNNING WARMUP GENERATION...");

    await runGeneration(undefined, false);
    setBootStep(3, "done", "ONLINE");
    setBootProgress(100, "READY");

    const bootScreen = $("boot-screen");
    bootScreen.classList.add("boot-exit");
    window.setTimeout(() => bootScreen.classList.add("boot-hidden"), 280);
    document.body.dataset.ready = "true";
  } catch (err) {
    console.error("[DiffusionUI] Boot failed:", err);
    setBootStep(1, "error", "FAIL");
    setBootProgress(100, `ERROR: ${err instanceof Error ? err.message : String(err)}`);
    document.body.dataset.error = "true";
  }
}

// Wire UI events
$("prompt-form").addEventListener("submit", (e) => {
  e.preventDefault();
  void runGeneration(undefined, false);
});

$("prompt-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    void runGeneration(undefined, false);
  }
});

$("prompt-input").addEventListener("input", () => {
  if (!liveTypingEnabled) return;
  if (debounceTimer !== null) window.clearTimeout(debounceTimer);
  debounceTimer = window.setTimeout(() => {
    void runGeneration(undefined, true);
  }, 260);
});

$("btn-live").addEventListener("click", () => {
  liveTypingEnabled = !liveTypingEnabled;
  const btn = $("btn-live");
  btn.textContent = `LIVE TYPE: ${liveTypingEnabled ? "ON" : "OFF"}`;
  btn.classList.toggle("toggle-on", liveTypingEnabled);
});

$("btn-rand-seed").addEventListener("click", () => {
  $<HTMLInputElement>("seed-input").value = String(Math.floor(Math.random() * 99999));
  void runGeneration(undefined, false);
});

$("steps-select").addEventListener("change", () => void runGeneration(undefined, false));
$("decoder-select").addEventListener("change", () => void runGeneration(undefined, false));

$("btn-clear-hm").addEventListener("click", () => {
  pinnedTokenIdx = null;
  const st = getSelectedStep();
  if (st) {
    renderAttentionHeatmap($<HTMLCanvasElement>("heatmap-canvas"), $<HTMLCanvasElement>("attn-canvas"), st.crossAttnMap16, null);
    $("hud-overlay").textContent = "OVERLAY: NONE (CLICK TOKEN)";
    updateActiveHighlights();
  }
});

document.querySelectorAll<HTMLButtonElement>(".preset-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const p = btn.dataset.prompt ?? "";
    $<HTMLTextAreaElement>("prompt-input").value = p;
    pinnedTokenIdx = null;
    $("hud-overlay").textContent = "OVERLAY: NONE (CLICK TOKEN)";
    void runGeneration(p, false);
  });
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

$("ttab-zt").addEventListener("click", () => {
  trajMode = "zt";
  $("ttab-zt").classList.add("active");
  $("ttab-x0").classList.remove("active");
  const st = getSelectedStep();
  if (lastResult && st) {
    inspectStep(st);
    renderTokensAndFilmstrip(lastResult);
  }
});

$("ttab-x0").addEventListener("click", () => {
  trajMode = "x0";
  $("ttab-x0").classList.add("active");
  $("ttab-zt").classList.remove("active");
  const st = getSelectedStep();
  if (lastResult && st) {
    inspectStep(st);
    renderTokensAndFilmstrip(lastResult);
  }
});

$("btn-play-traj").addEventListener("click", () => toggleTrajectoryAnim());

void boot();
