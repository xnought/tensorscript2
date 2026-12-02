/**
 * TensorScript v2 — WebGPU MoE Mission Control Chat App.
 * Runs IBM Granite-3.1-1B-A400M (32-expert Top-8 MoE, Q4_0, ~0.8 GiB VRAM)
 * 100% locally on WebGPU with live hardware timestamp-query stage traces & MoE expert routing.
 */
import { initWebGPU, type RuntimeContext } from "../src/runtime/device.js";
import { createUrlGgufSource } from "../src/llm/gguf.js";
import { LlmEngine, type LlmKernelEntry, type LlmTokenTrace } from "../src/llm/engine.js";
import type { ChatMessage } from "../src/llm/tokenizer.js";

type ModelId = "granite" | "olmoe";

interface ModelSpec {
  readonly id: ModelId;
  readonly label: string;
  readonly localUrl: string;
  readonly remoteUrl: string;
}

const MODELS: Record<ModelId, ModelSpec> = {
  granite: {
    id: "granite",
    label: "GRANITE-3.1-1B-A400M (MOE 32x8)",
    localUrl: "/models/granite-3.1-1b-a400m-instruct-Q4_0.gguf",
    remoteUrl:
      "https://huggingface.co/bartowski/granite-3.1-1b-a400m-instruct-GGUF/resolve/main/granite-3.1-1b-a400m-instruct-Q4_0.gguf",
  },
  olmoe: {
    id: "olmoe",
    label: "OLMOE-1B-7B-0125 (MOE 64x8)",
    localUrl: "/models/OLMoE-1B-7B-0125-Instruct-Q4_0.gguf",
    remoteUrl:
      "https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct-GGUF/resolve/main/OLMoE-1B-7B-0125-Instruct-Q4_0.gguf",
  },
};

const $ = <T extends HTMLElement>(id: string): T => document.getElementById(id) as T;

const bootScreen = $<HTMLDivElement>("boot-screen");
const bootBar = $<HTMLDivElement>("boot-bar");
const bootPct = $<HTMLDivElement>("boot-pct");
const bootMsg = $<HTMLSpanElement>("boot-msg");
const bootModelTag = $<HTMLSpanElement>("boot-model-tag");

const modelSelect = $<HTMLSelectElement>("model-select");
const maxTokSelect = $<HTMLSelectElement>("max-tok-select");
const btnClear = $<HTMLButtonElement>("btn-clear");
const chatLog = $<HTMLDivElement>("chat-log");
const chatForm = $<HTMLFormElement>("chat-form");
const promptInput = $<HTMLTextAreaElement>("prompt-input");
const btnSend = $<HTMLButtonElement>("btn-send");
const btnStop = $<HTMLButtonElement>("btn-stop");

const adapterSub = $<HTMLDivElement>("adapter-sub");
const modelSpecEl = $<HTMLSpanElement>("model-spec");
const gpuTsBadge = $<HTMLSpanElement>("gpu-ts-badge");

const mTps = $<HTMLDivElement>("m-tps");
const mGpu = $<HTMLDivElement>("m-gpu");
const mPrefill = $<HTMLDivElement>("m-prefill");
const mPos = $<HTMLDivElement>("m-pos");

const stAttnProjBar = $<HTMLDivElement>("st-attnproj-bar");
const stAttnProjMs = $<HTMLSpanElement>("st-attnproj-ms");
const stAttnKvBar = $<HTMLDivElement>("st-attnkv-bar");
const stAttnKvMs = $<HTMLSpanElement>("st-attnkv-ms");
const stFfnLabel = $<HTMLSpanElement>("st-ffn-label");
const stFfnBar = $<HTMLDivElement>("st-ffn-bar");
const stFfnMs = $<HTMLSpanElement>("st-ffn-ms");
const stLmBar = $<HTMLDivElement>("st-lm-bar");
const stLmMs = $<HTMLSpanElement>("st-lm-ms");

const moeTitle = $<HTMLSpanElement>("moe-title");
const moeSparsity = $<HTMLSpanElement>("moe-sparsity");
const moeGrid = $<HTMLDivElement>("moe-grid");

const kernelCount = $<HTMLSpanElement>("kernel-count");
const kernelTabs = $<HTMLDivElement>("kernel-tabs");
const kMetaLeft = $<HTMLSpanElement>("k-meta-left");
const kMetaRight = $<HTMLSpanElement>("k-meta-right");
const kOptPasses = $<HTMLDivElement>("k-opt-passes");
const vtabIr = $<HTMLButtonElement>("vtab-ir");
const vtabWgsl = $<HTMLButtonElement>("vtab-wgsl");
const wgslView = $<HTMLPreElement>("wgsl-view");

let ctx: RuntimeContext | null = null;
let engine: LlmEngine | null = null;
let kernels: LlmKernelEntry[] = [];
let selectedKernelIdx = 0;
let inspectMode: "ir" | "wgsl" = "ir";
let history: ChatMessage[] = [];
let generating = false;
let stopRequested = false;

function initLedBar(id: string): HTMLDivElement[] {
  const el = $<HTMLDivElement>(id);
  el.innerHTML = "";
  const leds: HTMLDivElement[] = [];
  for (let i = 0; i < 10; i++) {
    const d = document.createElement("div");
    d.className = "led";
    el.appendChild(d);
    leds.push(d);
  }
  return leds;
}

const ledTps = initLedBar("led-tps");
const ledGpu = initLedBar("led-gpu");
const ledPrefill = initLedBar("led-prefill");
const ledPos = initLedBar("led-pos");

function setLeds(leds: HTMLDivElement[], frac: number): void {
  const lit = Math.max(0, Math.min(10, Math.round(frac * 10)));
  for (let i = 0; i < leds.length; i++) {
    leds[i]!.classList.toggle("on", i < lit);
  }
}

function setBootStep(idx: number, state: "wait" | "active" | "done" | "error", text: string): void {
  const row = $<HTMLDivElement>(`bstep-${idx}`);
  const stat = $<HTMLSpanElement>(`bstat-${idx}`);
  row.className = `boot-step ${state === "wait" ? "" : state}`;
  stat.textContent = text;
}

function setBootProgress(pct: number, msg: string): void {
  const clamped = Math.max(0, Math.min(100, Math.round(pct)));
  bootBar.style.width = `${clamped}%`;
  bootPct.textContent = `${clamped}%`;
  bootMsg.textContent = msg;
}

function highlightWGSL(src: string): string {
  const esc = src
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
  return esc
    .replace(/(\/\/[^\n]*)/g, `<span class="wg-cmt">$1</span>`)
    .replace(/(@(?:group|binding|compute|workgroup_size|builtin)\b)/g, `<span class="wg-attr">$1</span>`)
    .replace(
      /\b(fn|let|var|if|else|for|return|select|workgroupBarrier|inverseSqrt|unpack2x16float|exp|cos|sin|pow|max|dot)\b/g,
      `<span class="wg-kw">$1</span>`,
    )
    .replace(/\b(f32|u32|i32|bool|vec2|vec3|vec4|array)\b/g, `<span class="wg-type">$1</span>`);
}

function renderMoeGrid(numExperts: number, active?: readonly number[]): void {
  const activeSet = new Set(active ?? []);
  const topK = engine?.config.topK ?? 8;
  const pct = numExperts > 0 ? Math.round((topK / numExperts) * 100) : 100;
  moeTitle.textContent = `MOE EXPERT ROUTER (LAYER ${engine?.config.numLayers ?? 24} · ${numExperts} EXPERTS)`;
  moeSparsity.textContent = `${topK} / ${numExperts} ACTIVE (${pct}%)`;
  moeGrid.classList.toggle("dense-128", numExperts > 32);

  if (moeGrid.childElementCount !== numExperts) {
    moeGrid.innerHTML = "";
    for (let i = 0; i < numExperts; i++) {
      const c = document.createElement("div");
      c.className = "exp-cell";
      c.textContent = String(i).padStart(2, "0");
      moeGrid.appendChild(c);
    }
  }
  for (let i = 0; i < numExperts; i++) {
    const cell = moeGrid.children[i] as HTMLElement;
    cell.classList.toggle("active", activeSet.has(i));
  }
}

function highlightIR(src: string): string {
  const esc = src
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
  return esc
    .replace(/(;[^\n]*)/g, `<span class="wg-cmt">$1</span>`)
    .replace(
      /\b(DEFINE_GLOBAL|DEFINE_LOCAL|KERNEL|ALLOCA|STORE|LOAD|BARRIER\.workgroup|REDUCE_TREE\.sum|Q4_GEMV\.\w+|MOE_INDEXED_GEMV\.\w+|MOE_DOWN_WEIGHTED_SUM\.\w+|HOIST_LOCAL|FUSED_RESIDUAL_ADD|SWIGLU_CLAMP|UNPACK_F16|DOT_Q4_2ROW|DOT_Q4_PAIR|RMSNORM\.\S+|ROPE\.\S+|SCATTER|SOFTMAX|TOP_K|RANGE|IF|ELSE|FOR|RET)\b/g,
      `<span class="wg-kw">$1</span>`,
    )
    .replace(/(%[a-zA-Z0-9_]+|@[a-zA-Z0-9_]+)/g, `<span class="wg-attr">$1</span>`)
    .replace(/\b(f32|u32|i32|bool|vec2|vec3|vec4|array|ptr)\b/g, `<span class="wg-type">$1</span>`);
}

function renderSelectedKernel(): void {
  const k = kernels[selectedKernelIdx];
  if (!k) return;
  for (let i = 0; i < kernelTabs.children.length; i++) {
    kernelTabs.children[i]!.classList.toggle("active", i === selectedKernelIdx);
  }
  vtabIr.classList.toggle("active", inspectMode === "ir");
  vtabWgsl.classList.toggle("active", inspectMode === "wgsl");
  kMetaLeft.textContent = `${k.name} · ${k.dispatchesPerToken}× PER TOKEN`;
  kMetaRight.textContent = `GRID: [${k.workgroups.join(", ")}]`;
  kOptPasses.innerHTML =
    k.passes.length > 0
      ? k.passes.map((p) => `<span class="opt-badge">${p}</span>`).join("")
      : `<span class="opt-badge">DIRECT</span>`;
  wgslView.innerHTML =
    inspectMode === "ir" ? highlightIR(k.irText.trim()) : highlightWGSL(k.wgsl.trim());
}

vtabIr.addEventListener("click", () => {
  inspectMode = "ir";
  renderSelectedKernel();
});
vtabWgsl.addEventListener("click", () => {
  inspectMode = "wgsl";
  renderSelectedKernel();
});

function renderKernelInspector(): void {
  if (!engine) return;
  kernels = engine.getKernelInspection();
  kernelCount.textContent = `${kernels.length} IR KERNELS · ${engine.dispatchesPerToken} DISPATCHES/TOK`;
  kernelTabs.innerHTML = "";

  kernels.forEach((k, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "ktab";
    btn.textContent = k.name;
    btn.addEventListener("click", () => {
      selectedKernelIdx = idx;
      renderSelectedKernel();
    });
    kernelTabs.appendChild(btn);
  });

  const defaultIdx = kernels.findIndex((k) => k.id === "moe_gu");
  selectedKernelIdx = defaultIdx >= 0 ? defaultIdx : 0;
  renderSelectedKernel();
}

function updateStagesUI(trace: LlmTokenTrace): void {
  if (trace.gpuMs !== null) {
    mGpu.textContent = trace.gpuMs.toFixed(2);
    setLeds(ledGpu, Math.min(1, 10 / Math.max(trace.gpuMs, 1)));
  }
  if (trace.stages) {
    const { attnProjMs, attnKvMs, ffnOrMoeMs, lmHeadMs } = trace.stages;
    const total = Math.max(attnProjMs + attnKvMs + ffnOrMoeMs + lmHeadMs, 0.001);
    stAttnProjBar.style.width = `${(attnProjMs / total) * 100}%`;
    stAttnProjMs.textContent = `${attnProjMs.toFixed(2)} ms`;
    stAttnKvBar.style.width = `${(attnKvMs / total) * 100}%`;
    stAttnKvMs.textContent = `${attnKvMs.toFixed(2)} ms`;
    stFfnBar.style.width = `${(ffnOrMoeMs / total) * 100}%`;
    stFfnMs.textContent = `${ffnOrMoeMs.toFixed(2)} ms`;
    stLmBar.style.width = `${(lmHeadMs / total) * 100}%`;
    stLmMs.textContent = `${lmHeadMs.toFixed(2)} ms`;
  }
  if (trace.activeExperts && engine) {
    renderMoeGrid(engine.config.numExperts, trace.activeExperts);
  }
}

async function openModelSource(spec: ModelSpec) {
  const isLocal =
    window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1";
  if (isLocal) {
    try {
      return await createUrlGgufSource(spec.localUrl);
    } catch (err) {
      console.warn(`[chat] local model probe failed for ${spec.localUrl}:`, err);
    }
  }
  setBootProgress(10, `STREAMING FROM HUGGING FACE CDN...`);
  return await createUrlGgufSource(spec.remoteUrl);
}

async function loadModel(modelId: ModelId): Promise<void> {
  modelSelect.value = modelId;
  const url = new URL(window.location.href);
  if (url.searchParams.get("model") !== modelId) {
    url.searchParams.set("model", modelId);
    window.history.replaceState(null, "", url.toString());
  }
  const spec = MODELS[modelId];
  bootModelTag.textContent = spec.label;
  bootScreen.classList.remove("boot-hidden", "boot-exit");
  for (let i = 0; i < 4; i++) setBootStep(i, "wait", "WAIT");

  try {
    setBootStep(0, "active", "INIT");
    setBootProgress(5, "INITIALIZING WEBGPU ADAPTER...");
    if (!ctx) {
      ctx = await initWebGPU({ enableTimestamps: true });
    }
    adapterSub.textContent = `WEBGPU Q4_0 STREAMING ENGINE · ${ctx.hasTimestampQuery ? "HW TIMESTAMPS ON" : "WALL-CLOCK TIMING"}`;
    gpuTsBadge.textContent = ctx.hasTimestampQuery ? "TIMESTAMP QUERY: ACTIVE" : "TIMESTAMP QUERY: UNAVAILABLE";
    setBootStep(0, "done", "OK");

    if (engine) {
      engine.dispose();
      engine = null;
    }

    setBootStep(1, "active", "CONNECT");
    setBootProgress(10, `OPENING RANGE STREAM FOR ${spec.label}...`);
    const source = await openModelSource(spec);
    const fileGiB = (source.byteLength / 1073741824).toFixed(2);
    setBootStep(1, "done", `${fileGiB} GiB`);

    setBootStep(2, "active", "STREAMING");
    engine = await LlmEngine.fromGgufSource(source, ctx, 4096, (pct, msg) => {
      setBootProgress(12 + pct * 0.82, msg);
      setBootStep(2, "active", `${Math.round(pct)}%`);
    });
    const vramGiB = (engine.vramBytes / 1073741824).toFixed(2);
    setBootStep(2, "done", `${vramGiB} GiB VRAM`);

    setBootStep(3, "active", "WARMUP");
    setBootProgress(96, "WARMING UP WGSL COMPUTE PIPELINES...");
    const warmTrace = await engine.forwardToken(1, ctx.hasTimestampQuery);
    engine.resetConversation();
    setBootStep(3, "done", warmTrace.gpuMs ? `${warmTrace.gpuMs.toFixed(1)} MS` : "READY");
    setBootProgress(100, "ENGINE ONLINE");

    const c = engine.config;
    modelSpecEl.textContent =
      `${c.numLayers}L · D=${c.dim} · ${c.numExperts} EXP TOP-${c.topK} · ${vramGiB} GiB VRAM · ${engine.dispatchesPerToken} DISPATCHES/TOK`;
    stFfnLabel.textContent = "MOE FFN";
    renderMoeGrid(c.numExperts, warmTrace.activeExperts);
    updateStagesUI(warmTrace);
    renderKernelInspector();

    history = [];
    chatLog.innerHTML = "";
    appendSystemNotice(
      `Loaded ${c.name} (${c.arch}, ${c.numLayers} layers, ${c.numExperts} experts top-${c.topK}, ${vramGiB} GiB VRAM, ${engine.dispatchesPerToken} dispatches/token). Running 100% locally on WebGPU.`,
    );

    bootScreen.classList.add("boot-exit");
    setTimeout(() => bootScreen.classList.add("boot-hidden"), 280);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    setBootProgress(100, `ERROR: ${msg}`);
    setBootStep(2, "error", "FAIL");
    console.error("[chat] load failed:", err);
  }
}

function appendSystemNotice(text: string): void {
  const div = document.createElement("div");
  div.className = "msg";
  div.innerHTML = `<div class="msg-head"><span>SYSTEM</span><span>READY</span></div><div class="msg-body" style="color: var(--text-dim)">${text}</div>`;
  chatLog.appendChild(div);
}

function appendMessage(role: "user" | "assistant", text: string): {
  body: HTMLDivElement;
  stats: HTMLDivElement;
} {
  const wrap = document.createElement("div");
  wrap.className = `msg ${role}`;
  const head = document.createElement("div");
  head.className = "msg-head";
  head.innerHTML = `<span class="msg-role">${role === "user" ? "USER" : (engine?.config.name ?? "ASSISTANT").toUpperCase()}</span><span>${new Date().toLocaleTimeString()}</span>`;
  const body = document.createElement("div");
  body.className = "msg-body";
  body.textContent = text;
  const stats = document.createElement("div");
  stats.className = "msg-stats";
  stats.style.display = "none";

  wrap.appendChild(head);
  wrap.appendChild(body);
  wrap.appendChild(stats);
  chatLog.appendChild(wrap);
  chatLog.scrollTop = chatLog.scrollHeight;
  return { body, stats };
}

async function sendPrompt(prompt: string): Promise<void> {
  if (!engine || !ctx || generating || !prompt.trim()) return;
  generating = true;
  stopRequested = false;
  btnSend.disabled = true;
  btnStop.disabled = false;
  modelSelect.disabled = true;

  history.push({ role: "user", content: prompt.trim() });
  appendMessage("user", prompt.trim());
  const { body, stats } = appendMessage("assistant", "");
  const cursor = document.createElement("span");
  cursor.className = "cursor-blink";
  body.appendChild(cursor);

  try {
    engine.resetConversation();
    let formatted = engine.tokenizer.formatChat(history);
    let promptIds = engine.tokenizer.encode(formatted);
    const maxPromptBudget = engine.config.maxSeq - 32;
    while (promptIds.length > maxPromptBudget && history.length > 1) {
      history.splice(0, history.length > 2 ? 2 : 1);
      formatted = engine.tokenizer.formatChat(history);
      promptIds = engine.tokenizer.encode(formatted);
    }

    const tPrefill0 = performance.now();
    let lastTrace!: LlmTokenTrace;
    for (let i = 0; i < promptIds.length; i++) {
      lastTrace = await engine.forwardToken(promptIds[i]!, false);
    }
    const prefillMs = performance.now() - tPrefill0;
    mPrefill.textContent = String(Math.round(prefillMs));
    setLeds(ledPrefill, Math.min(1, 300 / Math.max(prefillMs, 1)));

    const generatedIds: number[] = [];
    const requestedMaxNew = Number.parseInt(maxTokSelect.value, 10) || 2048;
    const maxNew = Math.min(requestedMaxNew, Math.max(0, engine.config.maxSeq - engine.seqPos - 1));
    let nextId = lastTrace.tokenId;
    const tDec0 = performance.now();
    let lastGpuMs = 0;
    let lastUiUpdate = tDec0;

    for (let step = 0; step < maxNew; step++) {
      if (stopRequested || engine.tokenizer.stopTokenIds.has(nextId)) break;
      generatedIds.push(nextId);

      const now = performance.now();
      if (step === 0 || now - lastUiUpdate >= 24) {
        body.textContent = engine.tokenizer.decode(generatedIds);
        body.appendChild(cursor);
        chatLog.scrollTop = chatLog.scrollHeight;
        const decElapsed = Math.max(now - tDec0, 1);
        const tps = (generatedIds.length * 1000) / decElapsed;
        mTps.textContent = tps.toFixed(1);
        setLeds(ledTps, tps / 250);
        mPos.textContent = String(engine.seqPos);
        setLeds(ledPos, engine.seqPos / engine.config.maxSeq);
        lastUiUpdate = now;
      }

      const shouldProfile = ctx.hasTimestampQuery && (step === 0 || step % 8 === 0);
      const trace = await engine.forwardToken(nextId, shouldProfile);
      if (trace.gpuMs !== null) {
        lastGpuMs = trace.gpuMs;
        updateStagesUI(trace);
      }
      nextId = trace.tokenId;
    }

    cursor.remove();
    const finalText = engine.tokenizer.decode(generatedIds);
    body.textContent = finalText;
    history.push({ role: "assistant", content: finalText });

    const totalDecMs = Math.max(performance.now() - tDec0, 1);
    const finalTps = (generatedIds.length * 1000) / totalDecMs;
    mTps.textContent = finalTps.toFixed(1);
    setLeds(ledTps, finalTps / 250);

    stats.style.display = "block";
    stats.textContent =
      `${generatedIds.length} TOKENS · ${finalTps.toFixed(1)} TOK/S · ` +
      `${lastGpuMs > 0 ? `${lastGpuMs.toFixed(2)} MS GPU/TOK · ` : ""}` +
      `PREFILL ${Math.round(prefillMs)} MS (${promptIds.length} PROMPT TOK)`;
  } catch (err) {
    cursor.remove();
    body.textContent = `ERROR: ${err instanceof Error ? err.message : String(err)}`;
  } finally {
    generating = false;
    btnSend.disabled = false;
    btnStop.disabled = true;
    modelSelect.disabled = false;
    promptInput.focus();
  }
}

chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const q = promptInput.value;
  promptInput.value = "";
  void sendPrompt(q);
});

promptInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    const q = promptInput.value;
    promptInput.value = "";
    void sendPrompt(q);
  }
});

btnStop.addEventListener("click", () => {
  stopRequested = true;
});

btnClear.addEventListener("click", () => {
  if (generating) return;
  history = [];
  engine?.resetConversation();
  chatLog.innerHTML = "";
  mPos.textContent = "0";
  setLeds(ledPos, 0);
  appendSystemNotice("Conversation & KV cache cleared.");
});

modelSelect.addEventListener("change", () => {
  if (generating) return;
  void loadModel(modelSelect.value as ModelId);
});

document.querySelectorAll<HTMLButtonElement>(".preset-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const p = btn.dataset.prompt;
    if (p) void sendPrompt(p);
  });
});

(window as unknown as Record<string, unknown>).__tsv2Chat = {
  sendPrompt,
  loadModel,
  getStats: () => ({
    model: engine?.config.name ?? null,
    arch: engine?.config.arch ?? null,
    vramGiB: engine ? Number((engine.vramBytes / 1073741824).toFixed(2)) : 0,
    dispatchesPerToken: engine?.dispatchesPerToken ?? 0,
    tps: Number(mTps.textContent),
    gpuMs: Number(mGpu.textContent),
    prefillMs: Number(mPrefill.textContent),
    seqPos: engine?.seqPos ?? 0,
    messages: history.length,
    lastReply: history[history.length - 1]?.content ?? "",
  }),
};

const initialParam = new URLSearchParams(window.location.search).get("model");
const initialModel: ModelId = initialParam === "olmoe" ? "olmoe" : "granite";
void loadModel(initialModel);
