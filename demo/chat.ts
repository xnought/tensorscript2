/**
 * TensorScript v2 — WebGPU MoE & Small LLM Mission Control Chat App.
 * Runs IBM Granite-3.1-1B-A400M (32-expert Top-8 MoE, Q4_0) and Qwen3-0.6B (Dense Q4_0)
 * 100% locally on WebGPU with live hardware timestamp-query stage traces & MoE expert routing.
 */
import { initWebGPU, type RuntimeContext } from "../src/runtime/device.js";
import { LlmEngine, type LlmKernelEntry, type LlmTokenTrace } from "../src/llm/engine.js";
import type { ChatMessage } from "../src/llm/tokenizer.js";

interface ModelSpec {
  readonly id: "granite" | "qwen3";
  readonly label: string;
  readonly localUrl: string;
  readonly remoteUrl: string;
}

const MODELS: Record<"granite" | "qwen3", ModelSpec> = {
  granite: {
    id: "granite",
    label: "GRANITE-3.1-1B-A400M",
    localUrl: "/models/granite-3.1-1b-a400m-instruct-Q4_0.gguf",
    remoteUrl:
      "https://huggingface.co/bartowski/granite-3.1-1b-a400m-instruct-GGUF/resolve/main/granite-3.1-1b-a400m-instruct-Q4_0.gguf",
  },
  qwen3: {
    id: "qwen3",
    label: "QWEN3-0.6B",
    localUrl: "/models/Qwen3-0.6B-Q4_0.gguf",
    remoteUrl:
      "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_0.gguf",
  },
};

const $ = <T extends HTMLElement>(id: string): T => document.getElementById(id) as T;

const bootScreen = $<HTMLDivElement>("boot-screen");
const bootBar = $<HTMLDivElement>("boot-bar");
const bootPct = $<HTMLDivElement>("boot-pct");
const bootMsg = $<HTMLSpanElement>("boot-msg");
const bootModelTag = $<HTMLSpanElement>("boot-model-tag");

const modelSelect = $<HTMLSelectElement>("model-select");
const btnClear = $<HTMLButtonElement>("btn-clear");
const chatLog = $<HTMLDivElement>("chat-log");
const chatForm = $<HTMLFormElement>("chat-form");
const promptInput = $<HTMLInputElement>("prompt-input");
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
const wgslView = $<HTMLPreElement>("wgsl-view");

let ctx: RuntimeContext | null = null;
let engine: LlmEngine | null = null;
let kernels: LlmKernelEntry[] = [];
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
      /\b(fn|let|var|if|else|for|return|select|workgroupBarrier|inverseSqrt|exp|cos|sin|pow|max|dot)\b/g,
      `<span class="wg-kw">$1</span>`,
    )
    .replace(/\b(f32|u32|i32|bool|vec2|vec3|vec4|array)\b/g, `<span class="wg-type">$1</span>`);
}

function renderMoeGrid(numExperts: number, active?: readonly number[]): void {
  if (numExperts <= 0) {
    moeTitle.textContent = "DENSE FFN (NO EXPERT ROUTING)";
    moeSparsity.textContent = "100% DENSE";
    moeGrid.innerHTML = "";
    for (let i = 0; i < 16; i++) {
      const c = document.createElement("div");
      c.className = "exp-cell active";
      c.textContent = "FFN";
      moeGrid.appendChild(c);
    }
    return;
  }
  const activeSet = new Set(active ?? []);
  moeTitle.textContent = `MOE EXPERT ROUTER (LAYER ${engine?.config.numLayers ?? 24} · ${numExperts} EXPERTS)`;
  moeSparsity.textContent = `${engine?.config.topK ?? 8} / ${numExperts} ACTIVE (${Math.round(((engine?.config.topK ?? 8) / numExperts) * 100)}%)`;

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

function renderKernelInspector(): void {
  if (!engine) return;
  kernels = engine.getKernelInspection();
  kernelCount.textContent = `${kernels.length} FUSED SHADERS · ${engine.dispatchesPerToken} DISPATCHES/TOK`;
  kernelTabs.innerHTML = "";

  const selectKernel = (idx: number) => {
    const k = kernels[idx]!;
    for (let i = 0; i < kernelTabs.children.length; i++) {
      kernelTabs.children[i]!.classList.toggle("active", i === idx);
    }
    kMetaLeft.textContent = `${k.name} · ${k.dispatchesPerToken}× PER TOKEN`;
    kMetaRight.textContent = `GRID: [${k.workgroups.join(", ")}]`;
    wgslView.innerHTML = highlightWGSL(k.wgsl.trim());
  };

  kernels.forEach((k, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "ktab";
    btn.textContent = k.name;
    btn.addEventListener("click", () => selectKernel(idx));
    kernelTabs.appendChild(btn);
  });

  // Default to the most interesting fused kernel (MoE Gate+Up+SwiGLU or Dense Gate+Up+SwiGLU)
  const defaultIdx = kernels.findIndex((k) => k.id === "moe_gu" || k.id === "ffn_gu");
  selectKernel(defaultIdx >= 0 ? defaultIdx : 0);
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

async function fetchModelBytes(spec: ModelSpec): Promise<Uint8Array> {
  const tryFetch = async (url: string): Promise<Response> => {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status} for ${url}`);
    return res;
  };

  let res: Response;
  try {
    res = await tryFetch(spec.localUrl);
  } catch {
    setBootProgress(15, `LOCAL CACHE MISS — FETCHING FROM HUGGING FACE...`);
    res = await tryFetch(spec.remoteUrl);
  }

  const total = Number(res.headers.get("Content-Length") ?? 0);
  if (!res.body) {
    return new Uint8Array(await res.arrayBuffer());
  }

  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  const t0 = performance.now();

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    const mb = loaded / (1024 * 1024);
    const elapsedSec = Math.max((performance.now() - t0) / 1000, 0.05);
    const mbps = mb / elapsedSec;
    if (total > 0) {
      const frac = loaded / total;
      setBootProgress(12 + frac * 48, `DOWNLOADING ${mb.toFixed(0)} / ${(total / 1048576).toFixed(0)} MB (${mbps.toFixed(0)} MB/S)`);
      setBootStep(1, "active", `${Math.round(frac * 100)}%`);
    } else {
      setBootProgress(35, `DOWNLOADING ${mb.toFixed(0)} MB...`);
    }
  }

  const out = new Uint8Array(loaded);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.byteLength;
  }
  return out;
}

async function loadModel(modelId: "granite" | "qwen3"): Promise<void> {
  modelSelect.value = modelId;
  const spec = MODELS[modelId];
  bootModelTag.textContent = spec.label;
  bootScreen.classList.remove("boot-hidden", "boot-exit");
  for (let i = 0; i < 4; i++) setBootStep(i, "wait", "WAIT");

  try {
    // 1. WebGPU init
    setBootStep(0, "active", "INIT");
    setBootProgress(5, "INITIALIZING WEBGPU ADAPTER...");
    if (!ctx) {
      ctx = await initWebGPU({ enableTimestamps: true });
    }
    adapterSub.textContent = `WEBGPU Q4_0 ENGINE · ${ctx.hasTimestampQuery ? "HW TIMESTAMPS ON" : "WALL-CLOCK TIMING"}`;
    gpuTsBadge.textContent = ctx.hasTimestampQuery ? "TIMESTAMP QUERY: ACTIVE" : "TIMESTAMP QUERY: UNAVAILABLE";
    setBootStep(0, "done", "OK");

    // Dispose old model before allocating new one
    if (engine) {
      engine.dispose();
      engine = null;
    }

    // 2. Fetch GGUF
    setBootStep(1, "active", "0%");
    const bytes = await fetchModelBytes(spec);
    setBootStep(1, "done", `${(bytes.byteLength / 1048576).toFixed(0)} MB`);

    // 3. Repack & upload Q4 weights
    setBootStep(2, "active", "UPLOAD");
    engine = await LlmEngine.fromGgufBytes(bytes, ctx, 1024, (pct, msg) => {
      setBootProgress(60 + pct * 0.32, msg);
    });
    setBootStep(2, "done", `${engine.config.numLayers}L OK`);

    // 4. Warmup 1 token + capture initial GPU trace
    setBootStep(3, "active", "WARMUP");
    setBootProgress(95, "WARMING UP WGSL COMPUTE PIPELINES...");
    const warmTrace = await engine.forwardToken(1, ctx.hasTimestampQuery);
    engine.resetConversation();
    setBootStep(3, "done", warmTrace.gpuMs ? `${warmTrace.gpuMs.toFixed(1)} MS` : "READY");
    setBootProgress(100, "ENGINE ONLINE");

    // Update UI
    const c = engine.config;
    modelSpecEl.textContent =
      c.numExperts > 0
        ? `${c.numLayers}L · D=${c.dim} · ${c.numExperts} EXP TOP-${c.topK} · ${engine.dispatchesPerToken} DISPATCHES/TOK`
        : `${c.numLayers}L · D=${c.dim} · DENSE FFN=${c.ffnDim} · ${engine.dispatchesPerToken} DISPATCHES/TOK`;
    stFfnLabel.textContent = c.numExperts > 0 ? "MOE FFN" : "DENSE FFN";
    renderMoeGrid(c.numExperts, warmTrace.activeExperts);
    updateStagesUI(warmTrace);
    renderKernelInspector();

    history = [];
    chatLog.innerHTML = "";
    appendSystemNotice(
      `Loaded ${c.name} (${c.arch}, ${c.numLayers} layers, ${engine.dispatchesPerToken} dispatches/token). Running 100% locally on WebGPU.`,
    );

    bootScreen.classList.add("boot-exit");
    setTimeout(() => bootScreen.classList.add("boot-hidden"), 280);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    setBootProgress(100, `ERROR: ${msg}`);
    setBootStep(1, "error", "FAIL");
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
    const formatted = engine.tokenizer.formatChat(history);
    const promptIds = engine.tokenizer.encode(formatted);

    const tPrefill0 = performance.now();
    let lastTrace!: LlmTokenTrace;
    for (let i = 0; i < promptIds.length; i++) {
      lastTrace = await engine.forwardToken(promptIds[i]!, false);
    }
    const prefillMs = performance.now() - tPrefill0;
    mPrefill.textContent = String(Math.round(prefillMs));
    setLeds(ledPrefill, Math.min(1, 300 / Math.max(prefillMs, 1)));

    const generatedIds: number[] = [];
    const maxNew = 192;
    let nextId = lastTrace.tokenId;
    const tDec0 = performance.now();
    let lastGpuMs = 0;
    let lastUiUpdate = tDec0;

    for (let step = 0; step < maxNew; step++) {
      if (stopRequested || engine.tokenizer.stopTokenIds.has(nextId)) break;
      generatedIds.push(nextId);

      // Update DOM at ~30-60Hz without ever blocking the GPU loop on vsync!
      const now = performance.now();
      if (step === 0 || now - lastUiUpdate >= 24) {
        body.textContent = engine.tokenizer.decode(generatedIds);
        body.appendChild(cursor);
        chatLog.scrollTop = chatLog.scrollHeight;
        const decElapsed = Math.max(now - tDec0, 1);
        const tps = (generatedIds.length * 1000) / decElapsed;
        mTps.textContent = tps.toFixed(1);
        setLeds(ledTps, tps / 150);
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
    setLeds(ledTps, finalTps / 150);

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
  void loadModel(modelSelect.value as "granite" | "qwen3");
});

document.querySelectorAll<HTMLButtonElement>(".preset-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const p = btn.dataset.prompt;
    if (p) void sendPrompt(p);
  });
});

// Expose debug handle for Playwright verification
(window as unknown as Record<string, unknown>).__tsv2Chat = {
  sendPrompt,
  loadModel,
  getStats: () => ({
    model: engine?.config.name ?? null,
    arch: engine?.config.arch ?? null,
    dispatchesPerToken: engine?.dispatchesPerToken ?? 0,
    tps: Number(mTps.textContent),
    gpuMs: Number(mGpu.textContent),
    prefillMs: Number(mPrefill.textContent),
    seqPos: engine?.seqPos ?? 0,
    messages: history.length,
    lastReply: history[history.length - 1]?.content ?? "",
  }),
};

void loadModel("granite");
