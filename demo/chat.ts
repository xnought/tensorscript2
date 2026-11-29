/**
 * TensorScript v2 — WebGPU MoE & Reasoning Mission Control Chat App.
 * Runs:
 *   - IBM Granite-3.1-1B-A400M (32-expert Top-8 MoE, Q4_0, ~0.8 GB)
 *   - Qwen3-30B-A3B (128-expert Top-8 MoE Reasoning, Q4_0, ~16.2 GB streamed tensor-by-tensor!)
 * 100% locally on WebGPU with live hardware timestamp-query stage traces, MoE expert routing & <think> traces.
 */
import { initWebGPU, type RuntimeContext } from "../src/runtime/device.js";
import { createUrlGgufSource } from "../src/llm/gguf.js";
import { LlmEngine, type LlmKernelEntry, type LlmTokenTrace } from "../src/llm/engine.js";
import type { ChatMessage } from "../src/llm/tokenizer.js";

type ModelId = "granite" | "qwen3moe";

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
  qwen3moe: {
    id: "qwen3moe",
    label: "QWEN3-30B-A3B (MOE 128x8 THINK)",
    localUrl: "/models/Qwen3-30B-A3B-Q4_0.gguf",
    remoteUrl:
      "https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q4_0.gguf",
  },
};

const $ = <T extends HTMLElement>(id: string): T => document.getElementById(id) as T;

const bootScreen = $<HTMLDivElement>("boot-screen");
const bootBar = $<HTMLDivElement>("boot-bar");
const bootPct = $<HTMLDivElement>("boot-pct");
const bootMsg = $<HTMLSpanElement>("boot-msg");
const bootModelTag = $<HTMLSpanElement>("boot-model-tag");

const modelSelect = $<HTMLSelectElement>("model-select");
const btnThink = $<HTMLButtonElement>("btn-think");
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
let enableThinking = true;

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
  const pct = numExperts > 0 ? ((topK / numExperts) * 100).toFixed(numExperts >= 100 ? 2 : 0) : "100";
  moeTitle.textContent = `MOE EXPERT ROUTER (LAYER ${engine?.config.numLayers ?? 24} · ${numExperts} EXPERTS)`;
  moeSparsity.textContent = `${topK} / ${numExperts} ACTIVE (${pct}%)`;
  moeGrid.classList.toggle("dense-128", numExperts > 32);

  if (moeGrid.childElementCount !== numExperts) {
    moeGrid.innerHTML = "";
    for (let i = 0; i < numExperts; i++) {
      const c = document.createElement("div");
      c.className = "exp-cell";
      c.textContent = numExperts >= 100 ? String(i) : String(i).padStart(2, "0");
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

  const defaultIdx = kernels.findIndex((k) => k.id === "moe_gu");
  selectKernel(defaultIdx >= 0 ? defaultIdx : 0);
}

function updateStagesUI(trace: LlmTokenTrace): void {
  if (trace.gpuMs !== null) {
    mGpu.textContent = trace.gpuMs.toFixed(2);
    setLeds(ledGpu, Math.min(1, 15 / Math.max(trace.gpuMs, 1)));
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

/** Split raw model output into optional `<think>...</think>` reasoning trace and final answer. */
function splitThinking(raw: string): { think: string | null; answer: string; thinkingDone: boolean } {
  const start = raw.indexOf("<think>");
  if (start === -1) return { think: null, answer: raw, thinkingDone: true };
  const end = raw.indexOf("</think>", start + 7);
  if (end === -1) {
    return {
      think: raw.slice(start + 7).replace(/^\n+/, ""),
      answer: "",
      thinkingDone: false,
    };
  }
  return {
    think: raw.slice(start + 7, end).trim(),
    answer: raw.slice(end + 8).replace(/^\n+/, ""),
    thinkingDone: true,
  };
}

async function openModelSource(spec: ModelSpec) {
  try {
    return await createUrlGgufSource(spec.localUrl);
  } catch (err) {
    console.warn(`[chat] local model probe failed for ${spec.localUrl}:`, err);
    setBootProgress(10, `LOCAL CACHE MISS — STREAMING FROM HUGGING FACE...`);
    return await createUrlGgufSource(spec.remoteUrl);
  }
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
    // 1. WebGPU init
    setBootStep(0, "active", "INIT");
    setBootProgress(3, "INITIALIZING WEBGPU ADAPTER...");
    if (!ctx) {
      ctx = await initWebGPU({ enableTimestamps: true });
    }
    adapterSub.textContent = `WEBGPU Q4_0 STREAMING ENGINE · ${ctx.hasTimestampQuery ? "HW TIMESTAMPS ON" : "WALL-CLOCK TIMING"}`;
    gpuTsBadge.textContent = ctx.hasTimestampQuery ? "TIMESTAMP QUERY: ACTIVE" : "TIMESTAMP QUERY: UNAVAILABLE";
    setBootStep(0, "done", "OK");

    // Dispose old model first to immediately free GPU VRAM before streaming the next model!
    if (engine) {
      engine.dispose();
      engine = null;
    }

    // 2. Open Range-streaming GGUF source (0 full-file RAM buffer!)
    setBootStep(1, "active", "CONNECT");
    setBootProgress(6, `OPENING RANGE STREAM FOR ${spec.label}...`);
    const source = await openModelSource(spec);
    const fileGiB = (source.byteLength / 1073741824).toFixed(2);
    setBootStep(1, "done", `${fileGiB} GiB`);

    // 3. Stream tensor-by-tensor directly into WebGPU with f16-packed scales!
    setBootStep(2, "active", "STREAMING");
    engine = await LlmEngine.fromGgufSource(source, ctx, 1024, (pct, msg) => {
      setBootProgress(8 + pct * 0.86, msg);
      setBootStep(2, "active", `${Math.round(pct)}%`);
    });
    const vramGiB = (engine.vramBytes / 1073741824).toFixed(2);
    setBootStep(2, "done", `${vramGiB} GiB VRAM`);

    // 4. Warmup 1 token + capture initial GPU trace
    setBootStep(3, "active", "WARMUP");
    setBootProgress(96, "WARMING UP WGSL COMPUTE PIPELINES...");
    const warmTrace = await engine.forwardToken(1, ctx.hasTimestampQuery);
    engine.resetConversation();
    setBootStep(3, "done", warmTrace.gpuMs ? `${warmTrace.gpuMs.toFixed(1)} MS` : "READY");
    setBootProgress(100, "ENGINE ONLINE");

    // Update UI
    const c = engine.config;
    modelSpecEl.textContent =
      `${c.numLayers}L · D=${c.dim} · ${c.numExperts} EXP TOP-${c.topK} · ${vramGiB} GiB VRAM · ${engine.dispatchesPerToken} DISPATCHES/TOK`;
    stFfnLabel.textContent = "MOE FFN";
    btnThink.disabled = !c.supportsThinking;
    btnThink.textContent = c.supportsThinking
      ? enableThinking
        ? "THINK: ON"
        : "THINK: OFF"
      : "THINK: N/A";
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

interface AssistantMsgNodes {
  thinkDetails: HTMLDetailsElement;
  thinkSummary: HTMLElement;
  thinkBody: HTMLDivElement;
  answerBody: HTMLDivElement;
  stats: HTMLDivElement;
}

function appendUserMessage(text: string): void {
  const wrap = document.createElement("div");
  wrap.className = "msg user";
  wrap.innerHTML = `<div class="msg-head"><span class="msg-role">USER</span><span>${new Date().toLocaleTimeString()}</span></div>`;
  const body = document.createElement("div");
  body.className = "msg-body";
  body.textContent = text;
  wrap.appendChild(body);
  chatLog.appendChild(wrap);
  chatLog.scrollTop = chatLog.scrollHeight;
}

function appendAssistantMessage(): AssistantMsgNodes {
  const wrap = document.createElement("div");
  wrap.className = "msg assistant";
  const head = document.createElement("div");
  head.className = "msg-head";
  head.innerHTML = `<span class="msg-role">${(engine?.config.name ?? "ASSISTANT").toUpperCase()}</span><span>${new Date().toLocaleTimeString()}</span>`;

  const thinkDetails = document.createElement("details");
  thinkDetails.className = "think-box";
  thinkDetails.open = true;
  thinkDetails.style.display = "none";
  const thinkSummary = document.createElement("summary");
  thinkSummary.textContent = "REASONING TRACE (<think>)";
  const thinkBody = document.createElement("div");
  thinkBody.className = "think-body";
  thinkDetails.appendChild(thinkSummary);
  thinkDetails.appendChild(thinkBody);

  const answerBody = document.createElement("div");
  answerBody.className = "msg-body";

  const stats = document.createElement("div");
  stats.className = "msg-stats";
  stats.style.display = "none";

  wrap.appendChild(head);
  wrap.appendChild(thinkDetails);
  wrap.appendChild(answerBody);
  wrap.appendChild(stats);
  chatLog.appendChild(wrap);
  chatLog.scrollTop = chatLog.scrollHeight;
  return { thinkDetails, thinkSummary, thinkBody, answerBody, stats };
}

async function sendPrompt(prompt: string): Promise<void> {
  if (!engine || !ctx || generating || !prompt.trim()) return;
  generating = true;
  stopRequested = false;
  btnSend.disabled = true;
  btnStop.disabled = false;
  modelSelect.disabled = true;
  btnThink.disabled = true;

  history.push({ role: "user", content: prompt.trim() });
  appendUserMessage(prompt.trim());
  const nodes = appendAssistantMessage();
  const cursor = document.createElement("span");
  cursor.className = "cursor-blink";
  nodes.answerBody.appendChild(cursor);

  try {
    engine.resetConversation();
    const useThink = engine.config.supportsThinking && enableThinking;
    const formatted = engine.tokenizer.formatChat(history, useThink);
    const promptIds = engine.tokenizer.encode(formatted);

    const tPrefill0 = performance.now();
    let lastTrace!: LlmTokenTrace;
    for (let i = 0; i < promptIds.length; i++) {
      lastTrace = await engine.forwardToken(promptIds[i]!, false);
    }
    const prefillMs = performance.now() - tPrefill0;
    mPrefill.textContent = String(Math.round(prefillMs));
    setLeds(ledPrefill, Math.min(1, 500 / Math.max(prefillMs, 1)));

    const generatedIds: number[] = [];
    const maxNew = useThink ? 512 : 256;
    let nextId = lastTrace.tokenId;
    const tDec0 = performance.now();
    let lastGpuMs = 0;
    let lastUiUpdate = tDec0;

    const renderDecoded = (raw: string, streaming: boolean) => {
      const { think, answer, thinkingDone } = splitThinking(raw);
      if (think !== null) {
        nodes.thinkDetails.style.display = "block";
        nodes.thinkSummary.textContent = thinkingDone
          ? `REASONING TRACE (${think.length} CHARS · CLICK TO TOGGLE)`
          : `REASONING TRACE (THINKING...)`;
        nodes.thinkBody.textContent = think;
        if (streaming && !thinkingDone) {
          nodes.thinkBody.appendChild(cursor);
          nodes.thinkBody.scrollTop = nodes.thinkBody.scrollHeight;
        }
      }
      nodes.answerBody.textContent = answer;
      if (streaming && thinkingDone) {
        nodes.answerBody.appendChild(cursor);
      }
      chatLog.scrollTop = chatLog.scrollHeight;
    };

    for (let step = 0; step < maxNew; step++) {
      if (stopRequested || engine.tokenizer.stopTokenIds.has(nextId)) break;
      generatedIds.push(nextId);

      const now = performance.now();
      if (step === 0 || now - lastUiUpdate >= 24) {
        renderDecoded(engine.tokenizer.decode(generatedIds), true);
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
    const rawFinal = engine.tokenizer.decode(generatedIds);
    renderDecoded(rawFinal, false);
    const { answer } = splitThinking(rawFinal);
    history.push({ role: "assistant", content: answer || rawFinal });

    const totalDecMs = Math.max(performance.now() - tDec0, 1);
    const finalTps = (generatedIds.length * 1000) / totalDecMs;
    mTps.textContent = finalTps.toFixed(1);
    setLeds(ledTps, finalTps / 150);

    nodes.stats.style.display = "block";
    nodes.stats.textContent =
      `${generatedIds.length} TOKENS · ${finalTps.toFixed(1)} TOK/S · ` +
      `${lastGpuMs > 0 ? `${lastGpuMs.toFixed(2)} MS GPU/TOK · ` : ""}` +
      `PREFILL ${Math.round(prefillMs)} MS (${promptIds.length} PROMPT TOK)`;
  } catch (err) {
    cursor.remove();
    nodes.answerBody.textContent = `ERROR: ${err instanceof Error ? err.message : String(err)}`;
  } finally {
    generating = false;
    btnSend.disabled = false;
    btnStop.disabled = true;
    modelSelect.disabled = false;
    btnThink.disabled = !(engine?.config.supportsThinking ?? false);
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

btnThink.addEventListener("click", () => {
  if (!engine?.config.supportsThinking) return;
  enableThinking = !enableThinking;
  btnThink.textContent = enableThinking ? "THINK: ON" : "THINK: OFF";
  btnThink.classList.toggle("primary", enableThinking);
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

// Expose debug handle for Playwright verification
(window as unknown as Record<string, unknown>).__tsv2Chat = {
  sendPrompt,
  loadModel,
  setThinking: (v: boolean) => {
    enableThinking = v;
    btnThink.textContent = v ? "THINK: ON" : "THINK: OFF";
  },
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
const initialModel: ModelId = initialParam === "qwen3moe" || initialParam === "qwen" ? "qwen3moe" : "granite";
void loadModel(initialModel);
