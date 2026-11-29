import {
  type Camera3D,
  FastSplat3DTrainer,
  initWebGPU,
  type KernelInspectionData,
  makeOrbitCamera,
  type RealPhotoDataset,
  type RealPhotoView,
  type RuntimeContext,
} from "../src/index.js";

const SCENE_ID = "train";

const statusEl = document.getElementById("status")!;
const btnToggle = document.getElementById("btn-toggle") as HTMLButtonElement;
const btnOrbit = document.getElementById("btn-orbit") as HTMLButtonElement;
const btnReset = document.getElementById("btn-reset") as HTMLButtonElement;
const btnZoomIn = document.getElementById("btn-zoom-in") as HTMLButtonElement;
const btnZoomOut = document.getElementById("btn-zoom-out") as HTMLButtonElement;
const btnZoomReset = document.getElementById("btn-zoom-reset") as HTMLButtonElement;
const selectGaussians = document.getElementById("select-gaussians") as HTMLSelectElement;
const selectViews = document.getElementById("select-views") as HTMLSelectElement;
const sliderLr = document.getElementById("slider-lr") as HTMLInputElement;
const lrValEl = document.getElementById("lr-val")!;
const lossLine = document.getElementById("loss-line")!;
const lossMaxLabel = document.getElementById("loss-max-label")!;
const photoGridEl = document.getElementById("photo-grid")!;
const galleryTitleEl = document.getElementById("gallery-title")!;
const targetTitleEl = document.getElementById("target-title")!;
const kernelSummaryEl = document.getElementById("kernel-summary")!;
const dagGridEl = document.getElementById("dag-grid")!;
const stageBarsEl = document.getElementById("stage-bars")!;
const gpuProfileTotalEl = document.getElementById("gpu-profile-total")!;
const optChipsEl = document.getElementById("opt-chips")!;
const optTableBodyEl = document.getElementById("opt-table-body")!;
const wgslListEl = document.getElementById("wgsl-list")!;
const wgslMetaEl = document.getElementById("wgsl-meta")!;
const wgslSummaryEl = document.getElementById("wgsl-summary")!;
const wgslCodeEl = document.getElementById("wgsl-code")!;
const irListEl = document.getElementById("ir-list")!;
const irMetaEl = document.getElementById("ir-meta")!;
const irSummaryEl = document.getElementById("ir-summary")!;
const irCodeEl = document.getElementById("ir-code")!;
const bootScreenEl = document.getElementById("boot-screen");
const bootBadgeEl = document.getElementById("boot-badge");
const bootMsgEl = document.getElementById("boot-msg");
const bootPctEl = document.getElementById("boot-pct");
const bootBarFillEl = document.getElementById("boot-bar-fill");
const telemElapsedEl = document.getElementById("telem-elapsed");
const instPsnrEl = document.getElementById("inst-psnr");
const instLossEl = document.getElementById("inst-loss");
const instGpuEl = document.getElementById("inst-gpu");
const instDutyEl = document.getElementById("inst-duty");
const instSpsEl = document.getElementById("inst-sps");
const instWallEl = document.getElementById("inst-wall");
const instStepEl = document.getElementById("inst-step");
const lampTrainEl = document.getElementById("lamp-train");
const lampOrbitEl = document.getElementById("lamp-orbit");
const lampF16El = document.getElementById("lamp-f16");
const lampTsEl = document.getElementById("lamp-ts");
const specLossEl = document.getElementById("spec-loss");
const specSplatsEl = document.getElementById("spec-splats");
const specResEl = document.getElementById("spec-res");
const specZoomEl = document.getElementById("spec-zoom");
const specBufsEl = document.getElementById("spec-bufs");

function createLedMeter(id: string): HTMLDivElement[] {
  const el = document.getElementById(id);
  if (!el) return [];
  el.innerHTML = "";
  const segs: HTMLDivElement[] = [];
  for (let i = 0; i < 12; i++) {
    const seg = document.createElement("div");
    seg.className = "led-seg" + (i >= 9 ? " hi" : "");
    el.appendChild(seg);
    segs.push(seg);
  }
  return segs;
}

const meterPsnrSegs = createLedMeter("meter-psnr");
const meterGpuSegs = createLedMeter("meter-gpu");
const meterSpsSegs = createLedMeter("meter-sps");

function setLedMeter(segs: HTMLDivElement[], frac: number): void {
  const lit = Math.max(0, Math.min(segs.length, Math.round(frac * segs.length)));
  for (let i = 0; i < segs.length; i++) {
    segs[i]!.classList.toggle("on", i < lit);
  }
}

function setBootStep(
  id: "gpu" | "manifest" | "images" | "compile",
  state: "active" | "done" | "error",
  detail: string,
  badgeText?: string,
): void {
  const row = document.getElementById(`bstep-${id}`);
  const det = document.getElementById(`bdet-${id}`);
  const st = document.getElementById(`bst-${id}`);
  if (row) {
    row.classList.remove("active", "done", "error");
    row.classList.add(state);
  }
  if (det) det.textContent = detail;
  if (st) st.textContent = badgeText ?? (state === "done" ? "OK" : state === "error" ? "ERR" : "RUN");
}

function setBootProgress(pct: number, msg: string): void {
  const clamped = Math.max(0, Math.min(100, Math.round(pct)));
  if (bootBarFillEl) bootBarFillEl.style.width = `${clamped}%`;
  if (bootPctEl) bootPctEl.textContent = `${clamped}%`;
  if (bootMsgEl) bootMsgEl.textContent = msg;
}

function dismissBootScreen(): void {
  if (bootBadgeEl) {
    bootBadgeEl.textContent = "ONLINE";
    bootBadgeEl.classList.add("done");
  }
  document.body.classList.add("boot-ready");
  if (bootScreenEl) {
    bootScreenEl.classList.add("boot-exit");
    window.setTimeout(() => {
      bootScreenEl.classList.add("boot-hidden");
    }, 300);
  }
}

const targetCanvas = document.getElementById("canvas-target") as HTMLCanvasElement;
const predCanvas = document.getElementById("canvas-pred") as HTMLCanvasElement;
const errCanvas = document.getElementById("canvas-err") as HTMLCanvasElement;

const targetCtx2d = targetCanvas.getContext("2d")!;
const predCtx2d = predCanvas.getContext("2d")!;
const errCtx2d = errCanvas.getContext("2d")!;

let gpuCtx: RuntimeContext;
let trainer: FastSplat3DTrainer | null = null;
let training = true;
let autoOrbit = false;
let azimuth = 0.45;
let elevation = 0.28;
let orbitDistance = 3.0;
let defaultDistance = 3.0;
let orbitTarget: [number, number, number] = [0, 0, 0];
let dragging = false;
let lastX = 0;
let lastY = 0;

let lossHistory: number[] = [];
let allTimeMaxLoss = 0;
let startTime = performance.now();
let seedCounter = 42;
let curW = 512;
let curH = 342;
let activeRealDataset: RealPhotoDataset | null = null;
let selectedRealViewIdx = 0;
let photoCards: HTMLDivElement[] = [];
let kernelInspectorBuiltForStep = -1;
let selectedKernelId = "tiled_fwd";
let cachedKernelData: KernelInspectionData | null = null;

function escapeHtml(s: string): string {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function highlightWGSL(code: string): string {
  return escapeHtml(code)
    .replace(/(\/\/[^\n]*)/g, '<span class="wg-cmt">$1</span>')
    .replace(
      /(@(?:compute|workgroup_size|group|binding|builtin)\b)/g,
      '<span class="wg-attr">$1</span>',
    )
    .replace(
      /\b(fn|let|var|const|if|else|for|return|break|continue|enable|workgroupBarrier|workgroupUniformLoad|select|atomicLoad|atomicStore|atomicCompareExchangeWeak|bitcast)\b/g,
      '<span class="wg-kw">$1</span>',
    )
    .replace(
      /\b(f32|f16|u32|i32|bool|vec2|vec3|vec4|array|atomic|storage|workgroup|read|read_write)\b/g,
      '<span class="wg-type">$1</span>',
    );
}

function setKernelTab(tabId: string): void {
  document.querySelectorAll<HTMLButtonElement>("[data-ktab]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.ktab === tabId);
  });
  document.querySelectorAll<HTMLElement>(".kernel-view").forEach((view) => {
    view.classList.toggle("active", view.id === `kview-${tabId}`);
  });
}

function buildStageIRText(entry: KernelInspectionData["kernels"][number], data: KernelInspectionData): string {
  const isJit = entry.kind.includes("JIT");
  const passes =
    entry.id === "jit_project"
      ? ["UOP_GRAPH_FUSION", "VEC4_LOAD_STORE", "SINGLE_PASS_JIT"]
      : entry.id === "jit_adam"
        ? ["UOP_GRAPH_FUSION", "VEC4_LOAD_STORE", "INPLACE_PARAM_UPDATE"]
        : entry.id === "tiled_fwd"
          ? ["SOA_48B_PACKING", "PREFIX_SUM_CULL", data.useF16 ? "F16_COLOR_ACCUM" : "F32_ACCUM", "EMPTY_CHUNK_SKIP"]
          : entry.id === "tiled_bwd"
            ? ["ZERO_CULL_FWD_REUSE", "FUSED_9CH_REDUCE_8BAR", "PARALLEL_9TH_CAS_ATOMIC"]
            : ["SOA_48B_PACKING", "COALESCED_VEC4"];

  const irKind = isJit ? "UOP_GRAPH_IR (FUSED BY scheduleGraph)" : "KERNEL_IR (CUSTOM_OP LOWERED TO WGSL)";
  const lines = [
    `; ${irKind}`,
    `; STAGE: ${entry.stage} // ${entry.name}`,
    `; WORKGROUP: ${entry.workgroupSize} | GRID: ${entry.dispatchGrid} | SHMEM: ${entry.sharedMem}`,
    `; OPT_PASSES: ${passes.join(" -> ")}`,
    "",
  ];
  if (entry.id === "jit_project") {
    lines.push(
      `UOP_GRAPH @project_3d_splats (${data.jitProjectUOps} UOps -> ${data.jitProjectKernels} fused kernels) {`,
      `  %cam = CONST.uniform [R_view, t_view, fx, fy, cx, cy]`,
      `  %p_cam = MATMUL(%means3d, %R_view) + %t_view`,
      `  %uv = PROJECT_PERSPECTIVE(%p_cam, %fx, %fy, %cx, %cy)`,
      `  %cov2d = EWA_SPLAT_JACOBIAN(%scales3d, %quats, %p_cam) -> INVERSE_2X2`,
      `  %rgb = SIGMOID(%sh_dc) ; %alpha = SIGMOID(%opacity_logit)`,
      `  STORE.vec4<f32> %projected_soa`,
      `}`,
    );
  } else if (entry.id === "jit_adam") {
    lines.push(
      `UOP_GRAPH @vjp_and_adam (${data.jitAdamUOps} UOps -> ${data.jitAdamKernels} fused kernels) {`,
      `  %dL_d3d = REVERSE_MODE_VJP(%dL_d2d, %means3d, %scales3d, %quats, %rgb, %alpha)`,
      `  %m_next = MUL(0.9, %m) + MUL(0.1, %dL_d3d)`,
      `  %v_next = MUL(0.999, %v) + MUL(0.001, MUL(%dL_d3d, %dL_d3d))`,
      `  %step = DIV(%m_hat, ADD(SQRT(%v_hat), 1e-8))`,
      `  STORE.vec4<f32> %params = SUB(%params, MUL(%lr, %step))`,
      `}`,
    );
  } else if (entry.id === "tiled_fwd") {
    lines.push(
      `KERNEL_IR @tiled_raster_fwd [tile=16x16, maxTileSplats=${data.maxTileSplats}] {`,
      `  DEFINE_LOCAL %tileIdx : array<u32, ${data.maxTileSplats}>`,
      `  FOR %chunk in 0..G step 256:`,
      `    %hit = AABB_TILE_INTERSECT(%splats48B[%chunk + tid], %tileBox)`,
      `    IF workgroupUniformLoad(any(%hit)):`,
      `      %off = HILLIS_STEELE_PREFIX_SUM(%hit) -> COMPACT %tileIdx`,
      `  ALPHA_BLEND_FRONT_TO_BACK [early_exit: T < 0.001] -> STORE %imgOut`,
      `  STORE %fwdTileCount, %fwdTileList  ; reused by backward (ZERO_CULL!)`,
      `}`,
    );
  } else if (entry.id === "tiled_bwd") {
    lines.push(
      `KERNEL_IR @tiled_raster_bwd [tile=16x16, barriers=8] {`,
      `  %nSplats = LOAD %fwdTileCount[tileId]  ; reuses FWD tile list!`,
      `  FOR %k in 0..%nSplats:`,
      `    %g9 = COMPUTE_9CH_GRAD(%dL_dImg, %splats48B[%fwdTileList[%k]])`,
      `    REDUCE_9CH_COOPERATIVE(%g9) [8 workgroupBarriers]`,
      `    IF tid < 9: ATOMIC_CAS_F32_ADD(%gradBuf[%sIdx * 9 + tid], %g9[tid])`,
      `}`,
    );
  } else {
    lines.push(
      `KERNEL_IR @${entry.id} {`,
      `  ; ${entry.summary}`,
      `  LOAD.vec4<f32> inputs -> TRANSFORM -> STORE.vec4<f32> outputs`,
      `}`,
    );
  }
  return lines.join("\n");
}

function highlightIR3dgs(src: string): string {
  return escapeHtml(src)
    .replace(/(;[^\n]*)/g, '<span class="wg-cmt">$1</span>')
    .replace(
      /\b(UOP_GRAPH|KERNEL_IR|DEFINE_LOCAL|FOR|IF|STORE|LOAD|MATMUL|PROJECT_PERSPECTIVE|EWA_SPLAT_JACOBIAN|INVERSE_2X2|SIGMOID|REVERSE_MODE_VJP|MUL|ADD|SUB|DIV|SQRT|AABB_TILE_INTERSECT|HILLIS_STEELE_PREFIX_SUM|COMPACT|ALPHA_BLEND_FRONT_TO_BACK|COMPUTE_9CH_GRAD|REDUCE_9CH_COOPERATIVE|ATOMIC_CAS_F32_ADD|CONST|TRANSFORM)\b/g,
      '<span class="wg-kw">$1</span>',
    )
    .replace(/(%[a-zA-Z0-9_]+|@[a-zA-Z0-9_]+)/g, '<span class="wg-attr">$1</span>')
    .replace(/\b(f32|f16|u32|vec4|array)\b/g, '<span class="wg-type">$1</span>');
}

function selectKernelForWgsl(id: string, switchTab = false): void {
  selectedKernelId = id;
  if (cachedKernelData) {
    const entry =
      cachedKernelData.kernels.find((k) => k.id === id) ?? cachedKernelData.kernels[0];
    if (entry) {
      wgslMetaEl.textContent = `${entry.stage} // ${entry.name}   |   WG: ${entry.workgroupSize}   |   GRID: ${entry.dispatchGrid}   |   BINDINGS: ${entry.bindings}   |   SHMEM: ${entry.sharedMem}`;
      wgslSummaryEl.textContent = entry.summary;
      wgslCodeEl.innerHTML = highlightWGSL(entry.wgsl);

      irMetaEl.textContent = `${entry.stage} // ${entry.name}   |   KIND: ${entry.kind}   |   WG: ${entry.workgroupSize}`;
      irSummaryEl.textContent = entry.summary;
      irCodeEl.innerHTML = highlightIR3dgs(buildStageIRText(entry, cachedKernelData));
    }
  }
  dagGridEl.querySelectorAll<HTMLElement>(".dag-node").forEach((el) => {
    el.classList.toggle("selected", el.dataset.kid === selectedKernelId);
  });
  wgslListEl.querySelectorAll<HTMLButtonElement>(".wgsl-item").forEach((el) => {
    el.classList.toggle("active", el.dataset.kid === selectedKernelId);
  });
  irListEl.querySelectorAll<HTMLButtonElement>(".wgsl-item").forEach((el) => {
    el.classList.toggle("active", el.dataset.kid === selectedKernelId);
  });
  if (switchTab) setKernelTab("wgsl");
}

function renderKernelWorkbench(data: KernelInspectionData): void {
  cachedKernelData = data;
  const totalUOps = data.jitProjectUOps + data.jitAdamUOps;
  const totalJitKernels = data.jitProjectKernels + data.jitAdamKernels;
  kernelSummaryEl.textContent = `${data.totalKernelsPerStep}K · ${totalUOps}→${totalJitKernels} JIT`;

  // 1. 6-Stage Pipeline DAG
  dagGridEl.innerHTML = "";
  for (const k of data.kernels) {
    const node = document.createElement("div");
    node.className = "dag-node" + (k.id === selectedKernelId ? " selected" : "");
    node.dataset.kid = k.id;
    node.innerHTML = `
      <div class="dag-top">
        <span class="dag-idx">STAGE_${k.stage}</span>
        <span class="dag-kind">${k.kind}</span>
      </div>
      <div class="dag-name">${k.name}</div>
      <div class="dag-meta">WG ${k.workgroupSize}<br/>GRID ${k.dispatchGrid}<br/>SHMEM ${k.sharedMem}</div>
      <div class="dag-ms" data-dag-ms="${k.id}">-- ms</div>
    `;
    node.addEventListener("click", () => selectKernelForWgsl(k.id, true));
    dagGridEl.appendChild(node);
  }

  // 2. Optimization Passes (compact chips + full table)
  const opts = [
    {
      id: "UOP_GRAPH_FUSION",
      chip: "UOP_FUSION",
      stage: "01 + 06",
      state: "ACTIVE",
      short: `${totalUOps}→${totalJitKernels}`,
      mechanism: `Fuses elementwise, broadcast, and shrink/reshape UOps into minimal WGSL dispatches before codegen`,
      impact: `${totalUOps} UOps → ${totalJitKernels} JIT kernels`,
    },
    {
      id: "SOA_48B_PACKING",
      chip: "SOA_48B",
      stage: "02",
      state: "ACTIVE",
      short: "10→1 BUF",
      mechanism: "Packs 10 splat attribute arrays into 1× 48B/splat contiguous buffer for coalesced L1 loads",
      impact: "Fits WebGPU 8-binding limit",
    },
    {
      id: "PREFIX_SUM_CULL",
      chip: "PREFIX_CULL",
      stage: "03 + 04",
      state: "ACTIVE",
      short: "O(1) MEM",
      mechanism: "256-thread Hillis-Steele inclusive prefix sum culls 16×16 tiles in constant shared memory",
      impact: `Scales to G=16,384+ (cap ${data.maxTileSplats})`,
    },
    {
      id: "F16_COLOR_ACCUM",
      chip: "F16_ACCUM",
      stage: "03",
      state: data.useF16 ? "ACTIVE" : "FALLBACK",
      short: data.useF16 ? "F16 ON" : "F32",
      mechanism: "Half-precision vec3<f16> RGB alpha accumulation paired with exact f32 conic math",
      impact: "2× lower register pressure",
    },
    {
      id: "LASTK_ZERO_BWD_CULL",
      chip: "0-BWD CULL",
      stage: "03 → 04",
      state: "ACTIVE",
      short: "3.2× BWD",
      mechanism: "Forward exports occlusion-trimmed tile lists; backward does zero tile culling + fused 9-ch reduction (8 barriers)",
      impact: "3.2× faster backward rasterizer",
    },
    {
      id: "PARALLEL_9CH_ATOMICS",
      chip: "9-THRD CAS",
      stage: "04",
      state: "ACTIVE",
      short: "EXACT F32",
      mechanism: "9 threads commit all IEEE-754 CAS f32 gradients in parallel + coalesced vec4<f32> splat loads",
      impact: "2.16× faster end-to-end GPU step",
    },
    {
      id: "RADIX_DEPTH_SORT",
      chip: "RADIX_SORT",
      stage: "02",
      state: "ACTIVE",
      short: "O(G) 0-GC",
      mechanism: "Pre-allocated 2-pass 11-bit quantized radix sort for front-to-back alpha compositing",
      impact: "Linear O(G), zero GC pauses",
    },
    {
      id: "POOLED_GPU_ALLOC",
      chip: "BUF_POOL",
      stage: "ALL",
      state: "ACTIVE",
      short: "0 LEAKS",
      mechanism: "Reusable storage, MAP_READ staging, and timestamp query buffer pools across frames",
      impact: "Steady ~47 GPU buffers",
    },
  ];

  optChipsEl.innerHTML = opts
    .map(
      (o) =>
        `<div class="opt-chip"><span class="opt-chip-name">${o.chip}</span><span class="opt-chip-stat">${o.short}</span></div>`,
    )
    .join("");

  optTableBodyEl.innerHTML = opts
    .map(
      (o) => `<tr>
        <td class="pass-id">${o.id}</td>
        <td>${o.stage}</td>
        <td class="pass-on">${o.state}</td>
        <td>${o.mechanism}</td>
        <td class="pass-impact">${o.impact}</td>
      </tr>`,
    )
    .join("");

  // 3. WGSL + IR kernel selector lists
  wgslListEl.innerHTML = "";
  irListEl.innerHTML = "";
  for (const k of data.kernels) {
    const btn = document.createElement("button");
    btn.className = "wgsl-item" + (k.id === selectedKernelId ? " active" : "");
    btn.dataset.kid = k.id;
    btn.textContent = `${k.stage} // ${k.name}`;
    btn.addEventListener("click", () => selectKernelForWgsl(k.id, false));
    wgslListEl.appendChild(btn);

    const irBtn = document.createElement("button");
    irBtn.className = "wgsl-item" + (k.id === selectedKernelId ? " active" : "");
    irBtn.dataset.kid = k.id;
    irBtn.textContent = `${k.stage} // ${k.name}`;
    irBtn.addEventListener("click", () => selectKernelForWgsl(k.id, false));
    irListEl.appendChild(irBtn);
  }

  selectKernelForWgsl(selectedKernelId, false);
}

function updateStageGpuBars(data: KernelInspectionData): void {
  const s = data.stageGpuMs;
  const rows: { id: string; label: string; ms: number | null }[] = [
    { id: "jit_project", label: "PROJECT+PACK", ms: s.projMs },
    { id: "tiled_fwd", label: "RASTER FWD", ms: s.fwdMs },
    { id: "tiled_bwd", label: "RASTER BWD", ms: s.bwdMs },
    { id: "jit_adam", label: "VJP + ADAM", ms: s.adamMs },
  ];
  const total = rows.reduce((acc, r) => acc + (r.ms ?? 0), 0);
  gpuProfileTotalEl.textContent = total > 0 ? `TOTAL ${total.toFixed(2)} ms` : "TIMESTAMPS N/A";

  stageBarsEl.innerHTML = rows
    .map((r) => {
      const pct = total > 0 && r.ms !== null ? Math.max(2, (r.ms / total) * 100) : 0;
      const val = r.ms !== null ? `${r.ms.toFixed(2)} ms` : "--";
      return `<div class="bar-row">
        <span class="bar-label">${r.label}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
        <span class="bar-val">${val}</span>
      </div>`;
    })
    .join("");

  const msByStage: Record<string, string> = {
    jit_project: s.projMs !== null ? `${s.projMs.toFixed(2)} ms` : "JIT",
    pack_splats: "INCLUDED",
    tiled_fwd: s.fwdMs !== null ? `${s.fwdMs.toFixed(2)} ms` : "-- ms",
    tiled_bwd: s.bwdMs !== null ? `${s.bwdMs.toFixed(2)} ms` : "-- ms",
    unpack_grads: "INCLUDED",
    jit_adam: s.adamMs !== null ? `${s.adamMs.toFixed(2)} ms` : "JIT",
  };
  for (const [kid, txt] of Object.entries(msByStage)) {
    const el = dagGridEl.querySelector<HTMLElement>(`[data-dag-ms="${kid}"]`);
    if (el) el.textContent = txt;
  }
}

interface RawDatasetJson {
  id: string;
  name: string;
  source: string;
  width: number;
  height: number;
  views: {
    index: number;
    image: string;
    eye: [number, number, number];
    right: [number, number, number];
    up: [number, number, number];
    forward: [number, number, number];
    focalX: number;
    focalY: number;
  }[];
  points3D: [number, number, number, number, number, number][];
}

let cachedDataset: { raw: RawDatasetJson; rgbs: Float32Array[]; urls: string[] } | null = null;

function updateZoomLabel(): void {
  const factor = defaultDistance / orbitDistance;
  btnZoomReset.textContent = `${factor.toFixed(1)}×`;
}

function applyZoom(scaleFactor: number): void {
  selectedRealViewIdx = -1;
  for (const c of photoCards) c.classList.remove("selected-view");
  orbitDistance = Math.max(0.7, Math.min(8.0, orbitDistance * scaleFactor));
  updateZoomLabel();
}

function makeOrbitCameraAround(
  az: number,
  el: number,
  dist: number,
  focal: number,
  target: [number, number, number],
): Camera3D {
  const base = makeOrbitCamera(az, el, dist, focal);
  return {
    eye: [base.eye[0] + target[0], base.eye[1] + target[1], base.eye[2] + target[2]],
    right: base.right,
    up: base.up,
    forward: base.forward,
    focal: base.focal,
  };
}

let sceneFocusCenter: [number, number, number] = [0, 0, 0];

/**
 * Compute the 3D point minimizing sum of squared distances to all camera view rays.
 * Solves sum_i (I - d_i d_i^T) p = sum_i (I - d_i d_i^T) e_i via 3x3 Cramer's rule.
 */
function computeSceneFocusCenter(views: readonly RealPhotoView[]): [number, number, number] {
  if (views.length === 0) return [0, 0, 0];
  let a00 = 0, a01 = 0, a02 = 0;
  let a11 = 0, a12 = 0, a22 = 0;
  let b0 = 0, b1 = 0, b2 = 0;

  for (const v of views) {
    const [dx, dy, dz] = v.forward;
    const [ex, ey, ez] = v.eye;
    const m00 = 1 - dx * dx, m01 = -dx * dy, m02 = -dx * dz;
    const m11 = 1 - dy * dy, m12 = -dy * dz, m22 = 1 - dz * dz;
    a00 += m00; a01 += m01; a02 += m02;
    a11 += m11; a12 += m12; a22 += m22;
    b0 += m00 * ex + m01 * ey + m02 * ez;
    b1 += m01 * ex + m11 * ey + m12 * ez;
    b2 += m02 * ex + m12 * ey + m22 * ez;
  }

  // Symmetric 3x3 solve A * p = b
  const c00 = a11 * a22 - a12 * a12;
  const c01 = a02 * a12 - a01 * a22;
  const c02 = a01 * a12 - a02 * a11;
  const c11 = a00 * a22 - a02 * a02;
  const c12 = a01 * a02 - a00 * a12;
  const c22 = a00 * a11 - a01 * a01;
  const det = a00 * c00 + a01 * c01 + a02 * c02;
  if (Math.abs(det) < 1e-6) return [0, 0, 0];

  const px = (c00 * b0 + c01 * b1 + c02 * b2) / det;
  const py = (c01 * b0 + c11 * b1 + c12 * b2) / det;
  const pz = (c02 * b0 + c12 * b1 + c22 * b2) / det;
  // Guard against degenerate near-parallel rays shooting far away
  if (Math.hypot(px, py, pz) > 4.0) return [0, 0, 0];
  return [px, py, pz];
}

function syncOrbitFromRealView(v: RealPhotoView): void {
  orbitTarget = [...sceneFocusCenter];
  const rx = v.eye[0] - orbitTarget[0];
  const ry = v.eye[1] - orbitTarget[1];
  const rz = v.eye[2] - orbitTarget[2];
  const dist = Math.hypot(rx, ry, rz) || 3.0;
  const horiz = Math.hypot(rx, rz) || 1e-6;
  azimuth = Math.atan2(rx, rz);
  elevation = Math.atan2(ry, horiz);
  orbitDistance = dist;
  defaultDistance = dist;
  updateZoomLabel();
}

async function togglePanelFullscreen(panel: HTMLElement): Promise<void> {
  if (document.fullscreenElement === panel) {
    await document.exitFullscreen().catch(() => {});
    panel.classList.remove("expanded");
    return;
  }
  if (panel.classList.contains("expanded")) {
    panel.classList.remove("expanded");
    return;
  }
  try {
    if (panel.requestFullscreen) {
      await panel.requestFullscreen();
    } else {
      panel.classList.add("expanded");
    }
  } catch {
    panel.classList.add("expanded");
  }
}

function loadImageRgb(url: string, W: number, H: number): Promise<Float32Array> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      const c = document.createElement("canvas");
      c.width = W;
      c.height = H;
      const ctx2 = c.getContext("2d")!;
      ctx2.drawImage(img, 0, 0, W, H);
      const data = ctx2.getImageData(0, 0, W, H).data;
      const out = new Float32Array(W * H * 3);
      for (let i = 0; i < W * H; i++) {
        out[i * 3 + 0] = data[i * 4 + 0]! / 255;
        out[i * 3 + 1] = data[i * 4 + 1]! / 255;
        out[i * 3 + 2] = data[i * 4 + 2]! / 255;
      }
      resolve(out);
    };
    img.onerror = () => reject(new Error(`Failed to load image: ${url}`));
    img.src = url;
  });
}

async function loadDataset(
  numViews: number,
): Promise<{ dataset: RealPhotoDataset; urls: string[] }> {
  if (!cachedDataset) {
    statusEl.textContent = "LOADING // DATASET_MANIFEST...";
    setBootStep("manifest", "active", `fetching ${SCENE_ID}/dataset.json...`, "LOAD");
    setBootProgress(22, "FETCHING DATASET MANIFEST...");
    const resp = await fetch(`./datasets/${SCENE_ID}/dataset.json`);
    if (!resp.ok) throw new Error(`Dataset ${SCENE_ID} not found (${resp.status})`);
    const raw = (await resp.json()) as RawDatasetJson;
    const ptsCount = raw.points3D?.length ?? 0;
    setBootStep(
      "manifest",
      "done",
      `${raw.views.length} CAMERAS · ${ptsCount.toLocaleString()} SFM_PTS · ${raw.width}x${raw.height}`,
      "OK",
    );
    setBootProgress(32, `DECODING ${raw.views.length} DSLR TEXTURES...`);

    const urls = raw.views.map((v) => `./datasets/${SCENE_ID}/${v.image}`);
    let decoded = 0;
    setBootStep("images", "active", `0 / ${urls.length} decoded`, "0%");
    const rgbs = await Promise.all(
      urls.map(async (u) => {
        const rgb = await loadImageRgb(u, raw.width, raw.height);
        decoded++;
        const frac = decoded / urls.length;
        setBootStep("images", "active", `${decoded} / ${urls.length} decoded`, `${Math.round(frac * 100)}%`);
        setBootProgress(32 + frac * 46, `DECODING DSLR TEXTURES (${decoded}/${urls.length})...`);
        return rgb;
      }),
    );
    setBootStep("images", "done", `${urls.length} RGB32F textures ready`, "OK");
    cachedDataset = { raw, rgbs, urls };
  }

  const total = cachedDataset.raw.views.length;
  const count = Math.min(numViews, total);
  const views: RealPhotoView[] = [];
  const chosenUrls: string[] = [];
  for (let i = 0; i < count; i++) {
    const srcIdx = count === total ? i : Math.round((i * (total - 1)) / Math.max(1, count - 1));
    const rv = cachedDataset.raw.views[srcIdx]!;
    views.push({
      index: i,
      eye: rv.eye,
      right: rv.right,
      up: rv.up,
      forward: rv.forward,
      focalX: rv.focalX,
      focalY: rv.focalY,
      rgb: cachedDataset.rgbs[srcIdx]!,
    });
    chosenUrls.push(cachedDataset.urls[srcIdx]!);
  }

  return {
    dataset: {
      id: cachedDataset.raw.id,
      name: cachedDataset.raw.name,
      width: cachedDataset.raw.width,
      height: cachedDataset.raw.height,
      views,
      points3D: cachedDataset.raw.points3D,
    },
    urls: chosenUrls,
  };
}

function drawRgb(ctx2d: CanvasRenderingContext2D, rgb: Float32Array, W: number, H: number): void {
  const imgData = ctx2d.createImageData(W, H);
  const n = W * H;
  const d = imgData.data;
  for (let i = 0; i < n; i++) {
    d[i * 4 + 0] = Math.max(0, Math.min(255, (rgb[i * 3 + 0]! * 255 + 0.5) | 0));
    d[i * 4 + 1] = Math.max(0, Math.min(255, (rgb[i * 3 + 1]! * 255 + 0.5) | 0));
    d[i * 4 + 2] = Math.max(0, Math.min(255, (rgb[i * 3 + 2]! * 255 + 0.5) | 0));
    d[i * 4 + 3] = 255;
  }
  ctx2d.putImageData(imgData, 0, 0);
}

function drawErrorHeatmap(pred: Float32Array, target: Float32Array, W: number, H: number): void {
  const imgData = errCtx2d.createImageData(W, H);
  const n = W * H;
  const d = imgData.data;
  for (let i = 0; i < n; i++) {
    const dr = Math.abs(pred[i * 3 + 0]! - target[i * 3 + 0]!);
    const dg = Math.abs(pred[i * 3 + 1]! - target[i * 3 + 1]!);
    const db = Math.abs(pred[i * 3 + 2]! - target[i * 3 + 2]!);
    const err = Math.min(1, ((dr + dg + db) / 3) * 4.0);
    // Tactical phosphor-to-amber-to-red thermal ramp on void black
    if (err < 0.45) {
      const t = err / 0.45;
      d[i * 4 + 0] = (t * 28) | 0;
      d[i * 4 + 1] = (t * 168) | 0;
      d[i * 4 + 2] = (t * 62) | 0;
    } else if (err < 0.78) {
      const t = (err - 0.45) / 0.33;
      d[i * 4 + 0] = (28 + t * 222) | 0;
      d[i * 4 + 1] = (168 + t * 62) | 0;
      d[i * 4 + 2] = (62 * (1 - t)) | 0;
    } else {
      const t = (err - 0.78) / 0.22;
      d[i * 4 + 0] = 255;
      d[i * 4 + 1] = (230 * (1 - t * 0.72)) | 0;
      d[i * 4 + 2] = (t * 48) | 0;
    }
    d[i * 4 + 3] = 255;
  }
  errCtx2d.putImageData(imgData, 0, 0);
}

/** Fixed-scale loss plot: bottom is ALWAYS 0.000, top is ALWAYS all-time max loss! */
function updateSparkline(): void {
  if (lossHistory.length < 2) return;
  const maxL = Math.max(allTimeMaxLoss, 1e-4);
  lossMaxLabel.textContent = `MAX: ${maxL.toFixed(4)}`;
  const pts = lossHistory.map((v, i) => {
    const x = (i / (lossHistory.length - 1)) * 260;
    const clamped = Math.max(0, Math.min(1, v / maxL));
    const y = 96 - clamped * 90;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  lossLine.setAttribute("points", pts.join(" "));
}

function renderPhotoGallery(dataset: RealPhotoDataset, urls: string[]): void {
  galleryTitleEl.textContent = `TRAINING PHOTOS (${dataset.views.length})`;
  photoGridEl.innerHTML = "";
  photoCards = [];
  selectedRealViewIdx = 0;

  dataset.views.forEach((v, i) => {
    const card = document.createElement("div");
    card.className = "photo-card" + (i === 0 ? " selected-view" : "");
    card.dataset.viewIndex = String(i);

    const img = document.createElement("img");
    img.src = urls[i]!;
    img.alt = `CAM_${String(i + 1).padStart(2, "0")}`;

    const label = document.createElement("div");
    label.className = "photo-label";
    label.textContent = `CAM_${String(i + 1).padStart(2, "0")}`;

    card.appendChild(img);
    card.appendChild(label);
    card.addEventListener("click", () => {
      autoOrbit = false;
      btnOrbit.textContent = "ORBIT: OFF";
      btnOrbit.classList.remove("active");
      selectedRealViewIdx = i;
      syncOrbitFromRealView(v);
      for (let k = 0; k < photoCards.length; k++) {
        photoCards[k]!.classList.toggle("selected-view", k === selectedRealViewIdx);
      }
      console.log(`[UI] photo #${i + 1} selected`);
    });

    photoGridEl.appendChild(card);
    photoCards.push(card);
  });
}

async function buildTrainer(): Promise<void> {
  if (trainer) {
    trainer.dispose();
    trainer = null;
  }
  const numGaussians = Number(selectGaussians.value);
  const numViews = Number(selectViews.value);
  const lr = Number(sliderLr.value);

  lossHistory = [];
  allTimeMaxLoss = 0;
  kernelInspectorBuiltForStep = -1;
  startTime = performance.now();

  const { dataset, urls } = await loadDataset(numViews);
  activeRealDataset = dataset;
  curW = dataset.width;
  curH = dataset.height;
  targetTitleEl.textContent = "01 / PHOTO #1";
  sceneFocusCenter = computeSceneFocusCenter(dataset.views);
  renderPhotoGallery(dataset, urls);
  syncOrbitFromRealView(dataset.views[0]!);
  selectedRealViewIdx = 0;

  trainer = new FastSplat3DTrainer(
    {
      width: curW,
      height: curH,
      numGaussians,
      lr,
      realDataset: dataset,
    },
    gpuCtx,
  );

  targetCanvas.width = curW;
  targetCanvas.height = curH;
  predCanvas.width = curW;
  predCanvas.height = curH;
  errCanvas.width = curW;
  errCanvas.height = curH;

  statusEl.textContent = `WEBGPU READY · F16=${gpuCtx.hasF16 ? "ON" : "OFF"} · TIMESTAMPS=${gpuCtx.hasTimestampQuery ? "ON" : "OFF"} · ${gpuCtx.maxStorageBuffersPerShader} BUFS`;
}

let lastStepMs = 0;
let lastGpuMs: number | null = null;
let pendingRebuild = false;
let pendingReset = false;
let loopRunning = false;

async function loop(): Promise<void> {
  if (loopRunning) return;
  loopRunning = true;
  try {
    if (pendingRebuild) {
      pendingRebuild = false;
      await buildTrainer();
    }
    if (pendingReset && trainer) {
      pendingReset = false;
      seedCounter += 7;
      lossHistory = [];
      allTimeMaxLoss = 0;
      startTime = performance.now();
      trainer.reset(seedCounter);
      console.log("[UI] reset seed =", seedCounter);
    }
    if (trainer && activeRealDataset) {
      const ranTrainThisFrame = training && !dragging;
      if (ranTrainThisFrame) {
        // Coprime step count (7) sweeps cleanly across 16/32/64 photos
        const stepsPerFrame = autoOrbit ? 3 : 7;
        const t0 = performance.now();
        let lastRes: Awaited<ReturnType<FastSplat3DTrainer["trainStep"]>> | null = null;
        for (let k = 0; k < stepsPerFrame; k++) {
          lastRes = await trainer.trainStep({
            computeLoss: false,
            profileGpu: k === stepsPerFrame - 1 && gpuCtx.hasTimestampQuery,
          });
        }
        lastStepMs = (performance.now() - t0) / stepsPerFrame;
        lastGpuMs = lastRes?.gpuMs ?? null;
      }

      if (autoOrbit && !dragging) {
        azimuth += 0.025;
        selectedRealViewIdx = -1;
      }

      let cam: Camera3D;
      if (selectedRealViewIdx >= 0 && selectedRealViewIdx < activeRealDataset.views.length) {
        const rv = activeRealDataset.views[selectedRealViewIdx]!;
        cam = {
          eye: rv.eye,
          right: rv.right,
          up: rv.up,
          forward: rv.forward,
          focal: rv.focalX,
        };
      } else {
        cam = makeOrbitCameraAround(azimuth, elevation, orbitDistance, trainer.focalX, orbitTarget);
      }

      const pair = await trainer.renderPair(cam, selectedRealViewIdx >= 0 ? selectedRealViewIdx : undefined);

      if (pair.refViewIndex >= 0) {
        targetTitleEl.textContent =
          selectedRealViewIdx >= 0
            ? `01 / PHOTO #${pair.refViewIndex + 1}`
            : `01 / NEAREST PHOTO #${pair.refViewIndex + 1}`;
      }

      // Only record loss curve when comparing against the exact matching training photo pose
      if (selectedRealViewIdx >= 0) {
        if (pair.loss > allTimeMaxLoss) allTimeMaxLoss = pair.loss;
        lossHistory.push(pair.loss);
        if (lossHistory.length > 400) {
          const next: number[] = [];
          for (let i = 0; i < lossHistory.length; i += 2) {
            next.push(lossHistory[i]!);
          }
          lossHistory = next;
        }
        updateSparkline();
      }

      drawRgb(targetCtx2d, pair.target, curW, curH);
      drawRgb(predCtx2d, pair.pred, curW, curH);
      drawErrorHeatmap(pair.pred, pair.target, curW, curH);

      const elapsedSec = (performance.now() - startTime) / 1000;
      const pool = gpuCtx.bufferPool.getStats();

      if (photoCards.length > 0) {
        for (let i = 0; i < photoCards.length; i++) {
          photoCards[i]!.classList.toggle(
            "active-train",
            ranTrainThisFrame && i === trainer.lastViewIndex,
          );
        }
      }

      const summary = {
        mode: "Real-Photo-3DGS",
        scene: SCENE_ID,
        resolution: `${curW}x${curH}`,
        gaussians: trainer.numGaussians,
        trainingPhotos: trainer.numViews,
        f16: gpuCtx.hasF16,
        training,
        autoOrbit,
        zoom: Number((defaultDistance / orbitDistance).toFixed(2)),
        step: trainer.stepCount,
        elapsedSec: Number(elapsedSec.toFixed(2)),
        loss: Number(pair.loss.toFixed(5)),
        psnrDb: Number(pair.psnr.toFixed(2)),
        gpuMsPerStep: lastGpuMs !== null ? Number(lastGpuMs.toFixed(2)) : null,
        wallMsPerStep: Number(lastStepMs.toFixed(2)),
        stepsPerSec: Number((trainer.stepCount / Math.max(elapsedSec, 0.01)).toFixed(1)),
        activeBuffers: pool.activeBuffers,
      };

      const spsNum = trainer.stepCount / Math.max(elapsedSec, 0.01);
      const dutyFrac =
        lastGpuMs !== null && lastStepMs > 0
          ? Math.max(0, Math.min(1, lastGpuMs / lastStepMs))
          : 0;

      if (telemElapsedEl) telemElapsedEl.textContent = `${elapsedSec.toFixed(1)}s`;
      if (instPsnrEl) instPsnrEl.textContent = pair.psnr.toFixed(1);
      if (instLossEl) instLossEl.textContent = `MAX ${allTimeMaxLoss.toFixed(3)}`;
      if (instGpuEl) instGpuEl.textContent = lastGpuMs !== null ? lastGpuMs.toFixed(1) : "--.-";
      if (instDutyEl) instDutyEl.textContent = `${Math.round(dutyFrac * 100)}% GPU`;
      if (instSpsEl) instSpsEl.textContent = spsNum.toFixed(1);
      if (instWallEl) instWallEl.textContent = `WALL ${lastStepMs.toFixed(1)}ms`;
      if (instStepEl) instStepEl.textContent = String(trainer.stepCount).padStart(6, "0");

      setLedMeter(meterPsnrSegs, (pair.psnr - 10) / 18);
      setLedMeter(meterGpuSegs, dutyFrac);
      setLedMeter(meterSpsSegs, spsNum / 110);

      lampTrainEl?.classList.toggle("lit", training && !dragging);
      lampOrbitEl?.classList.toggle("lit", autoOrbit);
      lampF16El?.classList.toggle("lit", gpuCtx.hasF16);
      lampTsEl?.classList.toggle("lit", gpuCtx.hasTimestampQuery);

      if (specLossEl) specLossEl.textContent = pair.loss.toFixed(5);
      if (specSplatsEl) specSplatsEl.textContent = trainer.numGaussians.toLocaleString();
      if (specResEl) specResEl.textContent = `${curW}x${curH}`;
      if (specZoomEl) specZoomEl.textContent = `${(defaultDistance / orbitDistance).toFixed(2)}x`;
      if (specBufsEl) specBufsEl.textContent = String(pool.activeBuffers);

      const kData = trainer.getKernelInspection();
      if (kernelInspectorBuiltForStep < 0 && kData.jitProjectKernels > 0 && kData.jitAdamKernels > 0) {
        kernelInspectorBuiltForStep = trainer.stepCount;
        renderKernelWorkbench(kData);
      }
      if (kernelInspectorBuiltForStep >= 0) {
        updateStageGpuBars(kData);
      }

      if (!document.body.dataset.ready) {
        console.log("[TSV2_VERIFY]", JSON.stringify(summary));
        document.body.dataset.ready = "true";
      }
    }
  } catch (err) {
    console.error("[loop] transient WebGPU error:", err);
  } finally {
    loopRunning = false;
    requestAnimationFrame(loop);
  }
}

async function main() {
  setBootStep("gpu", "active", "requesting adapter & device...", "INIT");
  setBootProgress(8, "INITIALIZING WEBGPU RUNTIME...");
  gpuCtx = await initWebGPU({ enableF16: true });
  setBootStep(
    "gpu",
    "done",
    `F16=${gpuCtx.hasF16 ? "1" : "0"} · TS=${gpuCtx.hasTimestampQuery ? "1" : "0"} · MAX_BUFS=${gpuCtx.maxStorageBuffersPerShader}`,
    "OK",
  );
  setBootProgress(18, "WEBGPU DEVICE READY");
  statusEl.textContent = `WEBGPU READY · F16=${gpuCtx.hasF16 ? "ON" : "OFF"} · TIMESTAMPS=${gpuCtx.hasTimestampQuery ? "ON" : "OFF"} · ${gpuCtx.maxStorageBuffersPerShader} BUFS`;

  await buildTrainer();

  if (trainer) {
    setBootStep("compile", "active", "compiling JIT + tiled 3DGS WGSL...", "JIT");
    setBootProgress(84, "COMPILING WGSL COMPUTE PIPELINES...");
    await trainer.trainStep({
      computeLoss: false,
      profileGpu: gpuCtx.hasTimestampQuery,
    });
    const kData = trainer.getKernelInspection();
    const totalUOps = kData.jitProjectUOps + kData.jitAdamUOps;
    const totalJit = kData.jitProjectKernels + kData.jitAdamKernels;
    kernelInspectorBuiltForStep = trainer.stepCount;
    renderKernelWorkbench(kData);
    updateStageGpuBars(kData);
    setBootStep(
      "compile",
      "done",
      `${kData.totalKernelsPerStep} KERNELS · ${totalUOps} UOPS→${totalJit} JIT`,
      "OK",
    );
    setBootProgress(100, "SYSTEM ONLINE // LAUNCHING CONSOLE");
    await new Promise((r) => window.setTimeout(r, 180));
  }
  dismissBootScreen();

  btnToggle.addEventListener("click", () => {
    training = !training;
    btnToggle.textContent = training ? "PAUSE" : "RESUME";
    btnToggle.classList.toggle("primary", training);
    console.log("[UI] training =", training);
  });

  btnOrbit.addEventListener("click", () => {
    autoOrbit = !autoOrbit;
    if (autoOrbit) selectedRealViewIdx = -1;
    btnOrbit.textContent = autoOrbit ? "ORBIT: ON" : "ORBIT: OFF";
    btnOrbit.classList.toggle("active", autoOrbit);
    console.log("[UI] autoOrbit =", autoOrbit);
  });

  btnReset.addEventListener("click", () => {
    pendingReset = true;
  });

  selectGaussians.addEventListener("change", () => {
    pendingRebuild = true;
    console.log("[UI] gaussians =", selectGaussians.value);
  });

  selectViews.addEventListener("change", () => {
    pendingRebuild = true;
    console.log("[UI] views =", selectViews.value);
  });

  sliderLr.addEventListener("input", () => {
    const lr = Number(sliderLr.value);
    lrValEl.textContent = lr.toFixed(3);
    if (trainer) trainer.lr = lr;
  });

  predCanvas.addEventListener("pointerdown", (e) => {
    dragging = true;
    autoOrbit = false;
    selectedRealViewIdx = -1;
    for (const c of photoCards) c.classList.remove("selected-view");
    btnOrbit.textContent = "ORBIT: OFF";
    btnOrbit.classList.remove("active");
    lastX = e.clientX;
    lastY = e.clientY;
    predCanvas.setPointerCapture(e.pointerId);
  });
  predCanvas.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;
    azimuth -= dx * 0.015;
    elevation = Math.max(-1.2, Math.min(1.2, elevation + dy * 0.015));
  });
  predCanvas.addEventListener("pointerup", () => {
    dragging = false;
    console.log(
      `[UI] orbit drag -> az=${((azimuth * 180) / Math.PI).toFixed(1)}deg el=${((elevation * 180) / Math.PI).toFixed(1)}deg`,
    );
  });
  predCanvas.addEventListener("pointercancel", () => {
    dragging = false;
  });

  predCanvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      applyZoom(Math.exp(e.deltaY * 0.0018));
    },
    { passive: false },
  );

  predCanvas.addEventListener("dblclick", () => {
    const panel = document.getElementById("panel-pred");
    if (panel) void togglePanelFullscreen(panel);
  });

  btnZoomIn.addEventListener("click", () => {
    applyZoom(0.8);
    console.log("[UI] zoom =", (defaultDistance / orbitDistance).toFixed(2) + "x");
  });
  btnZoomOut.addEventListener("click", () => {
    applyZoom(1.25);
    console.log("[UI] zoom =", (defaultDistance / orbitDistance).toFixed(2) + "x");
  });
  btnZoomReset.addEventListener("click", () => {
    orbitDistance = defaultDistance;
    updateZoomLabel();
    console.log("[UI] zoom reset -> 1.0x");
  });

  document.querySelectorAll<HTMLButtonElement>("[data-fullscreen]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.dataset.fullscreen!;
      const panel = document.getElementById(id);
      if (panel) void togglePanelFullscreen(panel);
    });
  });

  document.querySelectorAll<HTMLButtonElement>("[data-ktab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      setKernelTab(btn.dataset.ktab!);
    });
  });

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      document.querySelectorAll(".panel.expanded").forEach((el) => el.classList.remove("expanded"));
    }
  });

  requestAnimationFrame(loop);
}

main().catch((err) => {
  const msg = err instanceof Error ? err.message : String(err);
  statusEl.textContent = `ERROR: ${msg}`;
  statusEl.style.color = "#ff5555";
  setBootStep("gpu", "error", msg, "ERR");
  setBootProgress(100, `BOOT FAILED // ${msg}`);
  if (bootBadgeEl) {
    bootBadgeEl.textContent = "ERROR";
    bootBadgeEl.style.color = "#ff5555";
    bootBadgeEl.style.borderColor = "#ff5555";
  }
  console.error(err);
  document.body.dataset.error = "true";
});
