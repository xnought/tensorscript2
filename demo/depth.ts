import { dismissBootScreen, setBootProgress, setBootStep, showBootScreen } from "./boot.js";
import { highlightWGSL } from "./wgsl.js";
import { initWebGPU } from "../src/runtime/device.js";
import { createDepth, type DepthEngine, type Mode } from "../src/depth/engine.js";
import { createView } from "./depth-view.js";

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const button = (id: string) => $<HTMLButtonElement>(id);
const video = $<HTMLVideoElement>("video"),
  mode = $<HTMLSelectElement>("mode"),
  cloud = $<HTMLCanvasElement>("cloud");
const canvases = ["rgb", "depth", "cloud"].map((id) => $<HTMLCanvasElement>(id));
function status(s: string) {
  $("status").textContent = s;
  const notice = $("notice");
  notice.hidden = !s.startsWith("SOURCE UNAVAILABLE") && !s.startsWith("WAITING");
  notice.textContent = notice.hidden ? "" : s;
}
let building = true;
const params = new URLSearchParams(location.search);
const compiler = { vanilla: params.get("vanilla") === "1", autotune: params.get("beam") === "1" };
const MODEL =
  "https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/resolve/5426e4f0f36572d16453bbda7a8389317b1bef99/model.safetensors";
async function download() {
  setBootStep(1, "active", "STREAM");
  setBootProgress(6, "OPENING MODEL CHECKPOINT...");
  const r = await fetch(params.has("local") ? "/models/depth/model.safetensors" : MODEL);
  if (!r.ok || !r.body) throw Error("Model download failed: " + r.status);
  const bytes = new Uint8Array(99173660),
    reader = r.body.getReader();
  let offset = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    bytes.set(value, offset);
    offset += value.length;
    const fraction = offset / bytes.length;
    setBootProgress(6 + fraction * 74, `STREAMING WEIGHTS · ${(offset / 1e6).toFixed(1)} / ${(bytes.length / 1e6).toFixed(1)} MB`);
  }
  if (offset !== bytes.length) throw Error("Incomplete checkpoint. Reload to retry.");
  setBootStep(1, "done", `${(bytes.length / 1e6).toFixed(1)} MB`);
  return bytes;
}
let shutdown = () => {};
function fatal(e: unknown) {
  shutdown();
  console.error(e);
  document.body.dataset.error = "true";
  showBootScreen();
  const active = document.querySelector(".boot-step.active");
  setBootStep(active ? Number(active.id.split("-")[1]) : 3, "error", "FAIL");
  $("boot-msg").textContent = String(e);
}
async function boot() {
  const ctx = await initWebGPU();
  const { device } = ctx;
  device.onuncapturederror = (e) => fatal(e.error.message);
  void device.lost.then((info) => {
    if (info.reason !== "destroyed") fatal("GPU lost. Reload to restart. " + info.message);
  });
  const features = [ctx.hasSubgroups && "SG", ctx.hasTimestampQuery && "TS"].filter(Boolean);
  setBootStep(0, "done", features.join("+") || "READY");
  const bytes = await download();
  const sample = new Image();
  sample.src = "./datasets/train/img_00.jpg";
  await sample.decode();
  let engine: DepthEngine, view: ReturnType<typeof createView>;
  let source: HTMLImageElement | HTMLVideoElement = sample;
  let stream: MediaStream | null = null,
    url = "",
    frozen = false,
    busy = false,
    changing = false,
    hasFrame = false;
  let frames = 0,
    windowFrames = 0,
    windowTime = 0,
    fps = 0,
    cb = 0;
  const kernel = $<HTMLSelectElement>("kernel");
  function showShader() {
    const code = $("wgsl");
    code.innerHTML = highlightWGSL(engine.steps[kernel.selectedIndex]!.wgsl);
    code.scrollTop = code.scrollLeft = 0;
  }
  kernel.onchange = showShader;
  let closed = false,
    pending = false,
    redrawId = 0,
    refreshPanels = false;
  function redraw(panels = false) {
    refreshPanels ||= panels;
    if (redrawId || changing || closed) return;
    redrawId = requestAnimationFrame(() => {
      redrawId = 0;
      if (!hasFrame || changing || closed) return;
      if (busy) {
        redraw();
        return;
      }
      view.draw(false, refreshPanels);
      refreshPanels = false;
    });
  }
  function configure() {
    const c = view.camera;
    c.gray = $<HTMLSelectElement>("palette").selectedIndex === 1;
    c.tint = button("color").getAttribute("aria-pressed") === "true";
    c.gain = $<HTMLInputElement>("gain").valueAsNumber;
    c.radius = $<HTMLInputElement>("radius").valueAsNumber;
    $("ramp").style.background = c.gray ? "linear-gradient(to right,black,white)" : "";
    redraw(true);
  }
  async function build() {
    building = true;
    showBootScreen();
    setBootStep(2, "active", compiler.autotune ? "TUNE" : "BUILD");
    setBootStep(3, "wait", "WAIT");
    setBootProgress(82, compiler.autotune ? "BENCHMARKING KERNELS ON THIS GPU..." : "COMPILING WEBGPU KERNELS...");
    if (view) {
      await device.queue.onSubmittedWorkDone();
      view.dispose();
      engine.dispose();
      ctx.executor.clearCache();
    }
    device.pushErrorScope("validation");
    engine = await createDepth(ctx, bytes, mode.value as Mode, false, compiler);
    view = createView(device, engine, canvases);
    const err = await device.popErrorScope();
    if (err) throw Error(err.message);
    configure();
    const { width, height, steps } = engine;
    for (const canvas of canvases.slice(0, 2)) canvas.style.aspectRatio = width + "/" + height;
    $("count").textContent = (width * height).toLocaleString("en-US") + " POINTS";
    $("mem").textContent = (ctx.bufferPool.getStats().activeBytes / 2 ** 20).toFixed(1) + " MiB";
    $("dispatch").textContent = String(steps.length);
    $("flags").textContent = ctx.hasSubgroups ? "SUBGROUPS ON" : "PORTABLE";
    $("compiler").textContent =
      `${engine.generated} GENERIC · ${steps.length - engine.generated} SPECIALIZED · AUTOTUNE ${compiler.autotune ? "ON" : "OFF"}`;
    kernel.replaceChildren(
      ...steps.map(
        (s, i) =>
          new Option(i + 1 + " · " + s.label + " · " + engine.origins[i] + " · " + s.workgroups.join(" × ")),
      ),
    );
    showShader();
    setBootStep(2, "done", `${steps.length} DISPATCHES`);
    setBootStep(3, "active", "WARMUP");
    setBootProgress(94, `RUNNING FIRST PREDICTION · ${width} × ${height}`);
    // Pay cold shader costs behind the loading screen, including the render pipelines.
    view.feed(source, !!stream, false);
    await engine.run();
    view.draw(true);
    await device.queue.onSubmittedWorkDone();
  }
  function profile(times?: number[]) {
    if (!times) {
      $("total").textContent = "TIMESTAMPS UNAVAILABLE";
      return;
    }
    const sums = new Map<string, number>();
    times.forEach((ms, i) => {
      const name = engine.steps[i]!.label!;
      sums.set(name, (sums.get(name) ?? 0) + ms);
    });
    const total = times.reduce((a, b) => a + b, 0);
    $("total").textContent = total.toFixed(2) + " MS · SAMPLED";
    $("timing").replaceChildren(
      ...Array.from(sums, ([name, ms]) => {
        const row = document.createElement("div");
        row.innerHTML = `${name.toUpperCase()}<i><b style="width:${(100 * ms) / Math.max(0.001, total)}%"></b></i><span>${ms.toFixed(2)} ms</span>`;
        return row;
      }),
    );
  }
  async function frame() {
    if (busy || closed) return;
    busy = true;
    try {
      let start = performance.now();
      view.feed(source, !!stream, hasFrame && source === video);
      const sampleTime = frames % 90 === 0;
      const result = await engine.run(sampleTime);
      if (closed) return;
      if (sampleTime) profile(result.perKernelGpuMs);
      // Profiling splits the graph into separate compute passes. For stills
      // report a second, uninstrumented frame just like the live fast path.
      if (source !== video) {
        start = performance.now();
        view.feed(source, false, false);
        await engine.run();
      }
      view.draw(true);
      await device.queue.onSubmittedWorkDone();
      const now = performance.now(),
        ms = now - start;
      frames++;
      hasFrame = true;
      if (source === video && !frozen) {
        if (!windowTime) windowTime = start;
        windowFrames++;
        if (now - windowTime >= 1000) {
          fps = (1000 * windowFrames) / (now - windowTime);
          windowTime = now;
          windowFrames = 0;
          $("fps").textContent = fps.toFixed(1);
        }
      }
      $("ms").textContent = ms.toFixed(1) + " ms";
      $("metrics").textContent = JSON.stringify({
        mode: mode.value,
        generated: engine.generated,
        dispatches: engine.steps.length,
        autotune: compiler.autotune,
        source: stream ? "camera" : source === video ? "video" : "image",
        frames,
        ms,
        fps,
        frozen,
        buffers: ctx.bufferPool.getStats().activeBuffers,
      });
    } finally {
      busy = false;
      // At most one in flight plus a flag for the newest video frame. Callback
      // delivery can be bursty, even when inference beats the frame interval.
      if (pending && !closed && !changing && !frozen) {
        pending = false;
        void frame().catch(fatal);
      }
    }
  }
  function schedule() {
    if (closed || changing || frozen || source !== video) return;
    cb = video.requestVideoFrameCallback(() => {
      schedule();
      if (video.readyState < 2 || closed || changing || frozen) return;
      if (busy) pending = true;
      else void frame().catch(fatal);
    });
  }
  function stop() {
    stream?.getTracks().forEach((t) => t.stop());
    stream = null;
    video.pause();
    video.srcObject = null;
    video.removeAttribute("src");
    video.load();
    if (url) {
      URL.revokeObjectURL(url);
      url = "";
    }
    source = sample;
    frozen = false;
    $("source").textContent = "TRAIN · SAMPLE";
    button("camera").textContent = "START CAMERA";
    button("camera").classList.remove("on");
  }
  let cameraRequest = 0;
  const updateControls = () => {
    mode.disabled = changing || frozen;
    file.disabled = changing;
    for (const id of ["sample", "open", "camera", "save"]) button(id).disabled = changing;

    button("freeze").disabled = changing || source !== video;
    button("freeze").textContent = frozen ? "RESUME" : "FREEZE";
  };
  function sourceError(e: unknown) {
    const reason =
      e instanceof DOMException && e.name === "NotAllowedError"
        ? "Allow camera access in your browser or open a local image or video."
        : e instanceof Error
          ? e.message
          : String(e);
    status("SOURCE UNAVAILABLE · " + reason);
  }
  async function change(action: () => Promise<void>) {
    if (changing || closed) return;
    changing = true;
    pending = false;
    updateControls();
    video.cancelVideoFrameCallback(cb);
    while (busy) await new Promise((r) => setTimeout(r, 5));
    if (closed) return;
    frames = windowTime = windowFrames = fps = 0;
    hasFrame = false;
    $("fps").textContent = "—";
    try {
      await action();
      if (closed) return;
      await frame();
      status(source === video ? "LIVE · RELATIVE DEPTH" : "STILL · START CAMERA OR OPEN A FILE");
    } catch (e) {
      if (closed) return;
      if (!view || building) throw e;
      stop();
      await frame();
      sourceError(e);
    } finally {
      changing = false;
      updateControls();
      schedule();
    }
    if (closed) return;
    if (stream && !stream.active) {
      button("sample").click();
      return;
    }
    if (building) {
      building = false;
      setBootStep(3, "done", "ONLINE");
      setBootProgress(100, "READY");
      dismissBootScreen();
    }
    document.body.dataset.ready = "true";
  }
  const switchSource = (fn: () => Promise<void>) => {
    cameraRequest++;
    void change(async () => {
      stop();
      await fn();
    }).catch(fatal);
  };
  button("sample").onclick = () => switchSource(async () => {});
  async function startCamera() {
    if (closed || changing) return;
    const request = ++cameraRequest;
    // Permission can stay pending indefinitely. Keep Sample and Open File usable.
    mode.disabled = button("camera").disabled = button("freeze").disabled = true;
    status("WAITING FOR CAMERA PERMISSION…");
    let camera: MediaStream;
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw Error("Camera requires HTTPS or localhost.");
      camera = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 }, facingMode: "user" },
      });
    } catch (err) {
      if (!closed && request === cameraRequest) {
        updateControls();
        sourceError(err);
      }
      return;
    }
    if (closed || request !== cameraRequest) {
      camera.getTracks().forEach((track) => track.stop());
      return;
    }
    void change(async () => {
      stop();
      stream = camera;
      video.srcObject = camera;
      await video.play();
      camera.getVideoTracks()[0]!.onended = () => button("sample").click();
      source = video;
      $("source").textContent = "WEBCAM · MIRRORED";
      button("camera").textContent = "STOP CAMERA";
      button("camera").classList.add("on");
    })
      .catch(fatal)
      .finally(() => {
        if (stream !== camera) camera.getTracks().forEach((track) => track.stop());
      });
  }
  button("camera").onclick = () => {
    if (stream) button("sample").click();
    else void startCamera();
  };
  const file = $<HTMLInputElement>("file");
  button("open").onclick = () => file.click();
  file.onchange = () => {
    const f = file.files?.[0];
    if (!f) return;
    file.value = "";
    switchSource(async () => {
      url = URL.createObjectURL(f);
      if (f.type.startsWith("video/")) {
        video.src = url;
        await video.play();
        source = video;
        $("source").textContent = "LOCAL VIDEO";
      } else {
        const image = new Image();
        image.src = url;
        await image.decode();
        source = image;
        $("source").textContent = "LOCAL IMAGE";
      }
    });
  };
  mode.onchange = () => void change(build).catch(fatal);
  button("freeze").onclick = async () => {
    if (changing || closed) return;
    frozen = !frozen;
    pending = false;
    if (frozen) {
      video.cancelVideoFrameCallback(cb);
      if (!stream) video.pause();
      $("fps").textContent = "—";
      status(stream ? "FROZEN · CAMERA STILL ACTIVE" : "FROZEN");
    } else {
      if (!stream) {
        try {
          await video.play();
        } catch {
          button("sample").click();
          return;
        }
      }
      if (frozen || changing || closed) return;
      windowTime = windowFrames = 0;
      hasFrame = false; // The scene may have changed while the camera was frozen.
      schedule();
      status("LIVE · RELATIVE DEPTH");
    }
    updateControls();
    $("metrics").textContent = JSON.stringify({ ...JSON.parse($("metrics").textContent!), frozen });
  };
  for (const id of ["gain", "radius", "palette"]) $(id).oninput = configure;
  button("color").onclick = () => {
    button("color").setAttribute("aria-pressed", String(!view.camera.tint));
    configure();
  };
  button("reset").onclick = () => {
    Object.assign(view.camera, { yaw: 0, pitch: 0, zoom: 1 });
    redraw();
  };
  button("save").onclick = async () => {
    if (!hasFrame || changing) return;
    const link = document.createElement("a");
    try {
      link.href = URL.createObjectURL(await view.exportPLY());
    } catch {
      status("EXPORT FAILED · TRY AGAIN");
      return;
    }
    link.download = "relative-depth.ply";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 10000);
  };
  let x = 0,
    y = 0;
  cloud.onpointerdown = (e) => {
    cloud.setPointerCapture(e.pointerId);
    x = e.clientX;
    y = e.clientY;
  };
  cloud.onpointermove = (e) => {
    if (!cloud.hasPointerCapture(e.pointerId)) return;
    view.camera.yaw += (e.clientX - x) * 0.008;
    view.camera.pitch = Math.max(-1.5, Math.min(1.5, view.camera.pitch + (e.clientY - y) * 0.008));
    x = e.clientX;
    y = e.clientY;
    redraw();
  };
  cloud.onwheel = (e) => {
    e.preventDefault();
    view.camera.zoom = Math.max(0.3, Math.min(5, view.camera.zoom * Math.exp(-e.deltaY * 0.001)));
    redraw();
  };
  const resize = new ResizeObserver(() => redraw());
  resize.observe(cloud);
  shutdown = () => {
    if (closed) return;
    closed = true;
    resize.disconnect();
    cancelAnimationFrame(redrawId);
    video.cancelVideoFrameCallback(cb);
    stop();
    view?.dispose();
    engine?.dispose();
    ctx.destroy();
  };
  window.addEventListener("pagehide", () => shutdown());
  window.addEventListener("pageshow", (e) => {
    if (e.persisted) location.reload();
  });
  await change(build);
  if (params.get("camera") !== "0") void startCamera();
}
void boot().catch(fatal);
