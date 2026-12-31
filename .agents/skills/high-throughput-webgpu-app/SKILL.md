---
name: high-throughput-webgpu-app
description: >-
  End-to-end engineering playbook for building, verifying, profiling, and polishing
  high-throughput WebGPU applications (e.g., 3D Gaussian Splatting, MoE/LLM chat) in
  tensorscriptv2. Enforces research-first design, correctness before speed, single-hypothesis
  debugging, real hardware GPU profiling (no speculation), zero-slop Mission Control UI,
  and post-build multi-subagent audits.
---

# High-Throughput WebGPU App Playbook

Use this workflow whenever building a new real-world WebGPU showcase or high-throughput system in `tensorscriptv2` (3DGS, MoE/LLM inference, physics, audio, etc.).

Always pair this with the `verification` and `browser-verification` skills.

---

## Loop 0: Research, Real Data & Roofline Target (Before Coding)

1. **Study references first**: Search the web for the strongest open-source models/datasets and state-of-the-art WebGPU/CUDA/Tinygrad patterns before designing.
2. **Inspect real metadata before downloading**: Use lightweight HTTP `Range` requests to inspect GGUF/COLMAP/ZIP headers, tensor dtypes, shapes, and scaling constants before pulling large files.
3. **Pick real-world, high-signal inputs**: Avoid toy synthetic demos when real datasets/weights exist (e.g., real 360° COLMAP captures, real open instruct GGUFs). Confirm they fit browser memory and WebGPU `maxStorageBufferBindingSize` (128 MB default).
4. **Set a 50th-percentile achievable roofline target up front**: Compute theoretical throughput from actual bytes read per step/token divided by measured device bandwidth, then commit to an ambitious ~50%-achievable target (e.g. `75–100 tok/s`, `<5 ms/step`) before optimizing.

---

## Loop 1: Working & Verified Correctness First

> *"Before we optimize, make sure it is actually working."*

1. **Build the minimal end-to-end path** with real data/weights.
   - When porting a published model, first build an oracle from the official implementation that dumps every intermediate activation, then test the port tap by tap. Parity failures localize immediately (e.g. reference conformers rounded to 1e-4 Å broke 2¹²-frequency Fourier features).
2. **Verify against a ground-truth oracle**:
   - Numerical parity against CPU `f64` / reference math (`pnpm typecheck && pnpm test`, `VALIDATE_WITH_CPU=1`).
   - For generative/visual models, inspect actual outputs honestly — never sugarcoat blurry images or garbled text.
3. **Verify zero GPU leaks & endurance**:
   - `ctx.bufferPool.getStats().activeBuffers === 0` after `.dispose()`.
   - Run past 15–20 seconds in Chromium to catch `MAP_READ` staging exhaustion (`Invalid buffer` errors) or steady buffer growth.
4. **Verify in real Chromium** (`pnpm verify:browser`) and visually inspect screenshots with `read_file`.

---

## Loop 2: Single-Hypothesis Quality Debugging

> *"Have very clear hypotheses and what you are testing — nothing confounded or complicated."*

When output quality is off (blurry splats, high loss, incoherent text):
1. **Agree on the exact visible failure** (e.g. sky seam, floaters, wrong RoPE/scale constant, missing QK-norm).
2. **Form 1 isolated hypothesis** backed by code inspection or paper/reference specs.
3. **Test that single change**, measure real before/after metrics (PSNR, MSE loss, token coherence) and inspect the screenshot/output.
4. **Keep only verified wins**; revert anything that doesn't clearly improve the metric.

---

## Loop 3: Real hardware profiling

Use the [optimization glossary](../optimize-tensorscript/SKILL.md) for TensorScript source, compiler tuning and acceptance criteria. Use the [profiler glossary](../profile-tensorscript/SKILL.md) for commands and interpreting measurements. The user's application benchmark defines success. Treat roofline numbers as estimates.

> *"Use real profiling, no speculation. Manually analyze the kernels it generates too."*

1. **Capture a real hardware baseline** using WebGPU `timestamp-query` per stage, `DEBUG=2` per-kernel telemetry, and unprofiled wall-clock timing (`Wall ms` vs `GPU min` vs `Host ms`).
2. **Manually inspect the generated WGSL** and dispatch counts of the top 1–2 bottlenecks (the stages consuming 70–90% of time).
3. **Attack the actual measured bottleneck** using GPU first principles:
   - Lower precision where safe (`Q4_0` weights, `f16` accumulators) with `vec4<u32>` / `vec4<f32>` coalesced loads.
   - Eliminate redundant passes (e.g. reuse forward tile lists in backward; compute only active top-K MoE experts).
   - Cut `workgroupBarrier()` count (fused multi-channel reductions, ping-pong scans, empty-chunk skips).
   - Eliminate host/sync overhead (single `GPUComputePassEncoder` per batch, 1 command encoder per step/token, GPU-side argmax reading back only 4 bytes, pooled `MAP_READ` and timestamp buffers).
4. **Re-run tests + exact same hardware profiler** to verify exact before/after speedup and zero numerical/leak regressions.
5. **Repeat** until reaching the application target, search budget or a measured plateau.
6. **Measure before building infrastructure, and revert what does not win.** In the folding engine a GPU-side sampler looked like an obvious win but per-step host round-trips measured 0.3 ms (4%), so it was not built; smaller GEMM tiles measured slower and were reverted. The real bottlenecks were found by measurement: K-loop depth in under-occupied GEMMs (fixed by split-K), and shader recompiles on every input-size change (fixed by reading row counts from a buffer).
   A second pass on the same engine: storing GEMM weights in the order the kernel consumes them (one coalesced 16-byte load per thread per k, no shared-memory weight tile) was exact and 1.05–1.3× per step; native f16 loads measured no better, and f16 arithmetic was faster but 3–9% wrong, so both were dropped.
7. **Check the algorithm, not only the kernels.** The largest fold speedup (500 → 8 sampler steps at equal accuracy) came from finding why the reference sampler was unstable at low step counts and testing one fix against ground-truth structures.

---

## Loop 4: Mission Control UI Craft (Modal GPU Glossary Style, Zero AI Slop)

- **Aesthetic**: Void-black (`#020403`) schematic grid, `0px` sharp corners everywhere, collapsed `1px` dark-green structural borders (`#17331e`), phosphor green (`#7ee787`) active states, `VT323` display headings + `Share Tech Mono` UI/telemetry/code, custom `appearance: none` controls, and the layered 3-slice `T` logo (`demo/public/logo.svg`).
- **Zero AI slop / zero fake jargon**:
  - No rounded SaaS cards, soft gradients, drop shadows, or marketing copy.
  - Every title must say **literally what it is** (`METRICS`, `GPU TIME / STEP`, `STEPS / SEC`, `TOKENS / SEC`, `COMPILED KERNELS` — never fake sci-fi buzzwords like `INSTRUMENT_BUS` or `GPU_DUTY`).
- **Real Boot Screen & Motion**:
  - Put all real initialization (WebGPU device, dataset/weight streaming with live progress bar, WGSL warmup) inside a hardware-style boot overlay, then transition cleanly with a tight staggered reveal.
- **Physical Telemetry & Live Compiler Traces (No Scrolling)**:
  - Use physical instrumentation: digital readouts, 12-segment LED meters, annunciator lamps (`TRAINING`, `F16`, `TIMESTAMPS`), and fixed-scale plots (`0` to all-time max).
  - Show live **Compiled Kernels / Traces** (stage pipeline, real WebGPU hardware timestamps per stage, active optimizations, and syntax-highlighted WGSL source) **side-by-side without scrolling**.
- **Always visually verify**: Capture Chromium screenshots after UI edits and inspect with `read_file` for truncation, wrapping, or overflow.

---

## Loop 5: Multi-Subagent Audit, Generalization & Cleanup

Once the app is fast and verified:
1. Run **3 parallel read-only audit subagents**:
   - **Bug & Edge-Case Auditor** (GPU leaks, WebGPU validation limits, numerical edge cases, UAF/aliasing).
   - **Dead Code & Fluff Auditor** (unused files, stale datasets/screenshots, dead exports).
   - **API & Perf Generalization Auditor** (promote proven kernel/runtime wins into core `src/`, improve ergonomics like `tidy()`, `item()`, `Symbol.dispose`).
2. Fix all verified bugs, delete bloat, generalize the perf wins, and run the full check (`pnpm typecheck && pnpm test && pnpm bench && pnpm verify:browser`).
3. Commit and push cleanly to GitHub.
