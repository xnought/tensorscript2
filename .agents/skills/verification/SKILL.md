---
name: verification
description: >-
  How to verify correctness, inspect generated WGSL and per-kernel GPU telemetry,
  and run selective CLI benchmarks in tensorscriptv2. Use whenever making compiler,
  kernel, runtime, or tensor changes to prove correctness (no regressions or GPU
  memory leaks) and measure real before/after performance.
---

# TensorScript v2 Verification & Benchmarking CLI

Use this skill whenever you modify the IR, scheduler, WGSL codegen, WebGPU runtime, or Tensor ops.

## 1. Fast Correctness & Leak Verification

Run typecheck and the Vitest suite (which runs headlessly on real WebGPU via Dawn):

```bash
pnpm typecheck && pnpm test
```

### In-Flight CPU Shadow Validation (`VALIDATE_WITH_CPU=1`)
To automatically verify **every realized GPU graph** against the pure-JS CPU oracle (`src/compiler/cpuRef.ts`) on the fly:

```bash
VALIDATE_WITH_CPU=1 pnpm test
```

What tests must uphold:
- **Numerical accuracy** (`allclose` vs `evalUOpCPU`)
- **Fusion & schedule invariants** (exact kernel counts, `<= maxStorageBuffers - 1` inputs per kernel, intra-kernel CSE)
- **Zero GPU memory leaks**: `ctx.bufferPool.getStats().activeBuffers === 0` and `getLiveBufferCount() === 0` after `.dispose()`

---

## 2. Granular Per-Kernel Inspection (`DEBUG=2` / `DEBUG=4`)

Inspect every kernel dispatched, its buffer count, live VRAM, hardware GPU time (`timestamp-query`), static IR FLOPs, unique DRAM bandwidth, and arithmetic intensity (`MEM` vs `CMP` bound):

```bash
# Tinygrad-style per-kernel telemetry line
DEBUG=2 pnpm bench -- --filter M1-softmax --runs 1

# Also dump the generated WGSL shader on cold compiles
DEBUG=4 pnpm bench -- --filter Q3-views --runs 1
```

Example `DEBUG=2` output:
```text
*** WEBGPU    7 red2stage_REDUCE_MAX_1024x1024 arg  2 mem    8.4 MB tm    65.5us/   0.39ms (  16.0 GF/s |   64.1 GB/s | AI  0.25 MEM)
```
- **Green header**: cold pipeline compile (cache miss); default: cached hit.
- **Yellow time**: slow kernel (`> 10 ms`).
- **AI `[MEM]` vs `[CMP]`**: Arithmetic intensity (`ops / unique DRAM bytes`).

---

## 3. Selective CLI Benchmarks (`benchmarks/cli.ts`)

Entry point: `benchmarks/cli.ts` (runner in `benchmarks/runner.ts`, cases in `benchmarks/quick.ts`).

```bash
# Run all quick benchmarks (< 50ms each)
pnpm bench -- --tier quick

# Run quick + medium tiers with L2 cache flushing (true cold-cache DRAM bandwidth!)
pnpm bench -- --tier quick,medium --flush-l2

# Filter by benchmark ID, name, or category (overhead, fusion, reduce, matmul, autograd)
pnpm bench -- --filter Q2 --flush-l2
pnpm bench -- --filter reduce --runs 10

# Save a baseline before an optimization, then compare after
pnpm bench -- --tier quick,medium --flush-l2 --save benchmarks/results/base.json
pnpm bench -- --tier quick,medium --flush-l2 --compare benchmarks/results/base.json

# Run with tinygrad BEAM-style hardware autotuning (tiles, wgSize, vec4<f32>)
AUTOTUNE=1 pnpm bench -- --tier medium --flush-l2 --compare benchmarks/results/base.json
```

### How to Read the Benchmark Table
- **`Kernels`**: Dispatches per `.realize()` — proves fusion is working (e.g., `Q2-fused` = 1 vs `Q2-unfused` = 5).
- **`Wall ms`**: Median host wall-clock time including JS graph build, scheduling, submission, and `onSubmittedWorkDone()`.
- **`GPU min`**: Minimum hardware GPU execution time from WebGPU `timestamp-query` (true kernel speed floor).
- **`Host ms`**: `Wall ms - GPU ms` — isolates JS/driver submission overhead (high `Host ms` points to `jit()`/batching wins; high `GPU min` points to kernel/fusion/tiling wins).
- **`--flush-l2`**: Always use `--flush-l2` when measuring memory-bound kernels so small tensors don't report inflated L2 cache hits.
- **Footer summary**: Always check `activeBuffers=0 (leaks=0? true)` and high `poolHits` / `pipelineCacheHits`.

---

## 4. Engine-Level Parity, Quality & Profiling (Folding)

Hand-written engines are verified against the upstream implementation, not just against themselves:

```bash
# PyTorch oracle: converts weights and dumps every intermediate activation + a fixed-noise trajectory
python scripts/simplefold_reference.py --ref-dir .cache/simplefold-ref --out-dir .cache/models/simplefold dump --name trpcage --seq NLYIQWLKDGGPSSGRPPPS --steps 200

pnpm vitest run tests/fold_reference.test.ts   # per-activation + trajectory parity (skipped when weights are absent)
pnpm tsx benchmarks/fold_quality.ts --steps 8,50 --max-gain 1    # TM-score / RMSD vs experimental structures
pnpm tsx benchmarks/fold_profile.ts --preset ubiquitin --top 20  # per-kernel GPU ms + achieved GFLOP/s per GEMM
```

Notes from using these:
- `timestamp-query` ticks are ~65 µs on Apple GPUs, so per-kernel times for small kernels read as 0 and sums under-count. Trust unprofiled wall-clock per step for totals, and micro-benchmark a kernel by repeating it 16× in one batch.
- Build a roofline before optimizing: time every GEMM shape in isolation (repeated 16×, with distinct weight buffers so the weights are cold) against the kernel's peak on a large square product, and compare the sum with the unprofiled whole step. That separates "kernel is slow" from "shape is inefficient" from "overhead between kernels" (a dispatch costs ~3 µs).
- When a GEMM is slow, check workgroup count and K depth before touching the tile: time that does not change with row count means the kernel is depth-bound, not throughput-bound.

## Application profiling

See the [profiler glossary](../profile-tensorscript/SKILL.md) for timestamp resolution, kernel families, buffer reuse and WGSL dumps. The [optimization glossary](../optimize-tensorscript/SKILL.md) covers tuning and benchmark gates.

## Depth benchmarks

Use [the depth benchmark instructions](../../../benchmarks/depth.md) to generate local reference fixtures, check intermediate activations and measure warm Node inference and Chromium camera replay separately.

## 5. Extending Observability

If you need greater observability than the CLI currently provides (e.g., new benchmark cases, per-pass scheduler cut logs, roofline peak probes, top-N kernel rollups, memory timelines, or subgroup/register stats), **implement the improvement directly in the CLI / profiler** (`benchmarks/`, `src/runtime/debug.ts`, `src/compiler/estimates.ts`) and **update this `SKILL.md` file** so future runs can use it.
