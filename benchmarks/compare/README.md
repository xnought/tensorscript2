# WebGPU latency comparison

[Results](../../README.md#webgpu-benchmarks) · [Samples and kernel profiles](m3-max.json) · [Before compiler changes](m3-max-before.json)

Run from the repository root with Node 22+, pnpm 10 and a WebGPU-capable machine. Keep the GPU idle during the run.

```sh
pnpm install --frozen-lockfile
pnpm exec playwright install chromium
pnpm bench:compare
```

The runner fetches [TensorScript v1](https://github.com/xnought/tensorscript/blob/8ed877dad64f15c02cfd52c1944e80fd40a69cf0/tensorscript.js) once and checks its SHA-256 before use. It bundles the benchmark in memory, launches Chromium, prints pooled medians and saves the report in `.cache/compare.json`. Pass a file path to select another destination. TensorFlow.js is a benchmark-only development dependency.

## What the columns measure

| Column | Report key | Execution |
|---|---|---|
| v1 | `v1` | Eager WebGPU operations for the six original workloads |
| TF.js | `tfjs` | [TensorFlow.js 4.22.0 WebGPU](https://github.com/tensorflow/tfjs/blob/tfjs-v4.22.0/tfjs-backend-webgpu/src/backend_webgpu.ts), CPU forwarding disabled, fused matmul with ReLU where applicable |
| v2 plain | `default` | Default generic TensorScript compiler, `vanilla: true, autotune: false` |
| v2 BEAM | `beam` | Same Tensor expressions with GPU autotuning, `vanilla: true, autotune: true` |
| v2 LLM | `specialized` | Default [VisionProgram](../../src/nn/vision.ts) with offline agent-assisted LayerNorm and attention kernels, `vanilla: false, autotune: false` |
| v2 BEAM + LLM | `agent` | The same specializations with `vanilla: false, autotune: true`. Shared kernels reuse BEAM's choices. |

The v2 variants share one graph. The [compiler](../../src/compiler/vision.ts) can substitute specialized FP32 kernels for two blocks. Every workload runs BEAM + LLM separately. The first six workloads have no matching specialization, so they reuse the same tuned kernels as BEAM. Any timing difference between those two columns on these workloads reflects run-to-run variation. Both tables divide TF.js latency by BEAM + LLM latency, even when a different setting is faster. Ratios use unrounded medians.

## Measurement

- [Workloads](workloads.ts) share deterministic FP32 inputs and weights. The MLP has one hidden ReLU. Attention operates on projected Q, K and V with a scale of 1/8. The encoder includes separate Q/K/V and output projections, two pre-norm blocks, both residual additions and a 2048-wide ReLU hidden layer. There is no mask or dropout.
- [The browser harness](browser.ts) checks every output against an independent float64 CPU evaluation before and after timing. Each absolute error must be at most `0.0002 × (1 + |reference|)` and relative L2 error must be below `0.0001`.
- [Three fresh browser contexts](run.ts) each share one GPUDevice across all implementations. Each gets 8 warmups and 40 timed calls per workload. Order rotates to balance positions and preceding implementations. The tables pool all 120 samples per cell.
- Each sample starts before the forward call and ends when the GPU queue finishes. The harness explicitly submits deferred TF.js work. Inputs stay on the GPU. Setup, compilation, autotuning and output readback are outside the timed loop. The eager APIs construct operations per call while v2 replays a prepared graph. This measures warm application latency, including JavaScript overhead.
- The report includes individual times in milliseconds, per-trial p50 and p95, first-call timing including setup, numerical errors and v2 dispatch counts. Separate profiling runs average eight GPU timestamp measurements per kernel where supported. First calls can share caches. Small differences can fall within run-to-run variation.

## Compiler findings

The [earlier run](m3-max-before.json) used the [previous compiler](https://github.com/xnought/tensorscript2/tree/45e7d43/src/compiler) on the same M3 Max with four variants per workload. The 64×128 output tile launched only 8 workgroups for a 256×256 result and 16 for 256×512. Smaller [projection tiles](../../src/compiler/matmul.ts) expose more parallelism. The autotuner now preserves the shape-based choice through cache serialization and uses the device's subgroup capabilities.

Plain v2 went from 0.673 to 0.520 ms on the MLP and from 2.280 to 1.420 ms on the encoder. The timing runs were separate, so these are observed changes on one machine. Specialization reduced attention from seven dispatches to one and the full encoder from twenty to ten. Generic kernels still took about 90% of profiled GPU time in the tuned, specialized encoder across all three trials. A useful next experiment is to combine the three independent Q/K/V projections into one matrix multiplication and measure the full block including any extra layout work.
