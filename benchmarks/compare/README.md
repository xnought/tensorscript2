# WebGPU latency comparison

[Results](../../README.md#webgpu-benchmarks) · [Samples and kernel profiles](m3-max.json) · [Before compiler changes](m3-max-before.json)

Run from the repository root with Node 22+, pnpm 10 and a WebGPU-capable machine. Keep the GPU idle during the run.

```sh
pnpm install --frozen-lockfile
pnpm exec playwright install chromium
pnpm bench:compare
```

The runner bundles the comparison in memory, launches Chromium, prints pooled medians and saves the report in `.cache/compare.json`. Pass a file path to select another destination. TensorFlow.js is a benchmark-only development dependency.

## Optimization and final timing

The LLM works offline. It can change compiler schedules, use specialized kernels or try BEAM on the target device. The [optimization skill](../../.agents/skills/optimize-tensorscript/SKILL.md) recommends comparing each change against the full workload. The benchmark itself runs two implementations.

- **TF.js** uses [TensorFlow.js 4.22.0 WebGPU](https://github.com/tensorflow/tfjs/blob/tfjs-v4.22.0/tfjs-backend-webgpu/src/backend_webgpu.ts) with CPU forwarding disabled and fused matmul with ReLU where applicable.
- **Best TensorScript v2** runs one [agent-selected program](agent.ts) per workload. “Best” means the lowest verified median in a [separate M3 Max search](https://github.com/xnought/tensorscript2/blob/4f5901a8c1c795f6533dfc7aa5bee68b31a981db/benchmarks/compare/m3-max.json). Exact ties favor avoiding tuning, then avoiding specialization. The published medians come from a fresh run after those choices were fixed.

For this GPU the agent enabled BEAM on 1024² matmul, the MLP, residual + LayerNorm and the full encoder. It used specialized kernels for attention, the feed-forward block and the encoder. BEAM searches available schedules during compilation where enabled. The report records the settings and dispatch profiles. No LLM runs during inference.

On different hardware, try `autotune: true` and `false` in [agent.ts](agent.ts) while holding the graph and inputs fixed. Compare the resulting workload medians and startup costs. Recheck after changing fusion or specialization, freeze the chosen settings and rerun the two-way comparison. Keep the measurement code and correctness checks fixed.

## Measurement

- [Workloads](workloads.ts) share deterministic FP32 inputs and weights. The MLP has one hidden ReLU. Attention operates on projected Q, K and V with a scale of 1/8. The encoder includes separate Q/K/V and output projections, two pre-norm blocks, both residual additions and a 2048-wide ReLU hidden layer. There is no mask or dropout.
- [The browser harness](browser.ts) checks every output against an independent float64 CPU evaluation before and after timing. Each absolute error must be at most `0.0002 × (1 + |reference|)` and relative L2 error must be below `0.0001`.
- [Three fresh browser contexts](run.ts) each share one GPUDevice across all implementations. Each gets 8 warmups and 40 timed calls per workload. The two implementations alternate first position each round. The tables pool all 120 samples per cell and compute speedups from unrounded medians.
- Each timing shows the median ± the median absolute deviation (MAD) in milliseconds. MAD is the median distance from the median, a measure of typical run-to-run variation. It does not estimate a confidence interval for the median.
- Click a TensorScript timing in the [benchmark tables](../../README.md#webgpu-benchmarks) to inspect its WGSL. Each dispatch in the [report](m3-max.json) references the exact source in `trial.shaders[dispatch.shader]`.
- Each sample starts before the forward call and ends when the GPU queue finishes. The harness explicitly submits deferred TF.js work. Inputs stay on the GPU. Setup, compilation, autotuning and output readback are outside the timed loop. TF.js constructs operations per call while v2 replays a prepared graph. This measures warm application latency, including JavaScript overhead.
- The report includes individual times in milliseconds, per-trial p50 and p95, first-call timing including setup, numerical errors and v2 dispatch counts. Separate profiling runs average eight GPU timestamp measurements per kernel where supported. First calls can share caches. Small differences can fall within run-to-run variation.

## Findings from the earlier optimization runs

The [earlier run](m3-max-before.json) used the [previous compiler](https://github.com/xnought/tensorscript2/tree/45e7d43/src/compiler) on the same M3 Max with four variants per workload. The 64×128 output tile launched only 8 workgroups for a 256×256 result and 16 for 256×512. Smaller [projection tiles](../../src/compiler/matmul.ts) expose more parallelism. The autotuner now preserves the shape-based choice through cache serialization and uses the device's subgroup capabilities.

In the [optimization search](https://github.com/xnought/tensorscript2/blob/4f5901a8c1c795f6533dfc7aa5bee68b31a981db/benchmarks/compare/m3-max.json), plain v2 went from 0.673 to 0.520 ms on the MLP and from 2.280 to 1.420 ms on the encoder. The timing runs were separate, so these are observed changes on one machine. Specialization reduced attention from seven dispatches to one and the full encoder from twenty to ten. Generic kernels still took about 90% of profiled GPU time in the tuned, specialized encoder across all three trials. A useful next experiment is to combine the three independent Q/K/V projections into one matrix multiplication and measure the full block including any extra layout work.
