---
name: profile-tensorscript
description: Inspect TensorScript WebGPU profiles, GPU timestamps, generated WGSL, dispatch grids, fusion, allocations and bottlenecks. Use to diagnose slow or memory-heavy workloads and verify optimization hypotheses.
---

# TensorScript profiler glossary

## Inspection commands

| Surface | From the repo root |
|---|---|
| [Depth](../../../benchmarks/depth.md#reproduce) | `node_modules/.bin/tsx benchmarks/depth.ts --mode quality --report .cache/run.json --dump-dir .cache/wgsl` |
| Hottest families | `jq '.profile.ranked[:5]' .cache/run.json` |
| Hottest shader | `cat ".cache/wgsl/$(jq -r '.profile.ranked[0].shader' .cache/run.json).wgsl"` |
| Largest allocations | `jq '.profile.bufferBytes | to_entries | sort_by(-.value)[:5]' .cache/run.json` |
| Uses of buffer 7 | `jq '.profile.dispatches[] | select(.bindings | index(7))' .cache/run.json` |
| Before / after | `jq '{variant,metrics,stages:.profile.stages}' .cache/base.json .cache/run.json` |
| Fold | `node_modules/.bin/tsx benchmarks/fold_profile.ts --preset ubiquitin --runs 20 --top 12` |
| Compiler | `DEBUG=2 node_modules/.bin/tsx benchmarks/cli.ts --filter M1-softmax --runs 1` for timings, `DEBUG=4` for cold WGSL |
| Browser | [Camera replay](../../../benchmarks/depth.md#reproduce) measures completed frames. The depth inspector shows sampled stages and numbered WGSL. |

## Reading a profile

**Allocation** — `bufferBytes[id]` is physical storage capacity. Depth binding zero writes the output. Remaining bindings read inputs. A later write to the same ID reuses storage. Inspect its last reader before moving a fusion boundary. `activeMiB` covers live model pool allocations. `peakMiB` includes transient pool allocations since the counter reset. Neither measures total VRAM.

**Bandwidth** — `estimateKernel(plan)` estimates unique bytes and FLOPs. Divide bytes by (GPU ms × 10⁶) for decimal GB/s. Compare to a measured device baseline using `--flush-l2`. Repeated reads, cache hits and address arithmetic can invalidate the estimate.

**Dispatch** — One grid of workgroups. `grid` counts groups. WGSL `@workgroup_size` counts threads per group. Few groups with a long inner product suggest testing split-K. Charge the partial buffer and reduction to that experiment.

**Family** — Same stage, shader hash and grid. `gpuMs` sums all calls per run and averages across samples. Divide by `calls` for cost per call. `first` is the 1-based inspector index for the same compiled schedule. Match hashes across runs, since indices shift after fusion.

**Fusion** — `tensor.compile().kernels` exposes roots, inputs and `freeAfter`. Look for a producer whose only consumer rereads a large temporary. Compare traffic, launches and GPU time after fusion. More live values can slow a fused kernel. WebGPU timings alone cannot prove register spills.

**GPU share** — `sharePct` uses summed sampled times. Rank by cumulative ms. A 2× improvement to 20% of application time can save at most 10% of total latency. Validate the share against unprofiled wall time.

**Host cost** — `execution` from `ctx.executor.getStats()` exposes submissions and pipeline misses. Check syncs, copies and recompiles when wall time moves independently of GPU time. Subtracting separate timing runs gives only a rough estimate.

**Timestamp** — `(await program.run(true)).perKernelGpuMs` feeds [profileDispatches](../../../benchmarks/profile.ts). Profiling splits passes. Missing queries or batches over 2,048 dispatches can give no samples. `zeroSamples` counts readings below timer resolution or zero. Batch tiny operations with independent outputs and time the whole batch. Never interpret missing readings as free work.

**Wall time** — Measure through queue completion without profiling. `p50Ms` describes typical latency, `p95Ms` the tail. `buildMs` includes model preparation and optional tuning. Use the [application gate](../optimize-tensorscript/SKILL.md) for acceptance.
