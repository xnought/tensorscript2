---
name: optimize-tensorscript
description: Optimize a TensorScript application against a user-defined benchmark. Use for compiler tuning, agent-driven kernel experiments, fusion and speed or memory targets.
---

# TensorScript optimization glossary

**Acceptance benchmark** — The user's unit of completed work. Freeze the input, model, quality, seed, device, runtime, warmup, samples and timing boundary. For webcam FPS include capture scheduling and rendering. Inference ms is a separate metric. Preserve the original benchmark throughout search.

**Agent optimization** — An offline compiler pass. Use the [profiler glossary](../profile-tensorscript/SKILL.md) to identify an expensive shape or transfer. A prior suggests a change. A search tests bounded alternatives. Keep one hypothesis per comparison and deduplicate equivalent WGSL and grids. Record the hypothesis, changed code, output error, build cost, memory, application delta and decision. Reprofile each retained win. Stop at the target, budget or a measured plateau.

**Autotuning** — Try BEAM on the target GPU against the untuned baseline, including after changing fusion or specialized kernels. Keep it where it improves the full workload. Record the GPU and chosen settings, then freeze the program and measure it again on fresh runs for reporting.

**BEAM** — `BEAM=1` or `AUTOTUNE=1` searches the finite configs in `src/compiler/autotune.ts`. GEMM tiles use `wgX/wgY`, `tm/tn`, `bk` and shared padding. Reductions vary workgroup size. Eligible pointwise kernels also try vec4. Larger BEAM values do not widen this search. Use a fresh process with `IGNORE_BEAM_CACHE=1` when changing hardware or candidates. Time startup separately.

**Correctness** — Compare full outputs to an independent oracle, then intermediate taps at the first divergence. Include odd tails, interior tiles, nonuniform prime-period data and replay with changed inputs. The autotuner checks at most 4,096 prefix values. A skipped fixture or a successful tune cannot establish parity. See [verification](../verification/SKILL.md).

**Generated artifacts** — Keep the generator and its tests in source control. Store diagnostic WGSL under `.cache/`. Invalidate persisted variants on generator, feature or device changes. For offline templates, expose explicit specialization parameters and keep the plain path available when a template is missing.

**Gate** — `node .agents/skills/optimize-tensorscript/scripts/gate.mjs goal.json base.json trial.json` compares matching workload and environment strings, verified outputs and numeric metrics. The goal names a metric, direction (`lower` or `higher`), minimum speedup or absolute target, and optional min/max limits. [Depth example](../../../benchmarks/depth.md#optimization-gate). Use the user's thresholds. Without a target report measured gains and uncertainty.

**Regression** — Compare each required workload against its own baseline. Alternate uninstrumented baseline and trial runs on an idle GPU. Rerun close results. Reject quality loss, leaked buffers and guardrail failures even when the mean improves. Report partial progress separately from a passed target.

**Specialization** — A guarded replacement for a Tensor expression. Prefer a shared scheduler or codegen improvement. Use `getKernelStructuralKey` and `registerKernelOverride` for isolated trials, then clear overrides. Promote measured wins to reusable lowerings with shape, dtype, layout and device guards. Keep dispatch policy separate from shader generation.

**Tensor source** — Runnable math in `Tensor` ops. `TensorProgram.block(expr, lower?)` marks a materialization boundary. `compile(..., {vanilla:true})` bypasses block lowerings. Use a fresh untuned process without overrides for the plain baseline. See [vision operations](../../../src/nn/vision.ts) and [compiler implementations](../../../src/compiler/vision.ts). The split follows [tinygrad's slopkernels](https://github.com/tinygrad/tinygrad/tree/6f861b6c84e4efbda7c87d00dd20330bb847c1a5/slopkernels).
