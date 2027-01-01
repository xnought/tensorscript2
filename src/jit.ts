import {
  autotuneKernel,
  compileKernelWithOverrides,
  isAutotuneEnabled,
} from "./compiler/autotune.js";
import { estimateKernel, type KernelEstimate } from "./compiler/estimates.js";
import { scheduleGraph, type SchedulePlan } from "./compiler/scheduler.js";
import { type CompiledKernel } from "./compiler/wgsl.js";
import { allocBufferId, numel, Op, type UOp, UOps } from "./ir/uop.js";
import type { ManagedBuffer } from "./runtime/bufferPool.js";
import { getDebugLevel } from "./runtime/debug.js";
import { getContext, type RuntimeContext } from "./runtime/device.js";
import type { BatchResult, DispatchSpec } from "./runtime/executor.js";
import { getBufferById, Tensor } from "./tensor.js";

type BufferSource =
  | { kind: "arg"; argIdx: number }
  | { kind: "temp"; kernelIdx: number }
  | { kind: "captured"; bufferId: number };

interface CompiledStep {
  /** Borrow storage from a temporary whose last use precedes this dispatch. */
  readonly reuseFrom?: number;
  readonly compiled: CompiledKernel;
  readonly estimate: KernelEstimate;
  readonly outBytes: number;
  readonly outShape: readonly number[];
  readonly outDtype: UOp["dtype"];
  readonly inputSources: readonly BufferSource[];
  readonly outputSlot: number; // -1 if temporary, >= 0 if corresponds to output index
}

interface CachedJitPlan {
  readonly schedule: SchedulePlan;
  readonly steps: readonly CompiledStep[];
  readonly returnsArray: boolean;
  /** Maps each returned output index -> either a kernel index or direct arg/captured passthrough. */
  readonly outputOrigins: readonly (
    | { kind: "kernel"; kernelIdx: number }
    | { kind: "arg"; argIdx: number }
    | { kind: "captured"; bufferId: number; shape: readonly number[] }
  )[];
}

export interface JitKernelSummary {
  readonly label: string;
  readonly wgsl: string;
  readonly workgroups: readonly [number, number, number];
  readonly numInputs: number;
  readonly outShape: readonly number[];
  readonly outBytes: number;
  readonly flops: number;
  readonly memBytes: number;
  readonly numUOps: number;
}

export interface JitRunResult<R> {
  readonly value: R;
  readonly batch: BatchResult;
  readonly cacheHit: boolean;
}

/**
 * JAX-style trace-once, replay-fast JIT compiler for TensorScript v2.
 *
 * Traces `fn` once per input-shape signature, caches the fused SchedulePlan,
 * compiled WGSL kernels, and buffer-binding recipe, and replays with near-zero
 * JS overhead on subsequent calls.
 */
export function jit<
  Args extends Tensor[],
  R extends Tensor | Tensor[],
>(
  fn: (...args: Args) => R,
  ctx: RuntimeContext = getContext(),
): {
  (...args: Args): Promise<R>;
  runWithInfo(args: Args, profileGpu?: boolean): Promise<JitRunResult<R>>;
  getCompiledKernels(): JitKernelSummary[];
  clearCache(): void;
  readonly cacheSize: number;
} {
  const cache = new Map<string, CachedJitPlan>();

  const compileForShapes = async (args: Args): Promise<CachedJitPlan> => {
    // 1. Create symbolic placeholder BUFFER UOps for each input argument
    const placeholderIds = new Map<number, number>();
    const placeholders = args.map((arg, idx) => {
      const pid = allocBufferId();
      placeholderIds.set(pid, idx);
      return Tensor._fromSymbolic(UOps.buffer(pid, arg.shape, arg.uop.dtype), ctx);
    }) as Args;

    // 2. Trace user function lazily
    const traced = fn(...placeholders);
    const returnsArray = Array.isArray(traced);
    const outTensors = returnsArray ? traced : [traced];
    const outUOps = outTensors.map((t) => t.uop);

    // 3. Schedule & compile once (with optional hardware autotuning!)
    const schedule = scheduleGraph(outUOps, ctx.maxStorageBuffersPerShader);
    const kernelIdxByUOp = new Map<number, number>();
    schedule.kernels.forEach((k, i) => kernelIdxByUOp.set(k.root.id, i));

    const outSlotByUOp = new Map<number, number>();
    outUOps.forEach((u, i) => outSlotByUOp.set(u.id, i));

    const doAutotune = isAutotuneEnabled();
    const argBufs = args.map((a) => a._getManagedBuffer());
    const dummyTemps: ManagedBuffer[] = [];

    const steps: CompiledStep[] = [];
    const reusable = new Map<number, number[]>();
    try {
      for (let i = 0; i < schedule.kernels.length; i++) {
        const plan = schedule.kernels[i]!;
        const estimate = estimateKernel(plan);
        const inputSources: BufferSource[] = plan.inputs.map((inp) => {
          if (inp.op === Op.BUFFER) {
            const id = (inp.arg as { bufferId: number }).bufferId;
            const argIdx = placeholderIds.get(id);
            if (argIdx !== undefined) return { kind: "arg", argIdx };
            return { kind: "captured", bufferId: id };
          }
          const kIdx = kernelIdxByUOp.get(inp.id);
          if (kIdx === undefined) {
            throw new Error(`[jit] Missing producer kernel for UOp ${inp.id}`);
          }
          return { kind: "temp", kernelIdx: kIdx };
        });

        let compiled: CompiledKernel;
        if (doAutotune) {
          // Resolve real/dummy buffers for hardware benchmarking
          const tuneInputs: ManagedBuffer[] = inputSources.map((src) => {
            if (src.kind === "arg") return argBufs[src.argIdx]!;
            if (src.kind === "temp") return dummyTemps[src.kernelIdx]!;
            return getBufferById(src.bufferId)!;
          });
          compiled = await autotuneKernel(plan, tuneInputs, ctx);
          const dummyOut = ctx.bufferPool.acquireStorage(numel(plan.root.shape) * 4);
          dummyTemps.push(dummyOut);
        } else {
          compiled = compileKernelWithOverrides(plan, ctx.hasSubgroups);
        }

        const outBytes = numel(plan.root.shape) * 4;
        steps.push({
          reuseFrom: reusable.get(outBytes)?.pop(),
          compiled,
          estimate,
          outBytes,
          outShape: plan.root.shape,
          outDtype: plan.root.dtype,
          inputSources,
          outputSlot: outSlotByUOp.get(plan.root.id) ?? -1,
        });
        // Release only after allocating this output: a dispatch cannot alias
        // a read-only input with its writable destination.
        for (const idx of plan.freeAfter) {
          const bytes = steps[idx]!.outBytes;
          if (!reusable.has(bytes)) reusable.set(bytes, []);
          reusable.get(bytes)!.push(idx);
        }
      }
    } finally {
      for (const d of dummyTemps) ctx.bufferPool.release(d);
    }

    const outputOrigins = outUOps.map((u) => {
      const kIdx = kernelIdxByUOp.get(u.id);
      if (kIdx !== undefined) return { kind: "kernel" as const, kernelIdx: kIdx };
      if (u.op === Op.BUFFER) {
        const id = (u.arg as { bufferId: number }).bufferId;
        const argIdx = placeholderIds.get(id);
        if (argIdx !== undefined) return { kind: "arg" as const, argIdx };
        return { kind: "captured" as const, bufferId: id, shape: u.shape };
      }
      throw new Error(`[jit] Unexpected unscheduled output UOp: ${u.op}`);
    });

    return { schedule, steps, returnsArray, outputOrigins };
  };

  const runWithInfo = async (
    args: Args,
    profileGpu = false,
  ): Promise<JitRunResult<R>> => {
    // Ensure any lazy input arguments are realized before replay
    const lazyArgs = args.filter((a) => !a.isRealized);
    if (lazyArgs.length > 0) {
      await Tensor.realizeAll(lazyArgs);
    }

    const shapeKey = args.map((a) => a.shape.join(",")).join("|");
    let plan = cache.get(shapeKey);
    const cacheHit = plan !== undefined;
    if (!plan) {
      plan = await compileForShapes(args);
      cache.set(shapeKey, plan);
    }

    const argBufs = args.map((a) => a._getManagedBuffer());
    const stepOutBufs: (ManagedBuffer | undefined)[] = new Array(plan.steps.length);
    const dispatches: DispatchSpec[] = new Array(plan.steps.length);

    let batch: BatchResult;
    try {
      for (let i = 0; i < plan.steps.length; i++) {
        const step = plan.steps[i]!;
        const from = step.reuseFrom;
        const outBuf = from === undefined ? ctx.bufferPool.acquireStorage(step.outBytes) : stepOutBufs[from]!;
        // Transfer ownership within this ordered batch without returning
        // storage to the pool until submission (or failure).
        if (from !== undefined) stepOutBufs[from] = undefined;
        stepOutBufs[i] = outBuf;

        const bufs: ManagedBuffer[] = new Array(step.inputSources.length + 1);
        bufs[0] = outBuf;
        for (let j = 0; j < step.inputSources.length; j++) {
          const src = step.inputSources[j]!;
          if (src.kind === "arg") {
            bufs[j + 1] = argBufs[src.argIdx]!;
          } else if (src.kind === "temp") {
            bufs[j + 1] = stepOutBufs[src.kernelIdx]!;
          } else {
            const b = getBufferById(src.bufferId);
            if (!b) throw new Error(`[jit] Captured buffer ${src.bufferId} was disposed!`);
            bufs[j + 1] = b;
          }
        }

        dispatches[i] = {
          key: step.compiled.key,
          wgsl: step.compiled.wgsl,
          buffers: bufs,
          workgroups: step.compiled.workgroups,
          label: step.compiled.label,
        };
      }

      const dbg = getDebugLevel();
      batch = await ctx.executor.runBatch(dispatches, profileGpu || dbg >= 2);

      if (dbg >= 2) {
        const activeBytes = ctx.bufferPool.getStats().activeBytes;
        for (let i = 0; i < plan.steps.length; i++) {
          const step = plan.steps[i]!;
          ctx.debug.logKernel({
            label: `jit:${step.compiled.label}`,
            numBuffers: dispatches[i]!.buffers.length,
            activeBytes,
            estimate: step.estimate,
            gpuMs: batch.perKernelGpuMs?.[i],
            cold: batch.coldFlags[i] ?? false,
            wgsl: step.compiled.wgsl,
          });
        }
      }
    } catch (err) {
      for (const b of stepOutBufs) {
        if (b) ctx.bufferPool.release(b);
      }
      throw err;
    }

    // Release temporary buffers
    for (let i = 0; i < plan.steps.length; i++) {
      if (stepOutBufs[i] && plan.steps[i]!.outputSlot === -1) {
        ctx.bufferPool.release(stepOutBufs[i]!);
      }
    }

    // Wrap final output buffers as realized Tensors (retaining refCount on aliased/captured outputs!)
    const usedKernelOutputs = new Set<number>();
    const outTensors = plan.outputOrigins.map((origin) => {
      if (origin.kind === "kernel") {
        const step = plan!.steps[origin.kernelIdx]!;
        const buf = stepOutBufs[origin.kernelIdx]!;
        if (usedKernelOutputs.has(origin.kernelIdx)) {
          ctx.bufferPool.retain(buf);
        } else {
          usedKernelOutputs.add(origin.kernelIdx);
        }
        return Tensor._fromRealized(buf, step.outShape, step.outDtype, ctx);
      }
      if (origin.kind === "arg") {
        return args[origin.argIdx]!;
      }
      const b = getBufferById(origin.bufferId);
      if (!b) throw new Error(`[jit] Captured output buffer ${origin.bufferId} disposed`);
      ctx.bufferPool.retain(b);
      return Tensor._fromRealized(b, origin.shape, "f32", ctx);
    });

    const value = (plan.returnsArray ? outTensors : outTensors[0]!) as R;

    return { value, batch, cacheHit };
  };

  const callable = async (...args: Args): Promise<R> => {
    const res = await runWithInfo(args, false);
    return res.value;
  };

  const countPlanUOps = (root: UOp, inputs: readonly UOp[]): number => {
    const stop = new Set(inputs.map((u) => u.id));
    const seen = new Set<number>();
    const stack: UOp[] = [root];
    while (stack.length > 0) {
      const u = stack.pop()!;
      if (seen.has(u.id)) continue;
      seen.add(u.id);
      if (stop.has(u.id)) continue;
      for (const s of u.src) stack.push(s);
    }
    return seen.size;
  };

  const getCompiledKernels = (): JitKernelSummary[] => {
    const first = cache.values().next().value as CachedJitPlan | undefined;
    if (!first) return [];
    return first.steps.map((step, i) => {
      const plan = first.schedule.kernels[i];
      return {
        label: step.compiled.label,
        wgsl: step.compiled.wgsl,
        workgroups: step.compiled.workgroups,
        numInputs: step.inputSources.length,
        outShape: step.outShape,
        outBytes: step.outBytes,
        flops: step.estimate.ops,
        memBytes: step.estimate.memBytes,
        numUOps: plan ? countPlanUOps(plan.root, plan.inputs) : 0,
      };
    });
  };

  const wrapped = Object.assign(callable, {
    runWithInfo,
    getCompiledKernels,
    clearCache: () => cache.clear(),
  }) as typeof callable & {
    runWithInfo: typeof runWithInfo;
    getCompiledKernels: typeof getCompiledKernels;
    clearCache: () => void;
    readonly cacheSize: number;
  };
  Object.defineProperty(wrapped, "cacheSize", {
    get: () => cache.size,
    enumerable: true,
  });
  return wrapped;
}
