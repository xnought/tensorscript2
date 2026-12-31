import { Tensor } from "../tensor.js";
import { allocBufferId, numel, Op, UOps, type UOp } from "../ir/uop.js";
import type { RuntimeContext } from "../runtime/device.js";
import type { ManagedBuffer } from "../runtime/bufferPool.js";
import type { DispatchSpec } from "../runtime/executor.js";
import { autotuneKernel, compileKernelWithOverrides, isAutotuneEnabled } from "./autotune.js";
import type { KernelPlan } from "./scheduler.js";

export interface ProgramOptions {
  /** Disable specialized lowerings to run the original Tensor expressions. */
  vanilla?: boolean;
  autotune?: boolean;
}

interface Step {
  result: UOp;
  inputs: readonly UOp[];
  stage: string;
  plan?: KernelPlan;
  shader?: { wgsl: string; workgroups: [number, number, number] };
}

/**
 * Compile a fixed-shape sequence of Tensor expressions for repeated GPU-only
 * execution. Blocks are materialization boundaries. Lowerings can replace a
 * block at compile time without changing the expression or its consumers.
 */
export class TensorProgram {
  stage = "Tensor";
  private readonly blocks: { stage: string; expr: Tensor; result: Tensor; lower?: (result: Tensor) => void }[] =
    [];
  private readonly steps: Step[] = [];
  private readonly constants = new Map<UOp, () => ArrayBufferView>();
  constructor(readonly ctx: RuntimeContext) {}

  input(shape: readonly number[]) {
    return Tensor._fromSymbolic(UOps.buffer(allocBufferId(), shape), this.ctx);
  }
  constant(shape: readonly number[], data: () => Float32Array) {
    const t = this.input(shape);
    this.constants.set(t.uop, () => {
      const values = data();
      if (values.length !== numel(shape)) throw Error("Program constant size mismatch");
      return values;
    });
    return t;
  }
  isConstant(t: Tensor) {
    return this.constants.has(t.uop);
  }
  /** Packed constants are private to the optimized implementation. */
  packed(weight: Tensor, pack: (data: Float32Array) => Uint32Array) {
    const load = this.constants.get(weight.uop);
    if (!load) throw Error("Packing requires a constant weight");
    const t = this.input(weight.shape);
    this.constants.set(t.uop, () => pack(load() as Float32Array));
    return t;
  }
  block(expr: Tensor, lower?: (result: Tensor) => void) {
    if (expr.uop.op === Op.BUFFER && !lower) return expr;
    const result = this.input(expr.shape);
    this.blocks.push({ stage: this.stage, expr, result, lower });
    return result;
  }
  shader(result: Tensor, inputs: Tensor[], wgsl: string, workgroups: [number, number, number]) {
    const sources = inputs.map((x) => this.lowerTensor(x).uop);
    this.steps.push({ stage: this.stage, result: result.uop, inputs: sources, shader: { wgsl, workgroups } });
  }
  lowerTensor(expr: Tensor, out?: Tensor) {
    if (expr.uop.op === Op.BUFFER && !out) return expr;
    out ??= this.input(expr.shape);
    const { kernels } = expr.compile();
    if (!kernels.length) throw Error("Expected a Tensor expression");
    // A shared expression can be scheduled independently in two blocks.
    const temps = new Map<UOp, UOp>();
    for (const plan of kernels) {
      const result = plan.isOutput ? out.uop : this.input(plan.root.shape).uop;
      const inputs = plan.inputs.map((x) => temps.get(x) ?? x);
      this.steps.push({ stage: this.stage, result, inputs, plan });
      temps.set(plan.root, result);
    }
    return out;
  }

  async compile(inputs: Tensor[], outputs: Tensor[], options: ProgramOptions = {}) {
    this.steps.length = 0;
    if (
      new Set(inputs.map((t) => t.uop)).size !== inputs.length ||
      inputs.some((x) => x.uop.op !== Op.BUFFER || this.isConstant(x))
    )
      throw Error("Expected distinct program inputs");
    for (const block of this.blocks) {
      this.stage = block.stage;
      if (block.lower && !options.vanilla) block.lower(block.result);
      else this.lowerTensor(block.expr, block.result);
    }
    const steps = this.steps.splice(0);
    const { ctx } = this;
    const owned: ManagedBuffer[] = [];
    const dispose = () => {
      for (const b of owned) ctx.bufferPool.release(b);
      owned.length = 0;
    };
    function allocate(bytes: number) {
      if (bytes > ctx.device.limits.maxStorageBufferBindingSize)
        throw Error("Program storage buffer exceeds device binding limit");
      const b = ctx.bufferPool.acquireExactStorage(bytes);
      owned.push(b);
      return b;
    }
    const live = new Map<UOp, ManagedBuffer>();
    const last = new Map<UOp, number>();
    steps.forEach((s, i) => s.inputs.forEach((x) => last.set(x, i)));
    const pinned = new Set([...inputs, ...outputs].map((t) => t.uop));
    const free: ManagedBuffer[] = [];
    const dispatches: DispatchSpec[] = [];
    const autotune = options.autotune ?? isAutotuneEnabled();
    const constants = this.constants;
    function resolve(u: UOp) {
      let buf = live.get(u);
      if (!buf) {
        const data = constants.get(u)?.();
        if (!data) throw Error("Missing program input: " + u.key);
        buf = allocate(data.byteLength);
        ctx.bufferPool.upload(buf, data);
        live.set(u, buf);
      }
      return buf;
    }
    try {
      for (const x of inputs) live.set(x.uop, allocate(numel(x.shape) * 4));
      for (const [i, s] of steps.entries()) {
        const buffers = s.inputs.map(resolve);
        const bytes = numel(s.result.shape) * 4;
        // Best-fit scratch reuse across blocks. Never alias the current operands.
        const idx = free.findIndex((b) => b.byteLength >= bytes);
        const dest = idx < 0 ? allocate(bytes) : free.splice(idx, 1)[0]!;
        live.set(s.result, dest);
        const kernel =
          s.shader ??
          (autotune
            ? await autotuneKernel(s.plan!, buffers, ctx, { verbose: false })
            : compileKernelWithOverrides(s.plan!, ctx.hasSubgroups));
        if (kernel.workgroups.some((n) => n > ctx.maxWorkgroupsPerDimension))
          throw Error("Dispatch exceeds device limit in " + s.stage);
        dispatches.push({
          key: kernel.wgsl,
          wgsl: kernel.wgsl,
          workgroups: kernel.workgroups,
          buffers: [dest, ...buffers],
          label: s.stage,
        });
        for (const x of new Set(s.inputs)) {
          if (last.get(x) === i && !pinned.has(x) && !constants.has(x)) {
            free.push(live.get(x)!);
            live.delete(x);
          }
        }
        free.sort((a, b) => a.byteLength - b.byteLength);
      }
      const prepared = ctx.executor.prepareBatch(dispatches);
      const bindings = new Map([...inputs, ...outputs].map((t) => [t, resolve(t.uop)]));
      const origins = steps.map((s) => (s.plan ? "Generic" : "Specialized"));
      const generated = steps.filter((s) => s.plan).length;
      return {
        bindings,
        steps: dispatches,
        generated,
        origins,
        dispose,
        run: (profile = false) => {
          if (!owned.length) throw Error("Program disposed");
          return ctx.executor.runPreparedBatch(prepared, profile);
        },
      };
    } catch (err) {
      dispose();
      throw err;
    }
  }
}
