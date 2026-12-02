import {
  autotuneKernel,
  compileKernelWithOverrides,
  isAutotuneEnabled,
} from "./compiler/autotune.js";
import { evalUOpCPU } from "./compiler/cpuRef.js";
import { estimateKernel, type KernelEstimate } from "./compiler/estimates.js";
import { scheduleGraph, type SchedulePlan } from "./compiler/scheduler.js";
import { allocBufferId, numel, Op, type UOp, UOps } from "./ir/uop.js";
import type { ManagedBuffer } from "./runtime/bufferPool.js";
import { getDebugLevel, isCpuValidationEnabled } from "./runtime/debug.js";
import { getContext, type RuntimeContext } from "./runtime/device.js";
import type { BatchResult, DispatchSpec } from "./runtime/executor.js";

/** Maps live realized UOp bufferId -> ManagedBuffer (kept outside UOp cache so buffers can be freed!). */
const liveBuffers = new Map<number, ManagedBuffer>();

/** Active tidy() scope stack for automatic GPU buffer disposal. */
const tidyStack: Set<Tensor>[] = [];

function trackTensor(t: Tensor): void {
  if (tidyStack.length > 0 && t.isRealized) {
    tidyStack[tidyStack.length - 1]!.add(t);
  }
}

function collectReturnedTensors(val: unknown, out: Set<Tensor>): void {
  if (val instanceof Tensor) {
    out.add(val);
    return;
  }
  if (Array.isArray(val)) {
    for (const item of val) collectReturnedTensors(item, out);
    return;
  }
  if (val && typeof val === "object") {
    for (const v of Object.values(val as Record<string, unknown>)) {
      collectReturnedTensors(v, out);
    }
  }
}

/**
 * Execute `fn` in a scoped GPU memory frame. Every realized Tensor created inside `fn`
 * is automatically disposed when `fn` exits unless it is returned (directly, in an array,
 * or in a nested plain object).
 */
export function tidy<T>(fn: () => T): T {
  const scope = new Set<Tensor>();
  tidyStack.push(scope);
  try {
    const result = fn();
    const kept = new Set<Tensor>();
    collectReturnedTensors(result, kept);
    for (const t of scope) {
      if (!kept.has(t)) t.dispose();
    }
    if (tidyStack.length > 1) {
      const parent = tidyStack[tidyStack.length - 2]!;
      for (const t of kept) {
        if (t.isRealized) parent.add(t);
      }
    }
    return result;
  } catch (err) {
    for (const t of scope) t.dispose();
    throw err;
  } finally {
    tidyStack.pop();
  }
}

/** Async version of `tidy()` for workflows that `await` realization or `jit()` calls. */
export async function tidyAsync<T>(fn: () => Promise<T>): Promise<T> {
  const scope = new Set<Tensor>();
  tidyStack.push(scope);
  try {
    const result = await fn();
    const kept = new Set<Tensor>();
    collectReturnedTensors(result, kept);
    for (const t of scope) {
      if (!kept.has(t)) t.dispose();
    }
    if (tidyStack.length > 1) {
      const parent = tidyStack[tidyStack.length - 2]!;
      for (const t of kept) {
        if (t.isRealized) parent.add(t);
      }
    }
    return result;
  } catch (err) {
    for (const t of scope) t.dispose();
    throw err;
  } finally {
    tidyStack.pop();
  }
}

export function getBufferById(id: number): ManagedBuffer | undefined {
  return liveBuffers.get(id);
}

export interface RealizeInfo {
  readonly schedule: SchedulePlan;
  readonly estimates: readonly KernelEstimate[];
  readonly batch: BatchResult;
}

export class Tensor {
  private _uop: UOp;
  private _buffer: ManagedBuffer | null;
  private readonly ctx: RuntimeContext;

  private constructor(uop: UOp, buffer: ManagedBuffer | null, ctx: RuntimeContext) {
    this._uop = uop;
    this._buffer = buffer;
    this.ctx = ctx;
    if (buffer !== null) trackTensor(this);
  }

  get uop(): UOp {
    return this._uop;
  }

  get shape(): readonly number[] {
    return this._uop.shape;
  }

  get ndim(): number {
    return this._uop.shape.length;
  }

  get dtype(): UOp["dtype"] {
    return this._uop.dtype;
  }

  get size(): number {
    return numel(this._uop.shape);
  }

  get isRealized(): boolean {
    return this._buffer !== null;
  }

  // ---------------------------------------------------------------------------
  // Constructors
  // ---------------------------------------------------------------------------

  static fromArray(
    data: Float32Array | number[],
    shape?: readonly number[],
    ctx: RuntimeContext = getContext(),
  ): Tensor {
    const f32 = data instanceof Float32Array ? data : new Float32Array(data);
    const s = shape ?? [f32.length];
    if (numel(s) !== f32.length) {
      throw new Error(`Data length ${f32.length} does not match shape [${s.join(",")}]`);
    }
    const buf = ctx.bufferPool.acquireStorage(f32.byteLength);
    ctx.bufferPool.upload(buf, f32);
    const bufferId = allocBufferId();
    liveBuffers.set(bufferId, buf);
    const uop = UOps.buffer(bufferId, s, "f32");
    return new Tensor(uop, buf, ctx);
  }

  static full(
    shape: readonly number[],
    value: number,
    ctx: RuntimeContext = getContext(),
  ): Tensor {
    return new Tensor(UOps.const(value, shape, "f32"), null, ctx);
  }

  static zeros(shape: readonly number[], ctx: RuntimeContext = getContext()): Tensor {
    return Tensor.full(shape, 0, ctx);
  }

  static ones(shape: readonly number[], ctx: RuntimeContext = getContext()): Tensor {
    return Tensor.full(shape, 1, ctx);
  }

  static zerosLike(t: Tensor): Tensor {
    return Tensor.full(t.shape, 0, t.ctx);
  }

  static onesLike(t: Tensor): Tensor {
    return Tensor.full(t.shape, 1, t.ctx);
  }

  static arange(
    start: number,
    stop?: number,
    step = 1,
    ctx: RuntimeContext = getContext(),
  ): Tensor {
    const lo = stop === undefined ? 0 : start;
    const hi = stop === undefined ? start : stop;
    const n = Math.max(0, Math.ceil((hi - lo) / step));
    const arr = new Float32Array(n);
    for (let i = 0; i < n; i++) arr[i] = lo + i * step;
    return Tensor.fromArray(arr, [n], ctx);
  }

  static randn(shape: readonly number[], seed = 42, ctx: RuntimeContext = getContext()): Tensor {
    const n = numel(shape);
    const arr = new Float32Array(n);
    let x = seed | 0 || 123456789;
    const nextU = () => {
      x ^= x << 13;
      x ^= x >>> 17;
      x ^= x << 5;
      return Math.max(1e-7, (x >>> 0) / 4294967296);
    };
    for (let i = 0; i < n; i += 2) {
      const r = Math.sqrt(-2.0 * Math.log(nextU()));
      const theta = 2.0 * Math.PI * nextU();
      arr[i] = r * Math.cos(theta);
      if (i + 1 < n) arr[i + 1] = r * Math.sin(theta);
    }
    return Tensor.fromArray(arr, shape, ctx);
  }

  static rand(shape: readonly number[], seed = 42, ctx: RuntimeContext = getContext()): Tensor {
    const n = numel(shape);
    const arr = new Float32Array(n);
    // Deterministic xorshift32 for reproducible tests & benchmarks
    let x = seed | 0 || 123456789;
    for (let i = 0; i < n; i++) {
      x ^= x << 13;
      x ^= x >>> 17;
      x ^= x << 5;
      arr[i] = ((x >>> 0) / 4294967296) * 2 - 1;
    }
    return Tensor.fromArray(arr, shape, ctx);
  }

  private wrap(uop: UOp): Tensor {
    return new Tensor(uop, null, this.ctx);
  }

  /** @internal Wrap a UOp with this Tensor's RuntimeContext (used by autograd). */
  _wrapLike(uop: UOp): Tensor {
    return new Tensor(uop, null, this.ctx);
  }

  private toUOp(other: Tensor | number): UOp {
    return typeof other === "number" ? UOps.const(other, [], "f32") : other._uop;
  }

  // ---------------------------------------------------------------------------
  // Movement Ops (Zero-Copy Views)
  // ---------------------------------------------------------------------------

  reshape(shape: readonly number[]): Tensor {
    return this.wrap(UOps.reshape(this._uop, shape));
  }

  permute(order: readonly number[]): Tensor {
    return this.wrap(UOps.permute(this._uop, order));
  }

  transpose(dim0 = -2, dim1 = -1): Tensor {
    const rank = this.shape.length;
    const d0 = dim0 < 0 ? dim0 + rank : dim0;
    const d1 = dim1 < 0 ? dim1 + rank : dim1;
    const order = Array.from({ length: rank }, (_, i) => i);
    order[d0] = d1;
    order[d1] = d0;
    return this.permute(order);
  }

  get T(): Tensor {
    return this.transpose(-2, -1);
  }

  expand(shape: readonly number[]): Tensor {
    return this.wrap(UOps.expand(this._uop, shape));
  }

  unsqueeze(axis: number): Tensor {
    const rank = this.shape.length;
    const ax = axis < 0 ? axis + rank + 1 : axis;
    const next = [...this.shape];
    next.splice(ax, 0, 1);
    return this.reshape(next);
  }

  squeeze(axis?: number): Tensor {
    if (axis !== undefined) {
      const rank = this.shape.length;
      const ax = axis < 0 ? axis + rank : axis;
      if (this.shape[ax] !== 1) {
        throw new Error(`Cannot squeeze axis ${axis} of size ${this.shape[ax]}`);
      }
      const next = this.shape.filter((_, i) => i !== ax);
      return this.reshape(next.length === 0 ? [1] : next);
    }
    const next = this.shape.filter((s) => s !== 1);
    return this.reshape(next.length === 0 ? [1] : next);
  }

  pad(padding: readonly [number, number][]): Tensor {
    return this.wrap(UOps.pad(this._uop, padding));
  }

  shrink(bounds: readonly [number, number][]): Tensor {
    return this.wrap(UOps.shrink(this._uop, bounds));
  }

  contiguous(): Tensor {
    return this.wrap(UOps.contiguous(this._uop));
  }

  // ---------------------------------------------------------------------------
  // Elementwise Ops
  // ---------------------------------------------------------------------------

  neg(): Tensor { return this.wrap(UOps.unary(Op.NEG, this._uop)); }
  exp(): Tensor { return this.wrap(UOps.unary(Op.EXP, this._uop)); }
  log(): Tensor { return this.wrap(UOps.unary(Op.LOG, this._uop)); }
  sqrt(): Tensor { return this.wrap(UOps.unary(Op.SQRT, this._uop)); }
  sin(): Tensor { return this.wrap(UOps.unary(Op.SIN, this._uop)); }
  cos(): Tensor { return this.wrap(UOps.unary(Op.COS, this._uop)); }
  recip(): Tensor { return this.wrap(UOps.unary(Op.RECIP, this._uop)); }
  relu(): Tensor { return this.wrap(UOps.unary(Op.RELU, this._uop)); }
  abs(): Tensor { return this.wrap(UOps.unary(Op.ABS, this._uop)); }
  square(): Tensor { return this.mul(this); }
  sigmoid(): Tensor { return this.clamp(-80, 80).neg().exp().add(1).recip(); }
  tanh(): Tensor { return this.mul(2).sigmoid().mul(2).sub(1); }
  silu(): Tensor { return this.mul(this.sigmoid()); }
  gelu(): Tensor {
    // Fast tanh-approx GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    const x3 = this.mul(this).mul(this);
    const inner = this.add(x3.mul(0.044715)).mul(0.7978845608);
    return this.mul(0.5).mul(inner.tanh().add(1));
  }

  add(other: Tensor | number): Tensor { return this.wrap(UOps.binary(Op.ADD, this._uop, this.toUOp(other))); }
  sub(other: Tensor | number): Tensor { return this.wrap(UOps.binary(Op.SUB, this._uop, this.toUOp(other))); }
  mul(other: Tensor | number): Tensor { return this.wrap(UOps.binary(Op.MUL, this._uop, this.toUOp(other))); }
  div(other: Tensor | number): Tensor { return this.wrap(UOps.binary(Op.DIV, this._uop, this.toUOp(other))); }
  maximum(other: Tensor | number): Tensor { return this.wrap(UOps.binary(Op.MAX, this._uop, this.toUOp(other))); }
  minimum(other: Tensor | number): Tensor {
    const o = typeof other === "number" ? -other : other.neg();
    return this.neg().maximum(o).neg();
  }
  clamp(minVal: number, maxVal: number): Tensor {
    return this.maximum(minVal).minimum(maxVal);
  }
  pow(other: Tensor | number): Tensor { return this.wrap(UOps.binary(Op.POW, this._uop, this.toUOp(other))); }
  lt(other: Tensor | number): Tensor { return this.wrap(UOps.binary(Op.CMPLT, this._uop, this.toUOp(other))); }
  eq(other: Tensor | number): Tensor { return this.wrap(UOps.binary(Op.CMPEQ, this._uop, this.toUOp(other))); }

  where(trueVal: Tensor | number, falseVal: Tensor | number): Tensor {
    return this.wrap(UOps.where(this._uop, this.toUOp(trueVal), this.toUOp(falseVal)));
  }

  // ---------------------------------------------------------------------------
  // Reductions & Composite Ops
  // ---------------------------------------------------------------------------

  sum(axis?: number | readonly number[], keepdim = false): Tensor {
    const axes =
      axis === undefined
        ? Array.from({ length: this.shape.length }, (_, i) => i)
        : typeof axis === "number"
          ? [axis]
          : axis;
    return this.wrap(UOps.reduce(Op.REDUCE_ADD, this._uop, axes, keepdim));
  }

  max(axis?: number | readonly number[], keepdim = false): Tensor {
    const axes =
      axis === undefined
        ? Array.from({ length: this.shape.length }, (_, i) => i)
        : typeof axis === "number"
          ? [axis]
          : axis;
    return this.wrap(UOps.reduce(Op.REDUCE_MAX, this._uop, axes, keepdim));
  }

  mean(axis?: number | readonly number[], keepdim = false): Tensor {
    const axes =
      axis === undefined
        ? Array.from({ length: this.shape.length }, (_, i) => i)
        : typeof axis === "number"
          ? [axis]
          : axis;
    const rank = this.shape.length;
    let count = 1;
    for (const a of axes) count *= this.shape[a < 0 ? a + rank : a]!;
    return this.sum(axes, keepdim).div(count);
  }

  softmax(axis = -1): Tensor {
    const m = this.max(axis, true);
    const e = this.sub(m).exp();
    const s = e.sum(axis, true);
    return e.div(s);
  }

  layerNorm(axis = -1, eps = 1e-5): Tensor {
    const mu = this.mean(axis, true);
    const diff = this.sub(mu);
    const variance = diff.square().mean(axis, true);
    return diff.div(variance.add(eps).sqrt());
  }

  mseLoss(target: Tensor): Tensor {
    return this.sub(target).square().mean();
  }

  /**
   * Dedicated tiled WGSL matrix multiplication (supports 2D, batched N-D with
   * broadcasting, zero-copy A.T / B.T, and fused downstream epilogues).
   */
  matmul(other: Tensor): Tensor {
    return this.wrap(UOps.matmul(this._uop, other._uop));
  }

  /**
   * General compiler matmul expressed purely via reshape + expand + mul + REDUCE_ADD
   * (useful for benchmarking against the dedicated tiled WGSL matmul!).
   */
  matmulGeneral(other: Tensor): Tensor {
    if (this.shape.length !== 2 || other.shape.length !== 2) {
      throw new Error("matmulGeneral currently expects 2D tensors [M,K] @ [K,N]");
    }
    const [M, K] = this.shape as [number, number];
    const [Kb, N] = other.shape as [number, number];
    if (K !== Kb) throw new Error(`matmulGeneral dim mismatch: ${K} != ${Kb}`);
    // [M, 1, K] * [1, N, K] -> sum(-1) -> [M, N]
    return this.reshape([M, 1, K]).mul(other.T.reshape([1, N, K])).sum(-1);
  }

  // ---------------------------------------------------------------------------
  // Compilation, Execution & Memory Lifecycle
  // ---------------------------------------------------------------------------

  /** Inspect the compiled schedule without executing (great for compiler tests!). */
  compile(): SchedulePlan {
    return scheduleGraph([this._uop], this.ctx.maxStorageBuffersPerShader);
  }

  /** @internal Create a symbolic (unbacked) Tensor for jit() tracing. */
  static _fromSymbolic(uop: UOp, ctx: RuntimeContext): Tensor {
    return new Tensor(uop, null, ctx);
  }

  /** @internal Wrap an already-allocated ManagedBuffer as a realized Tensor. */
  static _fromRealized(
    buf: ManagedBuffer,
    shape: readonly number[],
    dtype: UOp["dtype"],
    ctx: RuntimeContext,
  ): Tensor {
    const bufferId = allocBufferId();
    liveBuffers.set(bufferId, buf);
    return new Tensor(UOps.buffer(bufferId, shape, dtype), buf, ctx);
  }

  /** @internal Access this Tensor's RuntimeContext. */
  _getContext(): RuntimeContext {
    return this.ctx;
  }

  /** @internal Access the underlying ManagedBuffer (throws if not realized). */
  _getManagedBuffer(): ManagedBuffer {
    if (!this._buffer) {
      throw new Error("Tensor is not realized yet.");
    }
    return this._buffer;
  }

  /**
   * Realize multiple lazy Tensors together in a single compiled schedule
   * and a single GPUCommandEncoder submission (sharing common subgraphs!).
   */
  static async realizeAll(
    tensors: readonly Tensor[],
    profileGpu = false,
  ): Promise<RealizeInfo> {
    const lazy = tensors.filter((t) => !t._buffer);
    if (lazy.length === 0) {
      return {
        schedule: { kernels: [] },
        estimates: [],
        batch: { dispatches: 0, gpuTimeMs: 0, coldFlags: [] },
      };
    }

    const ctx = lazy[0]!.ctx;
    const dbg = getDebugLevel();
    const wantProfile = profileGpu || dbg >= 2;
    const validateCpu = isCpuValidationEnabled();

    const roots = lazy.map((t) => t._uop);
    const schedule = scheduleGraph(roots, ctx.maxStorageBuffersPerShader);
    const estimates = schedule.kernels.map((k) => estimateKernel(k));
    const tempBuffers = new Map<number, ManagedBuffer>();
    const kernelOutBuffers: ManagedBuffer[] = [];
    const dispatches: DispatchSpec[] = [];

    const doAutotune = isAutotuneEnabled();

    for (let i = 0; i < schedule.kernels.length; i++) {
      const plan = schedule.kernels[i]!;
      const outBuf = ctx.bufferPool.acquireStorage(numel(plan.root.shape) * 4);
      kernelOutBuffers.push(outBuf);
      tempBuffers.set(plan.root.id, outBuf);

      const inputBufs: ManagedBuffer[] = plan.inputs.map((inp) => {
        if (inp.op === Op.BUFFER) {
          const id = (inp.arg as { bufferId: number }).bufferId;
          const b = liveBuffers.get(id);
          if (!b) throw new Error(`Input buffer ${id} was already freed!`);
          return b;
        }
        const b = tempBuffers.get(inp.id);
        if (!b) throw new Error(`Missing intermediate buffer for UOp ${inp.id}`);
        return b;
      });

      const compiled = doAutotune
        ? await autotuneKernel(plan, inputBufs, ctx)
        : compileKernelWithOverrides(plan, ctx.hasSubgroups);

      dispatches.push({
        key: compiled.key,
        wgsl: compiled.wgsl,
        buffers: [outBuf, ...inputBufs],
        workgroups: compiled.workgroups,
        label: compiled.label,
      });
    }

    const batch = await ctx.executor.runBatch(dispatches, wantProfile);

    if (dbg >= 2) {
      const activeBytes = ctx.bufferPool.getStats().activeBytes;
      for (let i = 0; i < dispatches.length; i++) {
        const d = dispatches[i]!;
        ctx.debug.logKernel({
          label: d.label ?? "kernel",
          numBuffers: d.buffers.length,
          activeBytes,
          estimate: estimates[i]!,
          gpuMs: batch.perKernelGpuMs?.[i],
          cold: batch.coldFlags[i] ?? false,
          wgsl: d.wgsl,
        });
      }
    }

    if (validateCpu && schedule.kernels.length > 0) {
      const cpuBufs = new Map<number, Float32Array>();
      for (const plan of schedule.kernels) {
        for (const inp of plan.inputs) {
          if (inp.op === Op.BUFFER) {
            const id = (inp.arg as { bufferId: number }).bufferId;
            if (!cpuBufs.has(id)) {
              const b = liveBuffers.get(id)!;
              cpuBufs.set(id, await ctx.bufferPool.readFloat32(b, numel(inp.shape)));
            }
          }
        }
      }
      for (const t of lazy) {
        const expected = evalUOpCPU(t._uop, cpuBufs);
        const finalOut = tempBuffers.get(t._uop.id)!;
        const actual = await ctx.bufferPool.readFloat32(finalOut, numel(t._uop.shape));
        for (let i = 0; i < expected.length; i++) {
          const diff = Math.abs(actual[i]! - expected[i]!);
          const tol = 1e-3 + 1e-3 * Math.abs(expected[i]!);
          if (diff > tol) {
            throw new Error(
              `[VALIDATE_WITH_CPU] Mismatch on UOp ${t._uop.id} at idx ${i}: gpu=${actual[i]} vs cpu=${expected[i]} (diff=${diff})`,
            );
          }
        }
      }
    }

    // Release temporary intermediate buffers
    for (let i = 0; i < schedule.kernels.length; i++) {
      const plan = schedule.kernels[i]!;
      if (!plan.isOutput) {
        ctx.bufferPool.release(kernelOutBuffers[i]!);
      }
    }

    // Bind final output buffers to each lazy Tensor (retaining refCount on shared UOp aliases!)
    const boundBufs = new Set<ManagedBuffer>();
    for (const t of lazy) {
      const finalBuf = tempBuffers.get(t._uop.id);
      if (finalBuf) {
        if (boundBufs.has(finalBuf)) {
          ctx.bufferPool.retain(finalBuf);
        } else {
          boundBufs.add(finalBuf);
        }
        const bufferId = allocBufferId();
        liveBuffers.set(bufferId, finalBuf);
        t._buffer = finalBuf;
        t._uop = UOps.buffer(bufferId, t._uop.shape, t._uop.dtype);
        trackTensor(t);
      }
    }

    return { schedule, estimates, batch };
  }

  /** Compile and execute this tensor's lazy graph on WebGPU in a single batched submission. */
  async realize(profileGpu = false): Promise<RealizeInfo> {
    return Tensor.realizeAll([this], profileGpu);
  }

  /** Realize (if lazy) and read back values to a CPU Float32Array. */
  async data(): Promise<Float32Array> {
    if (!this._buffer) {
      await this.realize();
    }
    return this.ctx.bufferPool.readFloat32(this._buffer!, this.size);
  }

  /** Realize (if lazy) and return the single scalar value of a 1-element Tensor. */
  async item(): Promise<number> {
    if (this.size !== 1) {
      throw new Error(`Tensor.item() requires a 1-element tensor, got shape [${this.shape.join(",")}]`);
    }
    return (await this.data())[0]!;
  }

  /** Release this tensor's GPU buffer back to the pool. */
  dispose(): void {
    if (this._buffer) {
      if (this._uop.op === Op.BUFFER) {
        const id = (this._uop.arg as { bufferId: number }).bufferId;
        liveBuffers.delete(id);
      }
      this.ctx.bufferPool.release(this._buffer);
      this._buffer = null;
    }
  }

  /** Support TypeScript 5.2+ `using t = Tensor.fromArray(...)` explicit resource management. */
  [Symbol.dispose](): void {
    this.dispose();
  }
}

export function getLiveBufferCount(): number {
  return liveBuffers.size;
}
