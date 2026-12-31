import * as tf from "@tensorflow/tfjs-core";
import { WebGPUBackend } from "@tensorflow/tfjs-backend-webgpu";
import { initWebGPU, type RuntimeContext } from "../../src/runtime/device.js";
import { clearAutotuneCache } from "../../src/compiler/autotune.js";
import { VisionProgram } from "../../src/nn/vision.js";
import type { Tensor } from "../../src/tensor.js";
import { cases, fixture, forward, reference, type Case, type Ops } from "./workloads.js";

type Inputs = ReturnType<typeof fixture>;
interface Runner {
  submit(): void | Promise<void>;
  read(): Promise<Float32Array>;
  release(): void;
  dispose(): void;
  dispatches?: number;
  profile?(): Promise<unknown>;
}

const tfOps: Ops<tf.Tensor> = {
  chain: (x, a, b, c) => tf.relu(tf.sub(tf.add(tf.mul(x, a), b), c)),
  add: (x, y) => tf.add(x, y),
  mm: (a, b, relu) => (relu ? tf.fused.matMul({ a, b, activation: "relu" }) : tf.matMul(a, b)),
  sum: (x) => tf.sum(x, -1, true),
  softmax: (x) => tf.softmax(x),
  norm: (x, w, b) => {
    const { mean, variance } = tf.moments(x, -1, true);
    return tf.add(tf.mul(tf.mul(tf.sub(x, mean), tf.rsqrt(tf.add(variance, 1e-5))), w), b);
  },
  attention: (q, k, v) => {
    const split = (x: tf.Tensor) => tf.transpose(tf.reshape(x, [q.shape[0]!, 8, 64]), [1, 0, 2]);
    const scores = tf.mul(tf.matMul(split(q), split(k), false, true), 1 / 8);
    const mix = tf.matMul(tf.softmax(scores), split(v));
    return tf.reshape(tf.transpose(mix, [1, 0, 2]), q.shape);
  },
};
function tensorflow(backend: WebGPUBackend, name: Case, data: Inputs): Runner {
  const args = data.map((x) => tf.tensor(x.data, x.shape, "float32"));
  let out: tf.Tensor;
  return {
    submit() {
      out = tf.tidy(() => forward(name, tfOps, args));
      // TFJS batches kernels. Flush the pending encoder before timing completion.
      backend.endComputePassEncoder();
      if (Reflect.get(backend, "commandEncoder")) backend.submitQueue();
    },
    read: async () => (await out.data()) as Float32Array,
    release: () => out.dispose(),
    dispose: () => tf.dispose(args),
  };
}

interface Legacy {
  gpuBuffer: GPUBuffer;
  mul(b: Legacy): Legacy;
  add(b: Legacy): Legacy;
  sub(b: Legacy): Legacy;
  relu(): Legacy;
  matmul(b: Legacy): Legacy;
  sum(): Legacy;
  softmax(): Legacy;
  free(): void;
}
interface LegacyClass {
  setDevice(device: GPUDevice): void;
  tensor(x: Float32Array, s: number[]): Legacy;
}
function legacy(ctx: RuntimeContext, V1: LegacyClass, name: Case, data: Inputs): Runner {
  const args = data.map((x) => V1.tensor(x.data, x.shape));
  const live: Legacy[] = [];
  function temp(x: Legacy) {
    live.push(x);
    return x;
  }
  const unused = (): never => {
    throw Error("No legacy implementation");
  };
  const ops: Ops<Legacy> = {
    chain: (x, a, b, c) => temp(temp(temp(x.mul(a)).add(b)).sub(c)).relu(),
    mm: (x, w, relu) => (relu ? temp(temp(x.matmul(w)).relu()) : x.matmul(w)),
    sum: (x) => x.sum(),
    softmax: (x) => x.softmax(),
    add: unused,
    norm: unused,
    attention: unused,
  };
  let out: Legacy;
  return {
    submit() {
      out = forward(name, ops, args);
      for (const t of live) if (t !== out) t.free();
      live.length = 0;
    },
    async read() {
      const buf = out.gpuBuffer;
      const copy = ctx.device.createBuffer({
        size: buf.size,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      try {
        const enc = ctx.device.createCommandEncoder();
        enc.copyBufferToBuffer(buf, 0, copy, 0, buf.size);
        ctx.device.queue.submit([enc.finish()]);
        await copy.mapAsync(GPUMapMode.READ);
        return new Float32Array(copy.getMappedRange().slice(0));
      } finally {
        copy.destroy();
      }
    },
    release: () => out.free(),
    dispose: () => args.forEach((t) => t.free()),
  };
}

async function tensorscript(ctx: RuntimeContext, name: Case, data: Inputs, variant: string): Promise<Runner> {
  // The specialized program inherits the same BEAM choices on common kernels.
  if (variant !== "agent") clearAutotuneCache();
  const p = new VisionProgram(ctx);
  const args = data.map((x) => p.input(x.shape));
  const ops: Ops<Tensor> = {
    chain: (x, a, b, c) => x.mul(a).add(b).sub(c).relu(),
    mm: (x, w, relu) => (relu ? x.matmul(w).relu() : x.matmul(w)),
    add: (x, y) => x.add(y),
    sum: (x) => x.sum(-1, true),
    softmax: (x) => x.softmax(),
    norm: (x, w, b) => p.norm(x, w, b, 1e-5),
    attention: (q, k, v) => p.attention(q, k, v, 8),
  };
  const out = p.block(forward(name, ops, args));
  const compiled = await p.compile(args, [out], {
    vanilla: variant === "default" || variant === "beam",
    autotune: variant === "beam" || variant === "agent",
  });
  args.forEach((t, i) => ctx.bufferPool.upload(compiled.bindings.get(t)!, data[i]!.data));
  return {
    dispatches: compiled.steps.length,
    async profile() {
      const times = compiled.steps.map(() => 0);
      for (let i = 0; i < 8; i++) {
        const batch = await compiled.run(true);
        if (!batch.perKernelGpuMs) return null;
        batch.perKernelGpuMs.forEach((ms, j) => (times[j]! += ms / 8));
      }
      return compiled.steps.map((s, i) => ({
        grid: s.workgroups,
        origin: compiled.origins[i],
        wg: s.wgsl.match(/@workgroup_size\(([^)]+)/)?.[1],
        ms: times[i],
      }));
    },
    async submit() {
      await compiled.run();
    },
    read: () =>
      ctx.bufferPool.readFloat32(
        compiled.bindings.get(out)!,
        out.shape.reduce((a, b) => a * b, 1),
      ),
    release() {},
    dispose: compiled.dispose,
  };
}

function verify(actual: Float32Array, expected: Float64Array, label: string) {
  if (actual.length !== expected.length)
    throw Error(label + " output length " + actual.length + " vs " + expected.length);
  let maxAbs = 0,
    error = 0,
    norm = 0;
  for (let i = 0; i < expected.length; i++) {
    const diff = Math.abs(actual[i]! - expected[i]!);
    maxAbs = Math.max(maxAbs, diff);
    error += diff * diff;
    norm += expected[i]! ** 2;
    if (!(diff <= 2e-4 + 2e-4 * Math.abs(expected[i]!)))
      throw Error(label + " mismatch at " + i + ": " + actual[i] + " vs " + expected[i]);
  }
  const relativeL2 = Math.sqrt(error / norm);
  if (!(relativeL2 < 1e-4)) throw Error(label + " relative L2 " + relativeL2);
  return { maxAbs, relativeL2 };
}

export async function run() {
  const ctx = await initWebGPU();
  const { device } = ctx;
  const errors: string[] = [];
  device.onuncapturederror = (e) => errors.push(e.error.message);
  const path = "/v1.js";
  const V1: LegacyClass = (await import(/* @vite-ignore */ path)).Tensor;
  V1.setDevice(device);
  tf.env().set("WEBGPU_CPU_FORWARD", false);
  tf.removeBackend("webgpu");
  const backend = new WebGPUBackend(device, device.adapterInfo);
  tf.registerBackend("webgpu", () => backend);
  if (!(await tf.setBackend("webgpu")) || tf.backend() !== backend) throw Error("TFJS WebGPU unavailable");
  const warmups = 8,
    rounds = 40;
  if (!crossOriginIsolated) throw Error("High resolution timers unavailable");
  const results = [];
  device.pushErrorScope("validation");
  const { vendor, architecture, device: gpu, description } = device.adapterInfo;
  const info = {
    vendor,
    architecture,
    gpu,
    description,
    features: [...device.features],
    tfjs: tf.version_core,
  };
  console.log(JSON.stringify(info));
  for (const name of cases) {
    const inputs = fixture(name);
    const expected = reference(name, inputs);
    const blocks = ["residualNorm", "attention", "ffn", "encoder"].includes(name);
    const labels = blocks ? ["tfjs", "default", "beam", "agent", "specialized"] : ["tfjs", "v1", "default", "beam"];
    const runners = [];
    for (const label of labels) {
      const start = performance.now();
      const runner =
        label === "tfjs"
          ? tensorflow(backend, name, inputs)
          : label === "v1"
            ? legacy(ctx, V1, name, inputs)
            : await tensorscript(ctx, name, inputs, label);
      await runner.submit();
      await device.queue.onSubmittedWorkDone();
      const firstMs = performance.now() - start;
      const error = verify(await runner.read(), expected, name + "/" + label);
      runner.release();
      runners.push({ label, runner, firstMs, error, times: [] as number[] });
    }
    // Balance positions and preceding runners with a Williams design.
    // For odd sizes, include the reverse of each rotation too.
    const order = blocks ? [0, 1, 4, 2, 3] : [0, 1, 3, 2];
    const reversed = [...order].reverse();
    for (let i = -warmups; i < rounds; i++) {
      const row = blocks && i % 10 >= 5 ? reversed : order;
      for (const offset of row) {
        const { runner, times } = runners[(i + warmups + offset) % runners.length]!;
        const start = performance.now();
        await runner.submit();
        await device.queue.onSubmittedWorkDone();
        const ms = performance.now() - start;
        if (i >= 0) times.push(Math.round(ms * 1e6) / 1e6);
        runner.release();
      }
    }
    for (const { label, runner, firstMs, error, times } of runners) {
      await runner.submit();
      verify(await runner.read(), expected, name + "/" + label);
      runner.release();
      const profile = await runner.profile?.();
      runner.dispose();
      const sorted = [...times].sort((a, b) => a - b);
      const p50 = (sorted[rounds / 2 - 1]! + sorted[rounds / 2]!) / 2;
      const p95 = sorted[Math.ceil(0.95 * rounds) - 1]!;
      console.log(
        name,
        label,
        p50.toFixed(4),
        p95.toFixed(4),
        runner.dispatches ?? "-",
        error.relativeL2.toExponential(1),
      );
      results.push({ name, label, p50, p95, firstMs, ...error, profile, dispatches: runner.dispatches, times });
    }
    if (errors.length) throw Error(errors.join("\n"));
    if (ctx.bufferPool.getStats().activeBuffers || tf.memory().numTensors) throw Error("Leaked tensors");
    ctx.executor.clearCache();
  }
  const error = await device.popErrorScope();
  if (error) throw Error(error.message);
  tf.removeBackend("webgpu");
  ctx.destroy();
  return { info, warmups, rounds, results };
}
