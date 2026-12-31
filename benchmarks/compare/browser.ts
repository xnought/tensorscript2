import * as tf from "@tensorflow/tfjs-core";
import { WebGPUBackend } from "@tensorflow/tfjs-backend-webgpu";
import { initWebGPU, type RuntimeContext } from "../../src/runtime/device.js";
import { compileAgentProgram, settings } from "./agent.js";
import { cases, fixture, forward, reference, type Case, type Ops } from "./workloads.js";

type Inputs = ReturnType<typeof fixture>;
interface Runner {
  submit(): void | Promise<void>;
  read(): Promise<Float32Array>;
  release(): void;
  dispose(): void;
  dispatches?: number;
  profile?(): Promise<{
    source: string;
    grid: readonly number[];
    origin: string;
    wg: string | undefined;
    ms: number | null;
  }[]>;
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

async function tensorscript(ctx: RuntimeContext, name: Case, data: Inputs): Promise<Runner> {
  const { args, out, compiled } = await compileAgentProgram(ctx, name);
  args.forEach((t, i) => ctx.bufferPool.upload(compiled.bindings.get(t)!, data[i]!.data));
  return {
    dispatches: compiled.steps.length,
    async profile() {
      const times = compiled.steps.map(() => 0);
      let profiled = true;
      for (let i = 0; i < 8; i++) {
        const batch = await compiled.run(true);
        if (!batch.perKernelGpuMs) {
          profiled = false;
          break;
        }
        batch.perKernelGpuMs.forEach((ms, j) => (times[j]! += ms / 8));
      }
      return compiled.steps.map((s, i) => ({
        source: s.wgsl,
        grid: s.workgroups,
        origin: compiled.origins[i]!,
        wg: s.wgsl.match(/@workgroup_size\(([^)]+)/)?.[1],
        ms: profiled ? times[i]! : null,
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
  tf.env().set("WEBGPU_CPU_FORWARD", false);
  tf.removeBackend("webgpu");
  const backend = new WebGPUBackend(device, device.adapterInfo);
  tf.registerBackend("webgpu", () => backend);
  if (!(await tf.setBackend("webgpu")) || tf.backend() !== backend) throw Error("TFJS WebGPU unavailable");
  const warmups = 8,
    rounds = 40;
  if (!crossOriginIsolated) throw Error("High resolution timers unavailable");
  const results = [];
  const shaders: string[] = [];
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
    const runners = [];
    for (const label of ["tfjs", "agent"] as const) {
      const start = performance.now();
      const runner = label === "tfjs" ? tensorflow(backend, name, inputs) : await tensorscript(ctx, name, inputs);
      await runner.submit();
      await device.queue.onSubmittedWorkDone();
      const firstMs = performance.now() - start;
      const error = verify(await runner.read(), expected, name + "/" + label);
      runner.release();
      runners.push({ label, runner, firstMs, error, times: [] as number[] });
    }
    // Alternate first position within each pair of rounds.
    const reversed = [...runners].reverse();
    for (let i = -warmups; i < rounds; i++) {
      for (const { runner, times } of i % 2 === 0 ? runners : reversed) {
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
      const profile = (await runner.profile?.())?.map(({ source, ...info }) => {
        let shader = shaders.indexOf(source);
        if (shader === -1) shader = shaders.push(source) - 1;
        return { ...info, shader };
      });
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
  return { info, settings, warmups, rounds, results, shaders };
}
