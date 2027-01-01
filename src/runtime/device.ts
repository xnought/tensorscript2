import { BufferPool } from "./bufferPool.js";
import { DebugTracker } from "./debug.js";
import { Executor } from "./executor.js";

export interface RuntimeContext {
  device: GPUDevice;
  /** Retain GPU + GPUAdapter references so native WebGPU bindings (Dawn) don't GC the instance! */
  readonly _keepAlive?: { gpu?: GPU; adapter?: GPUAdapter };
  hasTimestampQuery: boolean;
  hasF16: boolean;
  hasSubgroups: boolean;
  maxStorageBuffersPerShader: number;
  maxWorkgroupSizeX: number;
  maxWorkgroupsPerDimension: number;
  bufferPool: BufferPool;
  executor: Executor;
  debug: DebugTracker;
  destroy(): void;
}

let defaultContext: RuntimeContext | null = null;

export interface InitOptions {
  /** Pool buffers ≥1 MiB in 256-byte increments for fixed-shape workloads. */
  compactLargeBuffers?: boolean;
  /** Override max storage buffers per shader (useful to test WebGPU's portable minimum of 8). */
  maxStorageBuffersPerShader?: number;
  /** Opt-in to WebGPU timestamp-query feature. */
  enableTimestamps?: boolean;
  /** Opt-in to WebGPU shader-f16 feature. */
  enableF16?: boolean;
  /** Pass an already-created GPUDevice (e.g. from browser app). */
  device?: GPUDevice;
}

/**
 * Initialize WebGPU in either Browser (`navigator.gpu`) or Node.js (`webgpu` Dawn bindings).
 */
export async function initWebGPU(options: InitOptions = {}): Promise<RuntimeContext> {
  let device = options.device;
  let gpuRef: GPU | undefined;
  let adapterRef: GPUAdapter | undefined;

  if (!device) {
    let gpu: GPU | undefined = (globalThis as { navigator?: { gpu?: GPU } }).navigator?.gpu;

    if (!gpu) {
      if (typeof window !== "undefined") {
        throw new Error(
          "WebGPU is not available in this browser (navigator.gpu is undefined). Open via http://localhost:5173 in Chrome, Edge, or Safari 18+ with WebGPU enabled.",
        );
      }
      // Dynamic import keeps the core bundle browser-clean when bundled by Vite/esbuild.
      const modName = "webgpu";
      const webgpuMod = await import(/* @vite-ignore */ modName);
      if (webgpuMod.globals) {
        Object.assign(globalThis, webgpuMod.globals);
      }
      gpu = webgpuMod.create([]) as GPU;
    }
    gpuRef = gpu;

    const adapter =
      (await gpu.requestAdapter({ powerPreference: "high-performance" })) ??
      (await gpu.requestAdapter());
    if (!adapter) {
      throw new Error("WebGPU adapter not available.");
    }
    adapterRef = adapter;

    const requiredFeatures: GPUFeatureName[] = [];
    if ((options.enableTimestamps ?? true) && adapter.features.has("timestamp-query")) {
      requiredFeatures.push("timestamp-query");
    }
    if (options.enableF16 && adapter.features.has("shader-f16")) {
      requiredFeatures.push("shader-f16");
    }
    // Only enable subgroup shuffle-down reductions when hardware guarantees >= 16-lane subgroups
    // (Apple Metal = 32, NVIDIA = 32, AMD = 32/64; safely falls back to smem tree on 4/8-lane or unknown GPUs).
    const minSg = (adapter.info as { subgroupMinSize?: number } | undefined)?.subgroupMinSize ?? 0;
    if (adapter.features.has("subgroups" as GPUFeatureName) && minSg >= 16) {
      requiredFeatures.push("subgroups" as GPUFeatureName);
    }

    const requiredLimits: Record<string, number> = {
      maxBufferSize: adapter.limits.maxBufferSize,
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxComputeWorkgroupStorageSize: adapter.limits.maxComputeWorkgroupStorageSize,
    };

    try {
      device = await adapter.requestDevice({
        requiredFeatures: requiredFeatures.length > 0 ? requiredFeatures : undefined,
        requiredLimits,
      });
    } catch {
      try {
        device = await adapter.requestDevice({ requiredLimits });
      } catch {
        device = await adapter.requestDevice();
      }
    }
  }

  const hasTimestampQuery = device.features.has("timestamp-query");
  const hasF16 = device.features.has("shader-f16");
  const hasSubgroups = device.features.has("subgroups" as GPUFeatureName);
  const maxStorageBuffersPerShader =
    options.maxStorageBuffersPerShader ??
    Math.min(8, device.limits.maxStorageBuffersPerShaderStage);

  const bufferPool = new BufferPool(device, options.compactLargeBuffers);
  const executor = new Executor(device, hasTimestampQuery);
  const debug = new DebugTracker();

  const ctx: RuntimeContext = {
    device,
    _keepAlive: { gpu: gpuRef, adapter: adapterRef },
    hasTimestampQuery,
    hasF16,
    hasSubgroups,
    maxStorageBuffersPerShader,
    maxWorkgroupSizeX: device.limits.maxComputeWorkgroupSizeX,
    maxWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
    bufferPool,
    executor,
    debug,
    destroy() {
      bufferPool.destroyAll();
      executor.clearCache();
      device!.destroy();
      if (defaultContext === ctx) defaultContext = null;
    },
  };

  defaultContext = ctx;
  return ctx;
}

export function getContext(): RuntimeContext {
  if (!defaultContext) {
    throw new Error("WebGPU not initialized. Call `await initWebGPU()` first.");
  }
  return defaultContext;
}

export function setContext(ctx: RuntimeContext): void {
  defaultContext = ctx;
}
