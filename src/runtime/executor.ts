import type { ManagedBuffer } from "./bufferPool.js";

export interface DispatchSpec {
  /** Stable cache key for this shader (typically canonical WGSL or kernel AST key). */
  key: string;
  /** WGSL source code with `@compute ... fn main(...)`. */
  wgsl: string;
  /** Ordered storage buffers bound to @group(0) @binding(0..N-1). */
  buffers: ManagedBuffer[];
  /** Optional uniform buffer bound right after storage buffers. */
  uniformBuffer?: ManagedBuffer;
  /** Workgroup dispatch grid [x, y, z]. */
  workgroups: [number, number, number];
  /** Optional label for debugging/profiling. */
  label?: string;
}

export interface ExecutorStats {
  pipelineCacheHits: number;
  pipelineCacheMisses: number;
  totalDispatches: number;
  totalSubmissions: number;
  cachedPipelines: number;
}

export interface BatchResult {
  dispatches: number;
  /** Total GPU execution time in ms across all passes in the batch, if timestamp queries were enabled. */
  gpuTimeMs?: number;
  /** Per-kernel GPU time in ms (same length as dispatches) when timestamp queries were enabled. */
  perKernelGpuMs?: number[];
  /** True for each dispatch that triggered a pipeline cache miss (cold compile). */
  coldFlags: boolean[];
}

/**
 * Caches GPUComputePipelines and batches an entire kernel schedule into a single
 * GPUCommandEncoder + queue.submit().
 */
export class Executor {
  private readonly pipelines = new Map<string, GPUComputePipeline>();
  private readonly bindGroupCache = new Map<string, GPUBindGroup>();
  private readonly bufferIds = new WeakMap<GPUBuffer, number>();
  private readonly tsPool = new Map<
    number,
    { querySet: GPUQuerySet; resolveBuf: GPUBuffer; readBuf: GPUBuffer }[]
  >();
  private nextBufId = 1;
  private cacheHits = 0;
  private cacheMisses = 0;
  private totalDispatches = 0;
  private totalSubmissions = 0;

  constructor(
    private readonly device: GPUDevice,
    private readonly hasTimestampQuery: boolean,
  ) {}

  private getBufId(buf: GPUBuffer): number {
    let id = this.bufferIds.get(buf);
    if (id === undefined) {
      id = this.nextBufId++;
      this.bufferIds.set(buf, id);
    }
    return id;
  }

  private getOrCreateBindGroup(
    key: string,
    pipeline: GPUComputePipeline,
    spec: DispatchSpec,
  ): GPUBindGroup {
    let bgKey = key;
    for (let i = 0; i < spec.buffers.length; i++) {
      bgKey += `|${this.getBufId(spec.buffers[i]!.gpuBuffer)}`;
    }
    if (spec.uniformBuffer) {
      bgKey += `|u${this.getBufId(spec.uniformBuffer.gpuBuffer)}`;
    }
    const cached = this.bindGroupCache.get(bgKey);
    if (cached) return cached;

    const entries: GPUBindGroupEntry[] = spec.buffers.map((b, idx) => ({
      binding: idx,
      resource: { buffer: b.gpuBuffer },
    }));
    if (spec.uniformBuffer) {
      entries.push({
        binding: spec.buffers.length,
        resource: { buffer: spec.uniformBuffer.gpuBuffer },
      });
    }
    const bg = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries,
    });
    // Cap bind group cache size to avoid unbounded growth
    if (this.bindGroupCache.size > 4096) this.bindGroupCache.clear();
    this.bindGroupCache.set(bgKey, bg);
    return bg;
  }

  getOrCreatePipeline(key: string, wgsl: string, label?: string): GPUComputePipeline {
    const existing = this.pipelines.get(key);
    if (existing) {
      this.cacheHits++;
      return existing;
    }
    this.cacheMisses++;
    const module = this.device.createShaderModule({ code: wgsl, label });
    const pipeline = this.device.createComputePipeline({
      label,
      layout: "auto",
      compute: { module, entryPoint: "main" },
    });
    this.pipelines.set(key, pipeline);
    return pipeline;
  }

  /**
   * Execute a list of dispatches in a single GPUCommandEncoder submission.
   * When `profileGpu` is true and `timestamp-query` is supported, measures exact GPU time.
   */
  async runBatch(dispatches: DispatchSpec[], profileGpu = false): Promise<BatchResult> {
    if (dispatches.length === 0) return { dispatches: 0, coldFlags: [] };

    const useTimestamps =
      profileGpu && this.hasTimestampQuery && dispatches.length * 2 <= 4096;
    const queryCount = useTimestamps ? dispatches.length * 2 : 0;
    let tsEntry:
      | { querySet: GPUQuerySet; resolveBuf: GPUBuffer; readBuf: GPUBuffer }
      | undefined;

    if (useTimestamps) {
      const list = this.tsPool.get(queryCount);
      if (list && list.length > 0) {
        tsEntry = list.pop()!;
      } else {
        const byteSize = queryCount * 8;
        tsEntry = {
          querySet: this.device.createQuerySet({ type: "timestamp", count: queryCount }),
          resolveBuf: this.device.createBuffer({
            size: byteSize,
            usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
          }),
          readBuf: this.device.createBuffer({
            size: byteSize,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
          }),
        };
      }
    }
    const querySet = tsEntry?.querySet;
    const resolveBuf = tsEntry?.resolveBuf;
    const readBuf = tsEntry?.readBuf;

    const encoder = this.device.createCommandEncoder();
    const coldFlags: boolean[] = [];

    try {
      if (useTimestamps && querySet) {
        for (let i = 0; i < dispatches.length; i++) {
          const spec = dispatches[i]!;
          coldFlags.push(!this.pipelines.has(spec.key));
          const pipeline = this.getOrCreatePipeline(spec.key, spec.wgsl, spec.label);
          const bindGroup = this.getOrCreateBindGroup(spec.key, pipeline, spec);
          const pass = encoder.beginComputePass({
            timestampWrites: {
              querySet,
              beginningOfPassWriteIndex: i * 2,
              endOfPassWriteIndex: i * 2 + 1,
            },
          });
          pass.setPipeline(pipeline);
          pass.setBindGroup(0, bindGroup);
          pass.dispatchWorkgroups(spec.workgroups[0], spec.workgroups[1], spec.workgroups[2]);
          pass.end();
          this.totalDispatches++;
        }
      } else {
        // Fast path: encode all dispatches in ONE compute pass (zero per-dispatch pass transitions!)
        const pass = encoder.beginComputePass();
        for (let i = 0; i < dispatches.length; i++) {
          const spec = dispatches[i]!;
          coldFlags.push(!this.pipelines.has(spec.key));
          const pipeline = this.getOrCreatePipeline(spec.key, spec.wgsl, spec.label);
          const bindGroup = this.getOrCreateBindGroup(spec.key, pipeline, spec);
          pass.setPipeline(pipeline);
          pass.setBindGroup(0, bindGroup);
          pass.dispatchWorkgroups(spec.workgroups[0], spec.workgroups[1], spec.workgroups[2]);
          this.totalDispatches++;
        }
        pass.end();
      }
    } catch (err) {
      if (tsEntry) {
        tsEntry.querySet.destroy();
        tsEntry.resolveBuf.destroy();
        tsEntry.readBuf.destroy();
      }
      throw err;
    }

    if (useTimestamps && querySet && resolveBuf && readBuf) {
      encoder.resolveQuerySet(querySet, 0, queryCount, resolveBuf, 0);
      encoder.copyBufferToBuffer(resolveBuf, 0, readBuf, 0, queryCount * 8);
    }

    this.device.queue.submit([encoder.finish()]);
    this.totalSubmissions++;

    let gpuTimeMs: number | undefined;
    let perKernelGpuMs: number[] | undefined;
    if (useTimestamps && tsEntry && readBuf) {
      let ok = false;
      try {
        await readBuf.mapAsync(GPUMapMode.READ);
        const times = new BigInt64Array(readBuf.getMappedRange().slice(0));
        readBuf.unmap();
        ok = true;
        let totalNs = 0n;
        perKernelGpuMs = [];
        for (let i = 0; i < dispatches.length; i++) {
          const dt = times[i * 2 + 1]! - times[i * 2]!;
          totalNs += dt;
          perKernelGpuMs.push(Number(dt) / 1e6);
        }
        gpuTimeMs = Number(totalNs) / 1e6;
      } catch {
        // Non-fatal: skip GPU timing for this batch if timestamp readback fails transiently
        gpuTimeMs = undefined;
        perKernelGpuMs = undefined;
      } finally {
        if (ok) {
          let list = this.tsPool.get(queryCount);
          if (!list) {
            list = [];
            this.tsPool.set(queryCount, list);
          }
          list.push(tsEntry);
        } else {
          tsEntry.querySet.destroy();
          tsEntry.resolveBuf.destroy();
          tsEntry.readBuf.destroy();
        }
      }
    }

    return { dispatches: dispatches.length, gpuTimeMs, perKernelGpuMs, coldFlags };
  }

  async sync(): Promise<void> {
    await this.device.queue.onSubmittedWorkDone();
  }

  getStats(): ExecutorStats {
    return {
      pipelineCacheHits: this.cacheHits,
      pipelineCacheMisses: this.cacheMisses,
      totalDispatches: this.totalDispatches,
      totalSubmissions: this.totalSubmissions,
      cachedPipelines: this.pipelines.size,
    };
  }

  resetStats(): void {
    this.cacheHits = 0;
    this.cacheMisses = 0;
    this.totalDispatches = 0;
    this.totalSubmissions = 0;
  }

  clearCache(): void {
    this.pipelines.clear();
    this.bindGroupCache.clear();
    for (const list of this.tsPool.values()) {
      for (const e of list) {
        e.querySet.destroy();
        e.resolveBuf.destroy();
        e.readBuf.destroy();
      }
    }
    this.tsPool.clear();
  }
}
