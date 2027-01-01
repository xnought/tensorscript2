export interface PoolStats {
  allocations: number;
  poolHits: number;
  poolMisses: number;
  activeBuffers: number;
  pooledBuffers: number;
  activeBytes: number;
  peakActiveBytes: number;
}

const storageUsage = () =>
  GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
const uniformUsage = () => GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
const readbackUsage = () => GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST;

function roundUp4(n: number): number {
  return Math.max(4, (n + 3) & ~3);
}

/** Bucket sizes to powers of 2 (min 16 bytes) for high reuse on intermediate buffers. */
function bucketSize(bytes: number): number {
  const min = Math.max(16, roundUp4(bytes));
  let b = 16;
  while (b < min) b *= 2;
  return b;
}

export interface ManagedBuffer {
  readonly gpuBuffer: GPUBuffer;
  readonly byteLength: number;
  readonly bucketBytes: number;
  readonly usage: number;
  readonly destroyOnRelease?: boolean;
  refCount: number;
  released: boolean;
}

/**
 * Size-bucketed GPUBuffer pool with leak/accounting metrics.
 */
export class BufferPool {
  private readonly freeLists = new Map<string, ManagedBuffer[]>();
  private readonly allActive = new Set<ManagedBuffer>();
  private allocations = 0;
  private poolHits = 0;
  private poolMisses = 0;
  private activeBytes = 0;
  private peakActiveBytes = 0;

  constructor(private readonly device: GPUDevice, private readonly compactLargeBuffers = false) {}

  private key(usage: number, bucketBytes: number): string {
    return `${usage}:${bucketBytes}`;
  }

  acquire(byteLength: number, usage: number = storageUsage()): ManagedBuffer {
    const reqBytes = roundUp4(byteLength);
    // Large recurrent training shapes have stable sizes. Avoid rounding
    // matrices and Adam moments up to the next power of two in that case.
    const bBytes = this.compactLargeBuffers && reqBytes >= 1024 ** 2
      ? Math.ceil(reqBytes / 256) * 256
      : bucketSize(reqBytes);
    const k = this.key(usage, bBytes);
    const list = this.freeLists.get(k);

    let buf: ManagedBuffer;
    if (list && list.length > 0) {
      buf = list.pop()!;
      buf.released = false;
      buf.refCount = 1;
      this.poolHits++;
    } else {
      const gpuBuffer = this.device.createBuffer({
        size: bBytes,
        usage,
      });
      buf = {
        gpuBuffer,
        byteLength: reqBytes,
        bucketBytes: bBytes,
        usage,
        refCount: 1,
        released: false,
      };
      this.poolMisses++;
      this.allocations++;
    }

    this.allActive.add(buf);
    this.activeBytes += buf.bucketBytes;
    if (this.activeBytes > this.peakActiveBytes) {
      this.peakActiveBytes = this.activeBytes;
    }
    return buf;
  }

  acquireStorage(byteLength: number): ManagedBuffer {
    return this.acquire(byteLength, storageUsage());
  }

  /**
   * Allocate an exact 256-byte-aligned storage buffer (no power-of-2 bloat!) that
   * immediately destroys its underlying GPUBuffer on `release()`.
   * Essential for multi-GB LLM weight matrices (saves ~4.5+ GiB VRAM on 30B MoE!).
   */
  acquireExactStorage(byteLength: number): ManagedBuffer {
    const reqBytes = roundUp4(byteLength);
    const alignedBytes = Math.max(256, Math.ceil(reqBytes / 256) * 256);
    const usage = storageUsage();
    const gpuBuffer = this.device.createBuffer({
      size: alignedBytes,
      usage,
    });
    const buf: ManagedBuffer = {
      gpuBuffer,
      byteLength: reqBytes,
      bucketBytes: alignedBytes,
      usage,
      destroyOnRelease: true,
      refCount: 1,
      released: false,
    };
    this.poolMisses++;
    this.allocations++;
    this.allActive.add(buf);
    this.activeBytes += buf.bucketBytes;
    if (this.activeBytes > this.peakActiveBytes) {
      this.peakActiveBytes = this.activeBytes;
    }
    return buf;
  }

  acquireUniform(byteLength: number): ManagedBuffer {
    return this.acquire(byteLength, uniformUsage());
  }

  retain(buf: ManagedBuffer): void {
    if (buf.released) {
      throw new Error("[BufferPool] Cannot retain an already-released buffer");
    }
    buf.refCount++;
  }

  release(buf: ManagedBuffer): void {
    if (buf.released) return;
    buf.refCount--;
    if (buf.refCount > 0) return;
    buf.released = true;
    this.allActive.delete(buf);
    this.activeBytes -= buf.bucketBytes;

    if (buf.destroyOnRelease) {
      buf.gpuBuffer.destroy();
      return;
    }

    const k = this.key(buf.usage, buf.bucketBytes);
    let list = this.freeLists.get(k);
    if (!list) {
      list = [];
      this.freeLists.set(k, list);
    }
    list.push(buf);
  }

  upload(buf: ManagedBuffer, data: ArrayBufferView): void {
    const byteLen = data.byteLength;
    if ((byteLen & 3) === 0) {
      this.device.queue.writeBuffer(
        buf.gpuBuffer,
        0,
        data.buffer,
        data.byteOffset,
        byteLen,
      );
    } else {
      const padded = new Uint8Array(roundUp4(byteLen));
      padded.set(new Uint8Array(data.buffer, data.byteOffset, byteLen));
      this.device.queue.writeBuffer(buf.gpuBuffer, 0, padded);
    }
  }

  async readFloat32(buf: ManagedBuffer, count: number): Promise<Float32Array> {
    const byteLength = count * 4;
    const copyBytes = roundUp4(byteLength);
    // Reuse pooled MAP_READ staging buffers to avoid per-frame createBuffer/destroy churn
    // (which can exhaust Chromium's WebGPU shared-memory ring and cause "Invalid buffer" mapAsync errors).
    const staging = this.acquire(copyBytes, readbackUsage());
    let ok = false;
    try {
      const encoder = this.device.createCommandEncoder();
      encoder.copyBufferToBuffer(buf.gpuBuffer, 0, staging.gpuBuffer, 0, copyBytes);
      this.device.queue.submit([encoder.finish()]);
      await staging.gpuBuffer.mapAsync(GPUMapMode.READ, 0, copyBytes);
      const copy = new Float32Array(staging.gpuBuffer.getMappedRange(0, byteLength).slice(0));
      staging.gpuBuffer.unmap();
      ok = true;
      return copy;
    } finally {
      if (ok) {
        this.release(staging);
      } else {
        // Drop broken buffer instead of returning it to the pool
        staging.released = true;
        this.allActive.delete(staging);
        this.activeBytes -= staging.bucketBytes;
        staging.gpuBuffer.destroy();
      }
    }
  }

  async readUint32(buf: ManagedBuffer, count: number): Promise<Uint32Array> {
    const byteLength = count * 4;
    const copyBytes = roundUp4(byteLength);
    const staging = this.acquire(copyBytes, readbackUsage());
    let ok = false;
    try {
      const encoder = this.device.createCommandEncoder();
      encoder.copyBufferToBuffer(buf.gpuBuffer, 0, staging.gpuBuffer, 0, copyBytes);
      this.device.queue.submit([encoder.finish()]);
      await staging.gpuBuffer.mapAsync(GPUMapMode.READ, 0, copyBytes);
      const copy = new Uint32Array(staging.gpuBuffer.getMappedRange(0, byteLength).slice(0));
      staging.gpuBuffer.unmap();
      ok = true;
      return copy;
    } finally {
      if (ok) {
        this.release(staging);
      } else {
        staging.released = true;
        this.allActive.delete(staging);
        this.activeBytes -= staging.bucketBytes;
        staging.gpuBuffer.destroy();
      }
    }
  }

  /**
   * Leak-safe scoped temp buffer helper: every buffer allocated via `alloc` is guaranteed
   * to be released in `finally`, even if an error or WebGPU validation failure occurs.
   */
  async withTempBuffers<T>(
    fn: (alloc: (byteLength: number) => ManagedBuffer) => Promise<T>,
  ): Promise<T> {
    const temps: ManagedBuffer[] = [];
    const alloc = (byteLength: number): ManagedBuffer => {
      const b = this.acquire(byteLength);
      temps.push(b);
      return b;
    };
    try {
      return await fn(alloc);
    } finally {
      for (const b of temps) this.release(b);
    }
  }

  getStats(): PoolStats {
    let pooledBuffers = 0;
    for (const list of this.freeLists.values()) pooledBuffers += list.length;
    return {
      allocations: this.allocations,
      poolHits: this.poolHits,
      poolMisses: this.poolMisses,
      activeBuffers: this.allActive.size,
      pooledBuffers,
      activeBytes: this.activeBytes,
      peakActiveBytes: this.peakActiveBytes,
    };
  }

  resetCounters(): void {
    this.allocations = 0;
    this.poolHits = 0;
    this.poolMisses = 0;
    this.peakActiveBytes = this.activeBytes;
  }

  drainPool(): void {
    for (const list of this.freeLists.values()) {
      for (const b of list) b.gpuBuffer.destroy();
    }
    this.freeLists.clear();
  }

  destroyAll(): void {
    this.drainPool();
    for (const b of this.allActive) b.gpuBuffer.destroy();
    this.allActive.clear();
    this.activeBytes = 0;
  }
}
