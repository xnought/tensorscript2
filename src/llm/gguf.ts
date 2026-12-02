/**
 * Zero-dependency streaming GGUF v3 parser + Q4_0 / Q4_1 / Q6_K weight repacker for WebGPU.
 *
 * Key properties for 30B+ MoE models under <20 GB RAM:
 * - Supports `GgufSource` range-reading (HTTP Range in browser, file descriptor in Node)
 *   so 17 GB GGUFs stream tensor-by-tensor directly to WebGPU (<250 MB peak JS heap!).
 * - Packs per-block scales (and Q4_1 mins) as compact f16 pairs inside `Uint32Array`
 *   (decoded in WGSL via core `unpack2x16float`), cutting scale VRAM & bandwidth in HALF (~1.9 GB saved on 30B!).
 */

export const enum GgmlType {
  F32 = 0,
  F16 = 1,
  Q4_0 = 2,
  Q4_1 = 3,
  Q8_0 = 8,
  Q6_K = 14,
}

export interface GgufTensorInfo {
  readonly name: string;
  readonly dims: readonly number[]; // GGML order: [ne0 (cols/in), ne1 (rows/out), ne2 (experts)...]
  readonly type: GgmlType;
  readonly offset: number; // byte offset relative to dataStart
  readonly byteLength: number;
}

/** Random-access byte source for streaming arbitrarily large (>4 GB) GGUF files. */
export interface GgufSource {
  readonly byteLength: number;
  readRange(offset: number, length: number): Promise<Uint8Array>;
}

export interface GgufFile {
  readonly version: number;
  readonly metadata: ReadonlyMap<string, unknown>;
  readonly tensors: ReadonlyMap<string, GgufTensorInfo>;
  readonly dataStart: number;
  readonly source: GgufSource;
  /** Present only when constructed synchronously from an in-memory Uint8Array. */
  readonly bytes?: Uint8Array;
}

export interface PackedQ4Tensor {
  /** Packed 4-bit weights: 8 nibbles per u32, 4 u32s (32 weights) per block, 16-byte aligned for vec4<u32> */
  readonly quants: Uint32Array;
  /** Per-block (32 weights) f16 scales packed 2-per-u32 (read via WGSL `unpack2x16float`) */
  readonly scalesU32: Uint32Array;
  /** Optional per-block f16 mins packed 2-per-u32 (only for Q4_1; null for Q4_0 where zero-point is -8) */
  readonly minsU32: Uint32Array | null;
  readonly isQ4_1: boolean;
  readonly numBlocks: number;
}

const textDecoder = new TextDecoder("utf-8");

/** Exact IEEE-754 binary16 (f16) -> f32 conversion. */
export function f16ToF32(h: number): number {
  const s = (h >>> 15) & 1;
  const e = (h >>> 10) & 0x1f;
  const m = h & 0x3ff;
  if (e === 0) {
    if (m === 0) return s ? -0.0 : 0.0;
    return (s ? -1 : 1) * Math.pow(2, -14) * (m / 1024);
  }
  if (e === 31) {
    return m === 0 ? (s ? -Infinity : Infinity) : NaN;
  }
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + m / 1024);
}

const _f32Tmp = new Float32Array(1);
const _u32Tmp = new Uint32Array(_f32Tmp.buffer);

/** IEEE-754 f32 -> binary16 (u16 bits) conversion (round-to-nearest-even). */
export function f32ToF16(val: number): number {
  _f32Tmp[0] = val;
  const x = _u32Tmp[0]!;
  const sign = (x >>> 16) & 0x8000;
  const exp = ((x >>> 23) & 0xff) - 127 + 15;
  const mant = x & 0x007fffff;
  if (exp >= 31) return sign | 0x7c00;
  if (exp < -10) return sign;
  // Round to nearest, ties to even (IEEE 754, what torch `.half()` does). Subnormals shift the
  // implicit leading 1 into the mantissa first. Adding the rounded mantissa to the exponent bits
  // lets a mantissa overflow carry into the exponent (and into infinity at the top).
  const full = exp <= 0 ? mant | 0x00800000 : mant;
  const shift = exp <= 0 ? 14 - exp : 13;
  let m = full >>> shift;
  const rem = full & ((1 << shift) - 1);
  const half = 1 << (shift - 1);
  if (rem > half || (rem === half && (m & 1) === 1)) m++;
  return sign | (((exp <= 0 ? 0 : exp) << 10) + m);
}

/** Precomputed 65536-entry f16 -> f32 lookup table for Q6_K row dequantization. */
const F16_LUT = new Float32Array(65536);
for (let i = 0; i < 65536; i++) F16_LUT[i] = f16ToF32(i);

export function createMemoryGgufSource(bytes: Uint8Array): GgufSource {
  return {
    byteLength: bytes.byteLength,
    async readRange(offset: number, length: number): Promise<Uint8Array> {
      return bytes.subarray(offset, offset + length);
    },
  };
}

/** Create an HTTP Range-based GgufSource (for streaming 17+ GB GGUFs in browser with <250MB JS heap). */
export async function createUrlGgufSource(url: string): Promise<GgufSource> {
  // Probe size with a 1-byte Range GET (with cache: "no-store") instead of HEAD,
  // avoiding browser disk-cache entry locks on multi-GB files.
  const probe = await fetch(url, {
    headers: { Range: "bytes=0-0" },
    cache: "no-store",
  });
  if (!probe.ok && probe.status !== 206) {
    throw new Error(`HTTP ${probe.status} for ${url}`);
  }
  await probe.arrayBuffer();
  let len = 0;
  const cr = probe.headers.get("Content-Range");
  if (cr) {
    const m = /\/(\d+)$/.exec(cr);
    if (m) len = Number(m[1]);
  }
  if (!len) {
    len = Number(probe.headers.get("Content-Length") ?? 0);
  }
  if (!len || !Number.isFinite(len)) {
    throw new Error(`Server did not return Content-Range or Content-Length for ${url}`);
  }
  const fetchChunk = async (offset: number, length: number): Promise<Uint8Array> => {
    const end = offset + length - 1;
    let lastErr: unknown;
    for (let attempt = 0; attempt < 4; attempt++) {
      try {
        const res = await fetch(url, {
          headers: { Range: `bytes=${offset}-${end}` },
          cache: "no-store",
        });
        if (!res.ok && res.status !== 206) {
          throw new Error(`HTTP ${res.status} reading range ${offset}-${end} of ${url}`);
        }
        return new Uint8Array(await res.arrayBuffer());
      } catch (err) {
        lastErr = err;
        await new Promise((r) => setTimeout(r, 100 * (attempt + 1)));
      }
    }
    throw lastErr;
  };

  const MAX_CHUNK = 64 * 1024 * 1024; // 64 MiB max per Range request for cross-browser reliability
  return {
    byteLength: len,
    async readRange(offset: number, length: number): Promise<Uint8Array> {
      if (length <= MAX_CHUNK) {
        return fetchChunk(offset, length);
      }
      const out = new Uint8Array(length);
      let done = 0;
      while (done < length) {
        const chunkLen = Math.min(MAX_CHUNK, length - done);
        const part = await fetchChunk(offset + done, chunkLen);
        out.set(part, done);
        done += part.byteLength;
      }
      return out;
    },
  };
}

function ggmlTensorByteLength(type: GgmlType, numElements: number): number {
  switch (type) {
    case GgmlType.F32:
      return numElements * 4;
    case GgmlType.F16:
      return numElements * 2;
    case GgmlType.Q4_0:
      return (numElements / 32) * 18;
    case GgmlType.Q4_1:
      return (numElements / 32) * 20;
    case GgmlType.Q8_0:
      return (numElements / 32) * 34;
    case GgmlType.Q6_K:
      return (numElements / 256) * 210;
    default:
      throw new Error(`[gguf] Unsupported GGML tensor type: ${type}`);
  }
}

function parseGgufHeaderBytes(bytes: Uint8Array, source: GgufSource, fullBytes?: Uint8Array): GgufFile {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let off = 0;

  const magic = textDecoder.decode(bytes.subarray(0, 4));
  if (magic !== "GGUF") throw new Error(`[gguf] Invalid magic: ${magic}`);
  off += 4;

  const version = view.getUint32(off, true);
  off += 4;
  const tensorCount = Number(view.getBigUint64(off, true));
  off += 8;
  const kvCount = Number(view.getBigUint64(off, true));
  off += 8;

  const readStr = (): string => {
    const len = Number(view.getBigUint64(off, true));
    off += 8;
    const s = textDecoder.decode(bytes.subarray(off, off + len));
    off += len;
    return s;
  };

  const readVal = (vtype: number): unknown => {
    switch (vtype) {
      case 0: { const v = view.getUint8(off); off += 1; return v; }
      case 1: { const v = view.getInt8(off); off += 1; return v; }
      case 2: { const v = view.getUint16(off, true); off += 2; return v; }
      case 3: { const v = view.getInt16(off, true); off += 2; return v; }
      case 4: { const v = view.getUint32(off, true); off += 4; return v; }
      case 5: { const v = view.getInt32(off, true); off += 4; return v; }
      case 6: { const v = view.getFloat32(off, true); off += 4; return v; }
      case 7: { const v = view.getUint8(off) !== 0; off += 1; return v; }
      case 8: return readStr();
      case 9: {
        const elemType = view.getUint32(off, true);
        off += 4;
        const len = Number(view.getBigUint64(off, true));
        off += 8;
        const arr = new Array<unknown>(len);
        for (let i = 0; i < len; i++) arr[i] = readVal(elemType);
        return arr;
      }
      case 10: { const v = Number(view.getBigUint64(off, true)); off += 8; return v; }
      case 11: { const v = Number(view.getBigInt64(off, true)); off += 8; return v; }
      case 12: { const v = view.getFloat64(off, true); off += 8; return v; }
      default:
        throw new Error(`[gguf] Unknown metadata value type ${vtype} at offset ${off}`);
    }
  };

  const metadata = new Map<string, unknown>();
  for (let i = 0; i < kvCount; i++) {
    const key = readStr();
    const vtype = view.getUint32(off, true);
    off += 4;
    metadata.set(key, readVal(vtype));
  }

  const tensors = new Map<string, GgufTensorInfo>();
  for (let i = 0; i < tensorCount; i++) {
    const name = readStr();
    const ndims = view.getUint32(off, true);
    off += 4;
    const dims: number[] = [];
    let numel = 1;
    for (let d = 0; d < ndims; d++) {
      const dim = Number(view.getBigUint64(off, true));
      off += 8;
      dims.push(dim);
      numel *= dim;
    }
    const type = view.getUint32(off, true) as GgmlType;
    off += 4;
    const offset = Number(view.getBigUint64(off, true));
    off += 8;
    const byteLength = ggmlTensorByteLength(type, numel);
    tensors.set(name, { name, dims, type, offset, byteLength });
  }

  const alignment = (metadata.get("general.alignment") as number | undefined) ?? 32;
  const dataStart = Math.ceil(off / alignment) * alignment;

  return { version, metadata, tensors, dataStart, source, bytes: fullBytes };
}

/** Parse GGUF synchronously from an in-memory buffer. */
export function parseGguf(bytes: Uint8Array): GgufFile {
  return parseGgufHeaderBytes(bytes, createMemoryGgufSource(bytes), bytes);
}

/** Parse GGUF header asynchronously from any streaming `GgufSource` (reads only first ~16 MB). */
export async function parseGgufFromSource(source: GgufSource): Promise<GgufFile> {
  let headerLen = Math.min(source.byteLength, 16 * 1024 * 1024);
  while (true) {
    try {
      const head = await source.readRange(0, headerLen);
      return parseGgufHeaderBytes(head, source);
    } catch (err) {
      if (headerLen >= source.byteLength || headerLen >= 64 * 1024 * 1024) throw err;
      headerLen = Math.min(source.byteLength, headerLen * 2);
    }
  }
}

/** Read raw bytes of a single tensor from `gguf.source`. */
export async function readTensorBytes(gguf: GgufFile, info: GgufTensorInfo): Promise<Uint8Array> {
  return gguf.source.readRange(gguf.dataStart + info.offset, info.byteLength);
}

/** Decode an F32 or F16 tensor slice to Float32Array. */
export function decodeTensorBytesAsF32(src: Uint8Array, info: GgufTensorInfo): Float32Array {
  const n = info.dims.reduce((a, b) => a * b, 1);
  const view = new DataView(src.buffer, src.byteOffset, info.byteLength);
  if (info.type === GgmlType.F32) {
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = view.getFloat32(i * 4, true);
    return out;
  }
  if (info.type === GgmlType.F16) {
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = F16_LUT[view.getUint16(i * 2, true)]!;
    return out;
  }
  throw new Error(`[gguf] decodeTensorBytesAsF32 unsupported type ${info.type} for ${info.name}`);
}

/**
 * Repack raw Q4_0 / Q4_1 tensor bytes into 16-byte-aligned `vec4<u32>` quants + f16-packed `u32` scales (+ optional mins).
 * Zero f16->f32 conversion during load: copies raw 16-bit IEEE scales directly into packed u32 pairs!
 */
export function repackQ4Bytes(src: Uint8Array, info: GgufTensorInfo): PackedQ4Tensor {
  const n = info.dims.reduce((a, b) => a * b, 1);
  const numBlocks = n / 32;
  const quants = new Uint32Array(numBlocks * 4);
  const packedPairs = Math.ceil(numBlocks / 2);
  const scalesU32 = new Uint32Array(packedPairs);
  const scalesU16 = new Uint16Array(scalesU32.buffer);
  const isQ4_1 = info.type === GgmlType.Q4_1;
  const minsU32 = isQ4_1 ? new Uint32Array(packedPairs) : null;
  const minsU16 = minsU32 ? new Uint16Array(minsU32.buffer) : null;

  const blockBytes = isQ4_1 ? 20 : 18;
  const qOff = isQ4_1 ? 4 : 2;

  for (let b = 0; b < numBlocks; b++) {
    const base = b * blockBytes;
    scalesU16[b] = src[base]! | (src[base + 1]! << 8);
    if (isQ4_1) {
      minsU16![b] = src[base + 2]! | (src[base + 3]! << 8);
    }
    const qb = base + qOff;
    const dst = b * 4;
    quants[dst + 0] =
      (src[qb + 0]! | (src[qb + 1]! << 8) | (src[qb + 2]! << 16) | (src[qb + 3]! << 24)) >>> 0;
    quants[dst + 1] =
      (src[qb + 4]! | (src[qb + 5]! << 8) | (src[qb + 6]! << 16) | (src[qb + 7]! << 24)) >>> 0;
    quants[dst + 2] =
      (src[qb + 8]! | (src[qb + 9]! << 8) | (src[qb + 10]! << 16) | (src[qb + 11]! << 24)) >>> 0;
    quants[dst + 3] =
      (src[qb + 12]! | (src[qb + 13]! << 8) | (src[qb + 14]! << 16) | (src[qb + 15]! << 24)) >>> 0;
  }

  return { quants, scalesU32, minsU32, isQ4_1, numBlocks };
}

/** Dequantize a single row (length `dim`, multiple of 32) of a GGML Q4_0 tensor to Float32Array. */
export function dequantQ4_0Row(
  src: Uint8Array,
  rowByteOffset: number,
  dim: number,
  out: Float32Array,
): void {
  const numBlocks = dim / 32;
  for (let b = 0; b < numBlocks; b++) {
    const base = rowByteOffset + b * 18;
    const d = F16_LUT[src[base]! | (src[base + 1]! << 8)]!;
    const outBase = b * 32;
    for (let j = 0; j < 16; j++) {
      const byte = src[base + 2 + j]!;
      out[outBase + j] = ((byte & 0x0f) - 8) * d;
      out[outBase + j + 16] = ((byte >> 4) - 8) * d;
    }
  }
}

/**
 * Dequantize a single row (length `dim`, multiple of 256) of a GGML Q6_K tensor to Float32Array.
 * Used for exact token embedding lookup on CPU (only 1 row = 4–8 KB per token!).
 */
export function dequantQ6KRow(
  src: Uint8Array,
  rowByteOffset: number,
  dim: number,
  out: Float32Array,
): void {
  const numSuperBlocks = dim / 256;
  for (let sb = 0; sb < numSuperBlocks; sb++) {
    const base = rowByteOffset + sb * 210;
    const qlOff = base;
    const qhOff = base + 128;
    const scOff = base + 192;
    const dBits = src[base + 208]! | (src[base + 209]! << 8);
    const d = F16_LUT[dBits]!;

    const outBase = sb * 256;
    for (let n = 0; n < 2; n++) {
      const ql = qlOff + n * 64;
      const qh = qhOff + n * 32;
      const sc = scOff + n * 8;
      const yBase = outBase + n * 128;
      for (let l = 0; l < 32; l++) {
        const is = l >> 4;
        const ql0 = src[ql + l]!;
        const ql1 = src[ql + l + 32]!;
        const qhV = src[qh + l]!;
        const q1 = ((ql0 & 0x0f) | (((qhV >> 0) & 3) << 4)) - 32;
        const q2 = ((ql1 & 0x0f) | (((qhV >> 2) & 3) << 4)) - 32;
        const q3 = ((ql0 >> 4) | (((qhV >> 4) & 3) << 4)) - 32;
        const q4 = ((ql1 >> 4) | (((qhV >> 6) & 3) << 4)) - 32;

        const sc0 = (src[sc + is + 0]! << 24) >> 24;
        const sc2 = (src[sc + is + 2]! << 24) >> 24;
        const sc4 = (src[sc + is + 4]! << 24) >> 24;
        const sc6 = (src[sc + is + 6]! << 24) >> 24;

        out[yBase + l + 0] = d * sc0 * q1;
        out[yBase + l + 32] = d * sc2 * q2;
        out[yBase + l + 64] = d * sc4 * q3;
        out[yBase + l + 96] = d * sc6 * q4;
      }
    }
  }
}

/**
 * Re-quantize a Q6_K matrix [dim, rows] into our aligned Q4_0 representation (f16-packed scales).
 */
export function convertQ6KBytesToPackedQ4(src: Uint8Array, info: GgufTensorInfo): PackedQ4Tensor {
  const dim = info.dims[0]!;
  const rows = info.dims[1]!;
  const blocksPerRow = dim / 32;
  const totalBlocks = rows * blocksPerRow;
  const quants = new Uint32Array(totalBlocks * 4);
  const scalesU32 = new Uint32Array(Math.ceil(totalBlocks / 2));
  const scalesU16 = new Uint16Array(scalesU32.buffer);

  const rowBuf = new Float32Array(dim);
  const rowBytes = (dim / 256) * 210;

  for (let r = 0; r < rows; r++) {
    dequantQ6KRow(src, r * rowBytes, dim, rowBuf);
    for (let b = 0; b < blocksPerRow; b++) {
      const bOff = b * 32;
      let amax = 0;
      for (let i = 0; i < 32; i++) {
        const a = Math.abs(rowBuf[bOff + i]!);
        if (a > amax) amax = a;
      }
      const d = amax / 7.0;
      const invD = d > 0 ? 1.0 / d : 0.0;
      const gb = r * blocksPerRow + b;
      scalesU16[gb] = f32ToF16(d);
      const dst = gb * 4;

      for (let w = 0; w < 4; w++) {
        let word = 0;
        for (let k = 0; k < 4; k++) {
          const j = w * 4 + k;
          const q0 = Math.max(0, Math.min(15, Math.round(rowBuf[bOff + j]! * invD) + 8));
          const q1 = Math.max(0, Math.min(15, Math.round(rowBuf[bOff + j + 16]! * invD) + 8));
          word |= ((q0 | (q1 << 4)) << (k * 8));
        }
        quants[dst + w] = word >>> 0;
      }
    }
  }

  return { quants, scalesU32, minsU32: null, isQ4_1: false, numBlocks: totalBlocks };
}
