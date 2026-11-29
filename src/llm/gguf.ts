/**
 * Zero-dependency GGUF v3 parser + Q4_0 / Q4_1 / Q6_K weight repacker for WebGPU.
 * Works identically in Node.js (Uint8Array) and Browser (ArrayBuffer / fetch).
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

export interface GgufFile {
  readonly version: number;
  readonly metadata: ReadonlyMap<string, unknown>;
  readonly tensors: ReadonlyMap<string, GgufTensorInfo>;
  readonly dataStart: number;
  readonly bytes: Uint8Array;
}

export interface PackedQ4Tensor {
  /** Packed 4-bit weights: 8 nibbles per u32, 4 u32s (32 weights) per block, 16-byte aligned for vec4<u32> */
  readonly quants: Uint32Array;
  /** Per-block (32 weights) f32 scale */
  readonly scales: Float32Array;
  /** Optional per-block f32 min (only for Q4_1; null for Q4_0 where zero-point is -8) */
  readonly mins: Float32Array | null;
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

/** Precomputed 65536-entry f16 -> f32 lookup table for fast weight repacking. */
const F16_LUT = new Float32Array(65536);
for (let i = 0; i < 65536; i++) F16_LUT[i] = f16ToF32(i);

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

export function parseGguf(bytes: Uint8Array): GgufFile {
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

  return { version, metadata, tensors, dataStart, bytes };
}

/** Read an F32 or F16 GGUF tensor as Float32Array. */
export function readTensorAsF32(gguf: GgufFile, info: GgufTensorInfo): Float32Array {
  const start = gguf.dataStart + info.offset;
  const n = info.dims.reduce((a, b) => a * b, 1);
  const view = new DataView(gguf.bytes.buffer, gguf.bytes.byteOffset + start, info.byteLength);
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
  throw new Error(`[gguf] readTensorAsF32 unsupported type ${info.type} for ${info.name}`);
}

/**
 * Repack a Q4_0 or Q4_1 tensor into 16-byte-aligned `vec4<u32>` quants + `f32` scales (+ optional mins).
 *
 * GGML Q4_0 block layout (18 bytes -> 32 weights):
 *   bytes [0..1]: f16 scale d
 *   bytes [2..17]: 16 bytes qs; for j in 0..15:
 *     weight[j]      = ((qs[j] & 0x0F) - 8) * d
 *     weight[j + 16] = ((qs[j] >> 4)   - 8) * d
 *
 * Notice we preserve GGML's exact split-half nibble order inside each 4-u32 block so our
 * WGSL kernel unpacks weights 0..15 from low nibbles and 16..31 from high nibbles with
 * ZERO byte shuffling!
 */
export function repackQ4Tensor(gguf: GgufFile, info: GgufTensorInfo): PackedQ4Tensor {
  const start = gguf.dataStart + info.offset;
  const n = info.dims.reduce((a, b) => a * b, 1);
  const numBlocks = n / 32;
  const quants = new Uint32Array(numBlocks * 4);
  const scales = new Float32Array(numBlocks);
  const isQ4_1 = info.type === GgmlType.Q4_1;
  const mins = isQ4_1 ? new Float32Array(numBlocks) : null;

  const src = gguf.bytes;
  const blockBytes = isQ4_1 ? 20 : 18;
  const qOff = isQ4_1 ? 4 : 2;

  for (let b = 0; b < numBlocks; b++) {
    const base = start + b * blockBytes;
    const dBits = src[base]! | (src[base + 1]! << 8);
    scales[b] = F16_LUT[dBits]!;
    if (isQ4_1) {
      const mBits = src[base + 2]! | (src[base + 3]! << 8);
      mins![b] = F16_LUT[mBits]!;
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

  return { quants, scales, mins, isQ4_1, numBlocks };
}

/**
 * Dequantize a single row (length `dim`, multiple of 256) of a GGML Q6_K tensor to Float32Array.
 * Used for exact token embedding lookup on CPU (only 1 row = 4 KB per token!).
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
    const qlOff = base; // 128 bytes
    const qhOff = base + 128; // 64 bytes
    const scOff = base + 192; // 16 int8 scales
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
 * Re-quantize a Q6_K matrix [dim, vocabSize] into our aligned Q4_0 representation
 * for fast GPU `lm_head` GEMV (fits well under WebGPU's 128 MB maxStorageBufferBindingSize!).
 */
export function convertQ6KToPackedQ4(gguf: GgufFile, info: GgufTensorInfo): PackedQ4Tensor {
  const dim = info.dims[0]!;
  const rows = info.dims[1]!;
  const blocksPerRow = dim / 32;
  const totalBlocks = rows * blocksPerRow;
  const quants = new Uint32Array(totalBlocks * 4);
  const scales = new Float32Array(totalBlocks);

  const rowBuf = new Float32Array(dim);
  const rowBytes = (dim / 256) * 210;
  const start = gguf.dataStart + info.offset;

  for (let r = 0; r < rows; r++) {
    dequantQ6KRow(gguf.bytes, start + r * rowBytes, dim, rowBuf);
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
      scales[gb] = d;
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

  return { quants, scales, mins: null, isQ4_1: false, numBlocks: totalBlocks };
}
