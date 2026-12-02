/**
 * Zero-dependency streaming Safetensors parser & f16 weight repacker for WebGPU.
 *
 * Uses the same random-access `GgufSource` interface (`byteLength` + `readRange`)
 * so multi-GB `.safetensors` files stream tensor-by-tensor over HTTP Range (browser)
 * or `fs.readSync` (Node) with minimal JS heap usage.
 *
 * All 2D Linear and 4D Conv2D weights are packed as f16 pairs inside `Uint32Array`
 * (decoded in WGSL via core `unpack2x16float`), cutting VRAM & memory bandwidth in HALF!
 */
import { f16ToF32, f32ToF16, type GgufSource } from "../llm/gguf.js";

export type SafetensorDtype = "F16" | "F32" | "BF16" | "I32" | "I64" | "U8";

export interface SafetensorInfo {
  readonly name: string;
  readonly dtype: SafetensorDtype;
  readonly shape: readonly number[];
  readonly dataOffset: number; // byte offset relative to dataStart
  readonly byteLength: number;
}

export interface SafetensorsFile {
  readonly tensors: ReadonlyMap<string, SafetensorInfo>;
  readonly dataStart: number;
  readonly source: GgufSource;
  /** Set by containers whose tensor bytes are not at `dataStart + dataOffset` (PyTorch checkpoints). */
  readonly read?: (info: SafetensorInfo) => Promise<Uint8Array>;
}

const textDecoder = new TextDecoder("utf-8");

export async function parseSafetensorsFromSource(source: GgufSource): Promise<SafetensorsFile> {
  const lenBytes = await source.readRange(0, 8);
  const dv = new DataView(lenBytes.buffer, lenBytes.byteOffset, 8);
  const headerLen = Number(dv.getBigUint64(0, true));
  const headerBytes = await source.readRange(8, headerLen);
  const raw = JSON.parse(textDecoder.decode(headerBytes)) as Record<
    string,
    { dtype?: SafetensorDtype; shape?: number[]; data_offsets?: [number, number] }
  >;

  const tensors = new Map<string, SafetensorInfo>();
  for (const [name, entry] of Object.entries(raw)) {
    if (name === "__metadata__" || !entry.dtype || !entry.shape || !entry.data_offsets) continue;
    const [start, end] = entry.data_offsets;
    tensors.set(name, {
      name,
      dtype: entry.dtype,
      shape: entry.shape,
      dataOffset: start,
      byteLength: end - start,
    });
  }
  return { tensors, dataStart: 8 + headerLen, source };
}

export async function readSafetensorBytes(
  file: SafetensorsFile,
  info: SafetensorInfo,
): Promise<Uint8Array> {
  if (file.read) return file.read(info);
  return file.source.readRange(file.dataStart + info.dataOffset, info.byteLength);
}

/** Decode any F16 or F32 safetensor into Float32Array (for 1D biases, norms, embeddings). */
export function decodeSafetensorF32(raw: Uint8Array, info: SafetensorInfo): Float32Array {
  const count = info.shape.reduce((a, b) => a * b, 1);
  if (info.dtype === "F32") {
    if (raw.byteOffset % 4 === 0) {
      return new Float32Array(raw.buffer, raw.byteOffset, count).slice();
    }
    const copy = raw.slice();
    return new Float32Array(copy.buffer, 0, count);
  }
  if (info.dtype === "F16") {
    const out = new Float32Array(count);
    const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
    for (let i = 0; i < count; i++) {
      out[i] = f16ToF32(dv.getUint16(i * 2, true));
    }
    return out;
  }
  throw new Error(`[safetensors] Unsupported dtype ${info.dtype} for ${info.name}`);
}

/**
 * Pack an F16 or F32 2D weight `[outDim, inDim]` into `Uint32Array` of f16x2 pairs.
 * Each row starts on a clean `u32` boundary (`kPairs = ceil(inDim / 2)`).
 */
export function packLinearF16U32(raw: Uint8Array, info: SafetensorInfo): Uint32Array {
  const inDim = info.shape[info.shape.length - 1] ?? 0;
  const rows = info.shape.reduce((a, b) => a * b, 1) / Math.max(1, inDim);
  const kPairs = Math.ceil(inDim / 2);
  const out = new Uint32Array(rows * kPairs);

  if (info.dtype === "F16") {
    if (inDim % 2 === 0) {
      new Uint8Array(out.buffer).set(raw.subarray(0, rows * inDim * 2));
      return out;
    }
    const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
    const dstU16 = new Uint16Array(out.buffer);
    for (let r = 0; r < rows; r++) {
      const dstOff = r * kPairs * 2;
      const srcOff = r * inDim;
      for (let c = 0; c < inDim; c++) dstU16[dstOff + c] = dv.getUint16((srcOff + c) * 2, true);
    }
    return out;
  }
  if (info.dtype === "F32") {
    const f32 = decodeSafetensorF32(raw, info);
    const dstU16 = new Uint16Array(out.buffer);
    for (let r = 0; r < rows; r++) {
      const dstOff = r * kPairs * 2;
      const srcOff = r * inDim;
      for (let c = 0; c < inDim; c++) dstU16[dstOff + c] = f32ToF16(f32[srcOff + c]!);
    }
    return out;
  }
  throw new Error(`[safetensors] Unsupported dtype ${info.dtype} for ${info.name}`);
}

/** A tensor's values as f16 bits: a zero-copy view when the file already stores F16, else converted. */
export function f16ViewOf(raw: Uint8Array, info: SafetensorInfo): Uint16Array {
  const count = info.shape.reduce((a, b) => a * b, 1);
  if (info.dtype === "F16") {
    if (raw.byteOffset % 2 === 0) return new Uint16Array(raw.buffer, raw.byteOffset, count);
    return new Uint16Array(raw.slice().buffer, 0, count);
  }
  const f32 = decodeSafetensorF32(raw, info);
  const out = new Uint16Array(count);
  for (let i = 0; i < count; i++) out[i] = f32ToF16(f32[i]!);
  return out;
}

/**
 * Arrange a row-major f16 weight `[N, K]` in the order the tiled GEMM consumes it:
 * `[ceil(N / 128) column tiles][K padded to a multiple of 16][128 columns]`, zero padded.
 * Thread x of a workgroup then reads its 8 output columns for one k as a single `vec4<u32>`.
 */
export function packLinearTiledF16U32(f16: Uint16Array, N: number, K: number): Uint32Array {
  const colTiles = Math.ceil(N / 128);
  const kPadded = Math.ceil(K / 16) * 16;
  const out = new Uint16Array(colTiles * kPadded * 128);
  // This is a blocked transpose: walk k in blocks of 64 so each pass reads 64 contiguous values
  // per row and writes inside one 16 KB block of the output (a naive row-at-a-time loop strides
  // through the whole tile and is several times slower on multi-GB models).
  const KB = 64;
  for (let tile = 0; tile < colTiles; tile++) {
    const n0 = tile * 128;
    const nEnd = Math.min(N, n0 + 128);
    const tileBase = tile * kPadded * 128;
    for (let k0 = 0; k0 < K; k0 += KB) {
      const kEnd = Math.min(K, k0 + KB);
      for (let n = n0; n < nEnd; n++) {
        const row = n * K;
        let dst = tileBase + k0 * 128 + (n - n0);
        for (let k = k0; k < kEnd; k++, dst += 128) out[dst] = f16[row + k]!;
      }
    }
  }
  return new Uint32Array(out.buffer);
}

/**
 * Repack a PyTorch Conv2D weight `[C_out, C_in, kH, kW]` (OIHW) into NHWC-friendly
 * `[C_out, kH, kW, C_in]` (OHWI) packed as f16x2 pairs in `Uint32Array`!
 * Each output channel row has `K_pad = ceil(kH * kW * C_in / 2) * 2` f16 elements
 * so every row starts on a clean `u32` boundary!
 */
export function packConv2dOhwiF16U32(
  raw: Uint8Array,
  info: SafetensorInfo,
): { packed: Uint32Array; kDim: number; kPairs: number } {
  if (info.shape.length !== 4) {
    throw new Error(`[safetensors] Expected 4D conv weight for ${info.name}, got ${info.shape}`);
  }
  const [cOut, cIn, kH, kW] = info.shape as [number, number, number, number];
  const kDim = kH * kW * cIn;
  const kPairs = Math.ceil(kDim / 2);
  const packed = new Uint32Array(cOut * kPairs);
  const dstU16 = new Uint16Array(packed.buffer);

  if (info.dtype === "F16") {
    const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
    for (let o = 0; o < cOut; o++) {
      const dstRow = o * kPairs * 2;
      const srcBaseO = o * cIn * kH * kW;
      for (let ky = 0; ky < kH; ky++) {
        for (let kx = 0; kx < kW; kx++) {
          const dstOff = dstRow + (ky * kW + kx) * cIn;
          for (let ci = 0; ci < cIn; ci++) {
            const srcIdx = srcBaseO + (ci * kH + ky) * kW + kx;
            dstU16[dstOff + ci] = dv.getUint16(srcIdx * 2, true);
          }
        }
      }
    }
    return { packed, kDim, kPairs };
  }

  if (info.dtype === "F32") {
    const f32 = decodeSafetensorF32(raw, info);
    for (let o = 0; o < cOut; o++) {
      const dstRow = o * kPairs * 2;
      const srcBaseO = o * cIn * kH * kW;
      for (let ky = 0; ky < kH; ky++) {
        for (let kx = 0; kx < kW; kx++) {
          const dstOff = dstRow + (ky * kW + kx) * cIn;
          for (let ci = 0; ci < cIn; ci++) {
            const srcIdx = srcBaseO + (ci * kH + ky) * kW + kx;
            dstU16[dstOff + ci] = f32ToF16(f32[srcIdx]!);
          }
        }
      }
    }
    return { packed, kDim, kPairs };
  }

  throw new Error(`[safetensors] Unsupported conv dtype ${info.dtype} for ${info.name}`);
}
