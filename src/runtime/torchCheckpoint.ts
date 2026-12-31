/**
 * Zero-dependency reader for PyTorch checkpoints (`torch.save` zip archives: `.pt`, `.ckpt`, `.bin`).
 *
 * A checkpoint is an uncompressed zip holding `data.pkl` (a pickle describing every tensor) and
 * one raw file per tensor storage. Only the zip directory and the pickle are read up front; each
 * tensor is then fetched with a single range request, so multi-GB originals stream straight from
 * their publisher with no conversion step. The result has the same shape as a parsed safetensors
 * file, so the engines read both formats through one code path.
 */
import type { GgufSource } from "../llm/gguf.js";
import {
  parseSafetensorsFromSource,
  type SafetensorDtype,
  type SafetensorInfo,
  type SafetensorsFile,
} from "../diffusion/safetensors.js";

const utf8 = new TextDecoder("utf-8");
const latin1 = new TextDecoder("latin1");

// ---------------------------------------------------------------------------------------------
// Zip directory (stored entries only, zip64 aware)
// ---------------------------------------------------------------------------------------------

interface ZipEntry {
  readonly name: string;
  readonly size: number;
  readonly headerOffset: number;
}

const SIG_EOCD = 0x06054b50;
const SIG_EOCD64 = 0x06064b50;
const SIG_EOCD64_LOCATOR = 0x07064b50;
const SIG_CENTRAL = 0x02014b50;
const SIG_LOCAL = 0x04034b50;
const LOCAL_HEADER_BYTES = 30;
/** Bytes read past the fixed local header to cover the name and alignment padding in one request. */
const LOCAL_HEADER_SLACK = 320;

function view(bytes: Uint8Array): DataView {
  return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
}

async function readZipDirectory(source: GgufSource): Promise<Map<string, ZipEntry>> {
  const tailLen = Math.min(source.byteLength, 65536 + 22 + 20);
  const tailStart = source.byteLength - tailLen;
  const tail = await source.readRange(tailStart, tailLen);
  const tv = view(tail);
  let eocd = -1;
  for (let i = tail.length - 22; i >= 0; i--) {
    if (tv.getUint32(i, true) === SIG_EOCD) {
      eocd = i;
      break;
    }
  }
  if (eocd < 0) throw new Error("[torch] not a zip archive (no end-of-central-directory record)");
  let count = tv.getUint16(eocd + 10, true);
  let dirSize = tv.getUint32(eocd + 12, true);
  let dirOffset = tv.getUint32(eocd + 16, true);
  if (eocd >= 20 && tv.getUint32(eocd - 20, true) === SIG_EOCD64_LOCATOR) {
    const recordOffset = Number(tv.getBigUint64(eocd - 20 + 8, true));
    const record = view(await source.readRange(recordOffset, 56));
    if (record.getUint32(0, true) !== SIG_EOCD64) throw new Error("[torch] corrupt zip64 directory record");
    count = Number(record.getBigUint64(32, true));
    dirSize = Number(record.getBigUint64(40, true));
    dirOffset = Number(record.getBigUint64(48, true));
  }

  const dir = await source.readRange(dirOffset, dirSize);
  const dv = view(dir);
  const entries = new Map<string, ZipEntry>();
  let p = 0;
  for (let i = 0; i < count; i++) {
    if (dv.getUint32(p, true) !== SIG_CENTRAL) throw new Error("[torch] corrupt zip central directory");
    const method = dv.getUint16(p + 10, true);
    let size = dv.getUint32(p + 24, true);
    const nameLen = dv.getUint16(p + 28, true);
    const extraLen = dv.getUint16(p + 30, true);
    const commentLen = dv.getUint16(p + 32, true);
    let headerOffset = dv.getUint32(p + 42, true);
    const name = utf8.decode(dir.subarray(p + 46, p + 46 + nameLen));
    // Zip64 extra field: 8-byte values for whichever of (size, compressed size, offset) overflowed
    const rawCompressed = dv.getUint32(p + 20, true);
    let e = p + 46 + nameLen;
    const extraEnd = e + extraLen;
    while (e + 4 <= extraEnd) {
      const id = dv.getUint16(e, true);
      const len = dv.getUint16(e + 2, true);
      if (id === 0x0001) {
        let q = e + 4;
        if (size === 0xffffffff) {
          size = Number(dv.getBigUint64(q, true));
          q += 8;
        }
        if (rawCompressed === 0xffffffff) q += 8;
        if (headerOffset === 0xffffffff) headerOffset = Number(dv.getBigUint64(q, true));
      }
      e += 4 + len;
    }
    if (method !== 0) throw new Error(`[torch] compressed zip entry ${name} is not supported`);
    entries.set(name, { name, size, headerOffset });
    p = extraEnd + commentLen;
  }
  return entries;
}

/** Read `length` bytes starting `skip` bytes into a stored entry, fetching the local header separately for offset views. */
async function readEntry(source: GgufSource, entry: ZipEntry, skip: number, length: number): Promise<Uint8Array> {
  if (skip < 0 || length < 0 || skip + length > entry.size) {
    throw new Error(`[torch] tensor outside storage ${entry.name}`);
  }
  // A view can start hundreds of MiB into a storage. Read only its header
  // and requested slice, never the bytes between the two.
  const want = skip > 0
    ? LOCAL_HEADER_BYTES
    : Math.min(source.byteLength - entry.headerOffset, LOCAL_HEADER_BYTES + LOCAL_HEADER_SLACK + length);
  const head = await source.readRange(entry.headerOffset, want);
  const hv = view(head);
  if (hv.getUint32(0, true) !== SIG_LOCAL) throw new Error(`[torch] corrupt zip local header for ${entry.name}`);
  const dataStart = LOCAL_HEADER_BYTES + hv.getUint16(26, true) + hv.getUint16(28, true) + skip;
  if (dataStart + length <= head.byteLength) return head.subarray(dataStart, dataStart + length);
  return source.readRange(entry.headerOffset + dataStart, length);
}

// ---------------------------------------------------------------------------------------------
// Pickle (the subset torch.save emits; unknown classes become inert placeholders)
// ---------------------------------------------------------------------------------------------

interface PyGlobal {
  readonly kind: "global";
  readonly path: string;
}
interface PyStorage {
  readonly kind: "storage";
  readonly dtype: SafetensorDtype;
  readonly key: string;
}
interface PyTensor {
  readonly kind: "tensor";
  readonly storage: PyStorage;
  readonly offset: number;
  readonly shape: number[];
  readonly contiguous: boolean;
}
interface PyObject {
  readonly kind: "object";
  readonly path: string;
  state: unknown;
}

const STORAGE_DTYPES: Record<string, SafetensorDtype> = {
  "torch.FloatStorage": "F32",
  "torch.HalfStorage": "F16",
  "torch.BFloat16Storage": "BF16",
  "torch.IntStorage": "I32",
  "torch.LongStorage": "I64",
  "torch.ByteStorage": "U8",
};

const DTYPE_BYTES: Record<SafetensorDtype, number> = { F16: 2, BF16: 2, F32: 4, I32: 4, I64: 8, U8: 1 };

function isKind<T extends { kind: string }>(v: unknown, kind: T["kind"]): v is T {
  return typeof v === "object" && v !== null && (v as { kind?: string }).kind === kind;
}

function callGlobal(fn: unknown, args: unknown[]): unknown {
  const path = isKind<PyGlobal>(fn, "global") ? fn.path : "";
  if (path === "torch._utils._rebuild_tensor_v2" || path === "torch._utils._rebuild_tensor") {
    const [storage, offset, shape, stride] = args as [PyStorage, number, number[], number[]];
    let expected = 1;
    let contiguous = true;
    for (let d = shape.length - 1; d >= 0; d--) {
      if (shape[d]! > 1 && stride[d] !== expected) contiguous = false;
      expected *= shape[d]!;
    }
    return { kind: "tensor", storage, offset, shape: [...shape], contiguous } satisfies PyTensor;
  }
  if (path === "torch._utils._rebuild_parameter") return args[0];
  if (path === "collections.OrderedDict") return new Map<unknown, unknown>();
  return { kind: "object", path, state: args } satisfies PyObject;
}

function unpickle(bytes: Uint8Array): unknown {
  const dv = view(bytes);
  const MARK = Symbol("mark");
  const stack: unknown[] = [];
  const memo = new Map<number, unknown>();
  let p = 0;
  const popMark = (): unknown[] => {
    const at = stack.lastIndexOf(MARK);
    const items = stack.splice(at + 1);
    stack.pop();
    return items;
  };
  const str = (len: number, decoder: TextDecoder): string => {
    const s = decoder.decode(bytes.subarray(p, p + len));
    p += len;
    return s;
  };
  const line = (): string => {
    const end = bytes.indexOf(0x0a, p);
    const s = latin1.decode(bytes.subarray(p, end));
    p = end + 1;
    return s;
  };
  const setItems = (target: unknown, items: unknown[]): void => {
    if (!(target instanceof Map)) return;
    for (let i = 0; i < items.length; i += 2) target.set(items[i], items[i + 1]);
  };

  for (;;) {
    const op = bytes[p++]!;
    switch (op) {
      case 0x80: p += 1; break; // PROTO
      case 0x95: p += 8; break; // FRAME
      case 0x2e: return stack.pop(); // STOP
      case 0x28: stack.push(MARK); break; // MARK
      case 0x30: stack.pop(); break; // POP
      case 0x31: popMark(); break; // POP_MARK
      case 0x32: stack.push(stack[stack.length - 1]); break; // DUP
      case 0x4e: stack.push(null); break; // NONE
      case 0x88: stack.push(true); break; // NEWTRUE
      case 0x89: stack.push(false); break; // NEWFALSE
      case 0x4a: stack.push(dv.getInt32(p, true)); p += 4; break; // BININT
      case 0x4b: stack.push(bytes[p++]!); break; // BININT1
      case 0x4d: stack.push(dv.getUint16(p, true)); p += 2; break; // BININT2
      case 0x8a: { // LONG1
        const n = bytes[p++]!;
        let v = 0n;
        for (let i = n - 1; i >= 0; i--) v = (v << 8n) | BigInt(bytes[p + i]!);
        if (n > 0 && bytes[p + n - 1]! & 0x80) v -= 1n << BigInt(8 * n);
        p += n;
        stack.push(Number(v));
        break;
      }
      case 0x47: stack.push(dv.getFloat64(p, false)); p += 8; break; // BINFLOAT
      case 0x58: { const n = dv.getUint32(p, true); p += 4; stack.push(str(n, utf8)); break; } // BINUNICODE
      case 0x8c: { const n = bytes[p++]!; stack.push(str(n, utf8)); break; } // SHORT_BINUNICODE
      case 0x8d: { const n = Number(dv.getBigUint64(p, true)); p += 8; stack.push(str(n, utf8)); break; } // BINUNICODE8
      case 0x54: case 0x42: { const n = dv.getUint32(p, true); p += 4; stack.push(str(n, latin1)); break; } // BINSTRING, BINBYTES
      case 0x55: case 0x43: { const n = bytes[p++]!; stack.push(str(n, latin1)); break; } // SHORT_BINSTRING, SHORT_BINBYTES
      case 0x7d: stack.push(new Map<unknown, unknown>()); break; // EMPTY_DICT
      case 0x5d: case 0x29: case 0x8f: stack.push([]); break; // EMPTY_LIST, EMPTY_TUPLE, EMPTY_SET
      case 0x74: case 0x6c: stack.push(popMark()); break; // TUPLE, LIST
      case 0x85: stack.push(stack.splice(-1)); break; // TUPLE1
      case 0x86: stack.push(stack.splice(-2)); break; // TUPLE2
      case 0x87: stack.push(stack.splice(-3)); break; // TUPLE3
      case 0x64: { const m = new Map<unknown, unknown>(); setItems(m, popMark()); stack.push(m); break; } // DICT
      case 0x61: { const v = stack.pop(); (stack[stack.length - 1] as unknown[]).push(v); break; } // APPEND
      case 0x65: case 0x90: { const items = popMark(); (stack[stack.length - 1] as unknown[]).push(...items); break; } // APPENDS, ADDITEMS
      case 0x73: { const kv = stack.splice(-2); setItems(stack[stack.length - 1], kv); break; } // SETITEM
      case 0x75: { const items = popMark(); setItems(stack[stack.length - 1], items); break; } // SETITEMS
      case 0x71: memo.set(bytes[p++]!, stack[stack.length - 1]); break; // BINPUT
      case 0x72: memo.set(dv.getUint32(p, true), stack[stack.length - 1]); p += 4; break; // LONG_BINPUT
      case 0x94: memo.set(memo.size, stack[stack.length - 1]); break; // MEMOIZE
      case 0x68: stack.push(memo.get(bytes[p++]!)); break; // BINGET
      case 0x6a: stack.push(memo.get(dv.getUint32(p, true))); p += 4; break; // LONG_BINGET
      case 0x63: { const mod = line(); stack.push({ kind: "global", path: `${mod}.${line()}` } satisfies PyGlobal); break; } // GLOBAL
      case 0x93: { const [mod, name] = stack.splice(-2) as [string, string]; stack.push({ kind: "global", path: `${mod}.${name}` } satisfies PyGlobal); break; } // STACK_GLOBAL
      case 0x52: { const [fn, args] = stack.splice(-2) as [unknown, unknown[]]; stack.push(callGlobal(fn, args)); break; } // REDUCE
      case 0x81: { const [cls, args] = stack.splice(-2) as [unknown, unknown[]]; stack.push(callGlobal(cls, args)); break; } // NEWOBJ
      case 0x92: { const [cls, args] = stack.splice(-3) as [unknown, unknown[], unknown]; stack.push(callGlobal(cls, args)); break; } // NEWOBJ_EX
      case 0x62: { // BUILD
        const state = stack.pop();
        const target = stack[stack.length - 1];
        if (target instanceof Map && state instanceof Map) for (const [k, v] of state) target.set(k, v);
        else if (isKind<PyObject>(target, "object")) target.state = state;
        break;
      }
      case 0x51: { // BINPERSID: ('storage', storage class, key, location, element count)
        const pid = stack.pop() as unknown[];
        const cls = pid[1];
        const dtype = isKind<PyGlobal>(cls, "global") ? STORAGE_DTYPES[cls.path] : undefined;
        if (pid[0] !== "storage" || !dtype) throw new Error(`[torch] unsupported storage ${isKind<PyGlobal>(cls, "global") ? cls.path : String(pid[0])}`);
        stack.push({ kind: "storage", dtype, key: String(pid[2]) } satisfies PyStorage);
        break;
      }
      default:
        throw new Error(`[torch] unsupported pickle opcode 0x${op.toString(16)} at byte ${p - 1}`);
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------------------------

export interface TorchCheckpointOptions {
  /** Prefixes removed from tensor names, first match wins (e.g. `encoder.sentence_encoder.`). */
  readonly stripPrefixes?: readonly string[];
  /** Reuse the most recent storage for sequential views, up to this many bytes. */
  readonly maxCachedStorageBytes?: number;
}

/** The state dict inside a checkpoint: the root itself, or its `model` / `state_dict` entry. */
function findStateDict(root: unknown): Map<unknown, unknown> {
  if (!(root instanceof Map)) throw new Error("[torch] checkpoint root is not a dict");
  for (const key of ["model", "state_dict"]) {
    const inner = root.get(key);
    if (inner instanceof Map) return inner;
  }
  return root;
}

export async function parseTorchCheckpointFromSource(
  source: GgufSource,
  options: TorchCheckpointOptions = {},
): Promise<SafetensorsFile> {
  const entries = await readZipDirectory(source);
  const pickle = [...entries.values()].find((e) => e.name.endsWith("/data.pkl") || e.name === "data.pkl");
  if (!pickle) throw new Error("[torch] no data.pkl in archive (legacy non-zip checkpoints are not supported)");
  const root = pickle.name.slice(0, pickle.name.length - "data.pkl".length);
  const byteorder = entries.get(`${root}byteorder`);
  if (byteorder && utf8.decode(await readEntry(source, byteorder, 0, byteorder.size)).trim() !== "little") {
    throw new Error("[torch] big-endian checkpoints are not supported");
  }

  const stateDict = findStateDict(unpickle(await readEntry(source, pickle, 0, pickle.size)));
  const tensors = new Map<string, SafetensorInfo>();
  const located = new Map<string, { entry: ZipEntry; skip: number }>();
  for (const [key, value] of stateDict) {
    if (typeof key !== "string" || !isKind<PyTensor>(value, "tensor")) continue;
    const prefix = options.stripPrefixes?.find((pre) => key.startsWith(pre)) ?? "";
    const name = key.slice(prefix.length);
    const entry = entries.get(`${root}data/${value.storage.key}`);
    if (!entry) throw new Error(`[torch] missing storage ${value.storage.key} for ${key}`);
    if (!value.contiguous) throw new Error(`[torch] non-contiguous tensor ${key} is not supported`);
    const itemBytes = DTYPE_BYTES[value.storage.dtype];
    const skip = value.offset * itemBytes;
    const byteLength = value.shape.reduce((a, b) => a * b, 1) * itemBytes;
    tensors.set(name, { name, dtype: value.storage.dtype, shape: value.shape, dataOffset: entry.headerOffset, byteLength });
    located.set(name, { entry, skip });
  }
  // FSDP checkpoints pack a layer into one storage. Share the in-flight
  // request between parallel readers, retaining at most one layer.
  let cached: { entry: ZipEntry; bytes: Promise<Uint8Array> } | undefined;
  return {
    tensors,
    dataStart: 0,
    source,
    read: async (info) => {
      const { entry, skip } = located.get(info.name)!;
      if (skip + info.byteLength > entry.size) throw new Error(`[torch] tensor outside storage ${entry.name}`);
      if (entry.size > (options.maxCachedStorageBytes ?? 0) || info.byteLength === entry.size) {
        return readEntry(source, entry, skip, info.byteLength);
      }
      if (cached?.entry !== entry) {
        cached = { entry, bytes: readEntry(source, entry, 0, entry.size) };
      }
      const request = cached;
      try {
        const bytes = await request.bytes;
        return bytes.subarray(skip, skip + info.byteLength);
      } catch (err) {
        if (cached === request) cached = undefined;
        throw err;
      }
    },
  };
}

/** Open a weight file in whichever format it is: a PyTorch checkpoint (zip) or safetensors. */
export async function parseWeightsFromSource(
  source: GgufSource,
  options: TorchCheckpointOptions = {},
): Promise<SafetensorsFile> {
  const magic = await source.readRange(0, 4);
  const isZip = magic[0] === 0x50 && magic[1] === 0x4b && magic[2] === 0x03 && magic[3] === 0x04;
  return isZip ? parseTorchCheckpointFromSource(source, options) : parseSafetensorsFromSource(source);
}
