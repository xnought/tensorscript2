import { type MatmulArg, numel, Op, type UOp } from "../ir/uop.js";

/**
 * Pure-JS reference interpreter for UOp graphs.
 * Used in tests & benchmarks as a ground-truth oracle to verify GPU fusion & codegen!
 */
export function evalUOpCPU(
  root: UOp,
  bufferData: Map<number, Float32Array>,
): Float32Array {
  return new Float32Array(evalUOpCPU64(root, bufferData));
}

/**
 * IEEE-754 float64 version of the UOp CPU oracle — gives ~10 digits of precision
 * for central finite-difference autograd gradcheck!
 */
export function evalUOpCPU64(
  root: UOp,
  bufferData: Map<number, Float32Array | Float64Array>,
): Float64Array {
  const memo = new Map<number, Float64Array>();

  const evalNode = (u: UOp): Float64Array => {
    const cached = memo.get(u.id);
    if (cached) return cached;

    const N = numel(u.shape);
    let out: Float64Array;

    switch (u.op) {
      case Op.BUFFER: {
        const id = (u.arg as { bufferId: number }).bufferId;
        const data = bufferData.get(id);
        if (!data) throw new Error(`Missing CPU data for bufferId ${id}`);
        out = data instanceof Float64Array ? data : new Float64Array(data);
        break;
      }
      case Op.CONST: {
        out = new Float64Array(N);
        out.fill(u.arg as number);
        break;
      }
      case Op.CONTIGUOUS:
      case Op.RESHAPE: {
        out = evalNode(u.src[0]!);
        break;
      }
      case Op.PERMUTE: {
        const src = u.src[0]!;
        const srcData = evalNode(src);
        const order = u.arg as number[];
        const inStrides = computeStrides(src.shape);
        const outStrides = computeStrides(u.shape);
        out = new Float64Array(N);
        for (let i = 0; i < N; i++) {
          let rem = i;
          let inFlat = 0;
          for (let d = 0; d < u.shape.length; d++) {
            const coord = Math.floor(rem / outStrides[d]!);
            rem %= outStrides[d]!;
            inFlat += coord * inStrides[order[d]!]!;
          }
          out[i] = srcData[inFlat]!;
        }
        break;
      }
      case Op.EXPAND: {
        const src = u.src[0]!;
        const srcData = evalNode(src);
        const inStrides = computeStrides(src.shape);
        const outStrides = computeStrides(u.shape);
        out = new Float64Array(N);
        for (let i = 0; i < N; i++) {
          let rem = i;
          let inFlat = 0;
          for (let d = 0; d < u.shape.length; d++) {
            const coord = Math.floor(rem / outStrides[d]!);
            rem %= outStrides[d]!;
            if (src.shape[d]! > 1) inFlat += coord * inStrides[d]!;
          }
          out[i] = srcData[inFlat]!;
        }
        break;
      }
      case Op.SHRINK: {
        const src = u.src[0]!;
        const srcData = evalNode(src);
        const bounds = u.arg as [number, number][];
        const inStrides = computeStrides(src.shape);
        const outStrides = computeStrides(u.shape);
        out = new Float64Array(N);
        for (let i = 0; i < N; i++) {
          let rem = i;
          let inFlat = 0;
          for (let d = 0; d < u.shape.length; d++) {
            const coord = Math.floor(rem / outStrides[d]!);
            rem %= outStrides[d]!;
            inFlat += (coord + bounds[d]![0]) * inStrides[d]!;
          }
          out[i] = srcData[inFlat]!;
        }
        break;
      }
      case Op.PAD: {
        const src = u.src[0]!;
        const srcData = evalNode(src);
        const padding = u.arg as [number, number][];
        const inStrides = computeStrides(src.shape);
        const outStrides = computeStrides(u.shape);
        out = new Float64Array(N);
        for (let i = 0; i < N; i++) {
          let rem = i;
          let inFlat = 0;
          let valid = true;
          for (let d = 0; d < u.shape.length; d++) {
            const coord = Math.floor(rem / outStrides[d]!);
            rem %= outStrides[d]!;
            const inCoord = coord - padding[d]![0];
            if (inCoord < 0 || inCoord >= src.shape[d]!) {
              valid = false;
              break;
            }
            inFlat += inCoord * inStrides[d]!;
          }
          out[i] = valid ? srcData[inFlat]! : 0;
        }
        break;
      }
      case Op.MATMUL: {
        const aNode = u.src[0]!;
        const bNode = u.src[1]!;
        const aData = evalNode(aNode);
        const bData = evalNode(bNode);
        const { transA, transB, M, K, N: matN } = u.arg as MatmulArg;
        const outBatch = u.shape.slice(0, -2);
        const batchA = aNode.shape.slice(0, -2);
        const batchB = bNode.shape.slice(0, -2);
        const B = numel(outBatch);
        const outBatchStrides = computeStrides(outBatch);
        const aBatchStrides = computeStrides(batchA).map((s) => s * M * K);
        const bBatchStrides = computeStrides(batchB).map((s) => s * K * matN);
        const padA = outBatch.length - batchA.length;
        const padB = outBatch.length - batchB.length;

        out = new Float64Array(N);
        for (let bi = 0; bi < B; bi++) {
          let rem = bi;
          let offA = 0;
          let offB = 0;
          for (let d = 0; d < outBatch.length; d++) {
            const coord = Math.floor(rem / outBatchStrides[d]!);
            rem %= outBatchStrides[d]!;
            if (d >= padA && batchA[d - padA]! > 1) offA += coord * aBatchStrides[d - padA]!;
            if (d >= padB && batchB[d - padB]! > 1) offB += coord * bBatchStrides[d - padB]!;
          }
          const offOut = bi * M * matN;
          for (let m = 0; m < M; m++) {
            for (let n = 0; n < matN; n++) {
              let acc = 0;
              for (let k = 0; k < K; k++) {
                const va = transA ? aData[offA + k * M + m]! : aData[offA + m * K + k]!;
                const vb = transB ? bData[offB + n * K + k]! : bData[offB + k * matN + n]!;
                acc += va * vb;
              }
              out[offOut + m * matN + n] = acc;
            }
          }
        }
        break;
      }
      case Op.REDUCE_ADD:
      case Op.REDUCE_MAX: {
        const src = u.src[0]!;
        const srcData = evalNode(src);
        const axes = (u.arg as { axes: number[] }).axes;
        const axisSet = new Set(axes);
        const inStrides = computeStrides(src.shape);
        const outStrides = computeStrides(u.shape);
        const isMax = u.op === Op.REDUCE_MAX;
        out = new Float64Array(N);
        out.fill(isMax ? -Infinity : 0);
        const srcN = numel(src.shape);
        for (let i = 0; i < srcN; i++) {
          let rem = i;
          let outFlat = 0;
          for (let d = 0; d < src.shape.length; d++) {
            const coord = Math.floor(rem / inStrides[d]!);
            rem %= inStrides[d]!;
            if (!axisSet.has(d)) outFlat += coord * outStrides[d]!;
          }
          const val = srcData[i]!;
          out[outFlat] = isMax ? Math.max(out[outFlat]!, val) : out[outFlat]! + val;
        }
        break;
      }
      default: {
        out = new Float64Array(N);
        if (u.src.length === 1) {
          const a = evalNode(u.src[0]!);
          for (let i = 0; i < N; i++) {
            const x = a[i]!;
            switch (u.op) {
              case Op.NEG: out[i] = -x; break;
              case Op.EXP: out[i] = Math.exp(x); break;
              case Op.LOG: out[i] = Math.log(x); break;
              case Op.SQRT: out[i] = Math.sqrt(x); break;
              case Op.SIN: out[i] = Math.sin(x); break;
              case Op.COS: out[i] = Math.cos(x); break;
              case Op.RECIP: out[i] = 1 / x; break;
              case Op.RELU: out[i] = x > 0 ? x : 0; break;
              case Op.ABS: out[i] = Math.abs(x); break;
              default: throw new Error(`Unsupported unary CPU op: ${u.op}`);
            }
          }
        } else if (u.src.length === 2) {
          const a = evalNode(u.src[0]!);
          const b = evalNode(u.src[1]!);
          for (let i = 0; i < N; i++) {
            const x = a[i]!;
            const y = b[i]!;
            switch (u.op) {
              case Op.ADD: out[i] = x + y; break;
              case Op.SUB: out[i] = x - y; break;
              case Op.MUL: out[i] = x * y; break;
              case Op.DIV: out[i] = x / y; break;
              case Op.MAX: out[i] = Math.max(x, y); break;
              case Op.POW: out[i] = Math.pow(x, y); break;
              case Op.CMPLT: out[i] = x < y ? 1 : 0; break;
              case Op.CMPEQ: out[i] = x === y ? 1 : 0; break;
              default: throw new Error(`Unsupported binary CPU op: ${u.op}`);
            }
          }
        } else if (u.op === Op.WHERE) {
          const c = evalNode(u.src[0]!);
          const t = evalNode(u.src[1]!);
          const f = evalNode(u.src[2]!);
          for (let i = 0; i < N; i++) {
            out[i] = c[i]! !== 0 ? t[i]! : f[i]!;
          }
        } else {
          throw new Error(`Unsupported CPU op: ${u.op}`);
        }
      }
    }

    memo.set(u.id, out);
    return out;
  };

  return evalNode(root);
}

function computeStrides(shape: readonly number[]): number[] {
  const strides = new Array<number>(shape.length);
  let s = 1;
  for (let i = shape.length - 1; i >= 0; i--) {
    strides[i] = s;
    s *= shape[i]!;
  }
  return strides;
}
