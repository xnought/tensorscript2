export type DType = "f32" | "i32" | "u32" | "bool";

export enum Op {
  // Leaves
  BUFFER = "BUFFER",
  CONST = "CONST",

  // Movement (zero-copy views)
  RESHAPE = "RESHAPE",
  PERMUTE = "PERMUTE",
  EXPAND = "EXPAND",
  PAD = "PAD",
  SHRINK = "SHRINK",

  // Elementwise Unary
  NEG = "NEG",
  EXP = "EXP",
  LOG = "LOG",
  SQRT = "SQRT",
  SIN = "SIN",
  COS = "COS",
  RECIP = "RECIP",
  RELU = "RELU",
  ABS = "ABS",

  // Elementwise Binary
  ADD = "ADD",
  SUB = "SUB",
  MUL = "MUL",
  DIV = "DIV",
  MAX = "MAX",
  POW = "POW",
  CMPLT = "CMPLT",
  CMPEQ = "CMPEQ",

  // Elementwise Ternary
  WHERE = "WHERE",

  // Reductions (always keep reduced axes as size 1 internally; reshape if keepdim=false)
  REDUCE_ADD = "REDUCE_ADD",
  REDUCE_MAX = "REDUCE_MAX",

  // Dedicated Tiled Matmul (2D or Batched N-D, supports zero-copy transA/transB & epilogue fusion)
  MATMUL = "MATMUL",

  // Explicit materialization boundary
  CONTIGUOUS = "CONTIGUOUS",
}

export const MOVEMENT_OPS = new Set<Op>([
  Op.RESHAPE,
  Op.PERMUTE,
  Op.EXPAND,
  Op.PAD,
  Op.SHRINK,
]);

export const UNARY_OPS = new Set<Op>([
  Op.NEG,
  Op.EXP,
  Op.LOG,
  Op.SQRT,
  Op.SIN,
  Op.COS,
  Op.RECIP,
  Op.RELU,
  Op.ABS,
]);

export const BINARY_OPS = new Set<Op>([
  Op.ADD,
  Op.SUB,
  Op.MUL,
  Op.DIV,
  Op.MAX,
  Op.POW,
  Op.CMPLT,
  Op.CMPEQ,
]);

export const REDUCE_OPS = new Set<Op>([Op.REDUCE_ADD, Op.REDUCE_MAX]);

export interface MatmulArg {
  readonly transA: boolean;
  readonly transB: boolean;
  readonly M: number;
  readonly K: number;
  readonly N: number;
}

export type UOpArg =
  | undefined
  | number
  | number[]
  | [number, number][]
  | { bufferId: number }
  | { axes: number[] }
  | MatmulArg;

export interface UOp {
  readonly id: number;
  readonly op: Op;
  readonly dtype: DType;
  readonly shape: readonly number[];
  readonly src: readonly UOp[];
  readonly arg: UOpArg;
  readonly key: string;
}

export function numel(shape: readonly number[]): number {
  let n = 1;
  for (let i = 0; i < shape.length; i++) n *= shape[i]!;
  return n;
}

export function shapesEqual(a: readonly number[], b: readonly number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

let nextUOpId = 1;
let nextBufferId = 1;
const uopCache = new Map<string, UOp>();

export function allocBufferId(): number {
  return nextBufferId++;
}

function makeUOp(
  op: Op,
  dtype: DType,
  shape: readonly number[],
  src: readonly UOp[],
  arg?: UOpArg,
): UOp {
  const key = `${op}|${dtype}|${shape.join(",")}|${src.map((s) => s.id).join(",")}|${
    arg === undefined ? "" : JSON.stringify(arg)
  }`;
  const cached = uopCache.get(key);
  if (cached) return cached;

  const node: UOp = Object.freeze({
    id: nextUOpId++,
    op,
    dtype,
    shape: Object.freeze([...shape]),
    src: Object.freeze([...src]),
    arg,
    key,
  });
  if (uopCache.size > 50_000) uopCache.clear();
  uopCache.set(key, node);
  return node;
}

export function clearUOpCache(): void {
  uopCache.clear();
}

export const UOps = {
  buffer(bufferId: number, shape: readonly number[], dtype: DType = "f32"): UOp {
    return makeUOp(Op.BUFFER, dtype, shape, [], { bufferId });
  },

  const(value: number, shape: readonly number[] = [], dtype: DType = "f32"): UOp {
    return makeUOp(Op.CONST, dtype, shape, [], value);
  },

  contiguous(x: UOp): UOp {
    if (x.op === Op.BUFFER || x.op === Op.CONTIGUOUS) return x;
    return makeUOp(Op.CONTIGUOUS, x.dtype, x.shape, [x]);
  },

  reshape(x: UOp, newShape: readonly number[]): UOp {
    if (numel(x.shape) !== numel(newShape)) {
      throw new Error(
        `Cannot reshape [${x.shape.join(",")}] (${numel(x.shape)}) to [${newShape.join(",")}] (${numel(newShape)})`,
      );
    }
    if (shapesEqual(x.shape, newShape)) return x;
    // Algebraic cleanup: merge adjacent reshapes
    if (x.op === Op.RESHAPE) {
      return UOps.reshape(x.src[0]!, newShape);
    }
    if (x.op === Op.CONST) {
      return UOps.const(x.arg as number, newShape, x.dtype);
    }
    return makeUOp(Op.RESHAPE, x.dtype, newShape, [x], [...newShape]);
  },

  permute(x: UOp, order: readonly number[]): UOp {
    if (order.length !== x.shape.length) {
      throw new Error(
        `Permute order [${order.join(",")}] does not match rank ${x.shape.length}`,
      );
    }
    const isIdentity = order.every((ax, i) => ax === i);
    if (isIdentity) return x;
    // Algebraic cleanup: compose adjacent permutes
    if (x.op === Op.PERMUTE) {
      const prev = x.arg as number[];
      const composed = order.map((ax) => prev[ax]!);
      return UOps.permute(x.src[0]!, composed);
    }
    const newShape = order.map((ax) => x.shape[ax]!);
    return makeUOp(Op.PERMUTE, x.dtype, newShape, [x], [...order]);
  },

  expand(x: UOp, targetShape: readonly number[]): UOp {
    if (targetShape.length < x.shape.length) {
      throw new Error(
        `Cannot expand [${x.shape.join(",")}] to lower-rank [${targetShape.join(",")}]`,
      );
    }
    let cur = x;
    if (targetShape.length > cur.shape.length) {
      const padDims = targetShape.length - cur.shape.length;
      cur = UOps.reshape(cur, [...Array(padDims).fill(1), ...cur.shape]);
    }
    for (let i = 0; i < targetShape.length; i++) {
      if (cur.shape[i] !== targetShape[i] && cur.shape[i] !== 1) {
        throw new Error(
          `Cannot expand dim ${i} from ${cur.shape[i]} to ${targetShape[i]}`,
        );
      }
    }
    if (shapesEqual(cur.shape, targetShape)) return cur;
    if (cur.op === Op.CONST) {
      return UOps.const(cur.arg as number, targetShape, cur.dtype);
    }
    if (cur.op === Op.EXPAND) {
      return UOps.expand(cur.src[0]!, targetShape);
    }
    return makeUOp(Op.EXPAND, cur.dtype, targetShape, [cur], [...targetShape]);
  },

  pad(x: UOp, padding: readonly [number, number][]): UOp {
    if (padding.length !== x.shape.length) {
      throw new Error(`Pad length ${padding.length} != rank ${x.shape.length}`);
    }
    if (padding.every(([lo, hi]) => lo === 0 && hi === 0)) return x;
    const newShape = x.shape.map((s, i) => s + padding[i]![0] + padding[i]![1]);
    return makeUOp(
      Op.PAD,
      x.dtype,
      newShape,
      [x],
      padding.map(([a, b]) => [a, b] as [number, number]),
    );
  },

  shrink(x: UOp, bounds: readonly [number, number][]): UOp {
    if (bounds.length !== x.shape.length) {
      throw new Error(`Shrink length ${bounds.length} != rank ${x.shape.length}`);
    }
    if (bounds.every(([lo, hi], i) => lo === 0 && hi === x.shape[i])) return x;
    const newShape = bounds.map(([lo, hi]) => hi - lo);
    return makeUOp(
      Op.SHRINK,
      x.dtype,
      newShape,
      [x],
      bounds.map(([a, b]) => [a, b] as [number, number]),
    );
  },

  unary(op: Op, x: UOp): UOp {
    return makeUOp(op, x.dtype, x.shape, [x]);
  },

  binary(op: Op, a: UOp, b: UOp): UOp {
    const outShape = broadcastShapes(a.shape, b.shape);
    const aExp = UOps.expand(a, outShape);
    const bExp = UOps.expand(b, outShape);
    const outDtype: DType = op === Op.CMPLT || op === Op.CMPEQ ? "bool" : aExp.dtype;
    return makeUOp(op, outDtype, outShape, [aExp, bExp]);
  },

  where(cond: UOp, trueVal: UOp, falseVal: UOp): UOp {
    const outShape = broadcastShapes(
      broadcastShapes(cond.shape, trueVal.shape),
      falseVal.shape,
    );
    return makeUOp(Op.WHERE, trueVal.dtype, outShape, [
      UOps.expand(cond, outShape),
      UOps.expand(trueVal, outShape),
      UOps.expand(falseVal, outShape),
    ]);
  },

  reduce(op: Op.REDUCE_ADD | Op.REDUCE_MAX, x: UOp, axes: readonly number[], keepdim = false): UOp {
    const rank = x.shape.length;
    const normAxes = [
      ...new Set(axes.map((a) => (a < 0 ? a + rank : a))),
    ].sort((a, b) => a - b);

    for (const a of normAxes) {
      if (a < 0 || a >= rank) {
        throw new Error(`Reduce axis ${a} out of bounds for rank ${rank}`);
      }
    }

    const keptShape = x.shape.map((s, i) => (normAxes.includes(i) ? 1 : s));
    const reduced = makeUOp(op, x.dtype, keptShape, [x], { axes: normAxes });
    if (keepdim) return reduced;

    const squeezedShape = x.shape.filter((_, i) => !normAxes.includes(i));
    return UOps.reshape(reduced, squeezedShape.length === 0 ? [1] : squeezedShape);
  },

  matmul(a: UOp, b: UOp): UOp {
    if (a.shape.length < 2 || b.shape.length < 2) {
      throw new Error(
        `matmul requires >=2D tensors, got [${a.shape.join(",")}] and [${b.shape.join(",")}]`,
      );
    }
    const M = a.shape[a.shape.length - 2]!;
    const Ka = a.shape[a.shape.length - 1]!;
    const Kb = b.shape[b.shape.length - 2]!;
    const N = b.shape[b.shape.length - 1]!;
    if (Ka !== Kb) {
      throw new Error(
        `matmul inner dim mismatch: [${a.shape.join(",")}] @ [${b.shape.join(",")}] (${Ka} != ${Kb})`,
      );
    }

    const isLastTwoSwap = (u: UOp): boolean => {
      if (u.op !== Op.PERMUTE) return false;
      const order = u.arg as number[];
      const r = order.length;
      if (r < 2) return false;
      for (let i = 0; i < r - 2; i++) {
        if (order[i] !== i) return false;
      }
      return order[r - 2] === r - 1 && order[r - 1] === r - 2;
    };

    // Zero-copy transpose folding: unwrap A.T / B.T directly into transA/transB flags!
    let srcA = a;
    let transA = false;
    if (isLastTwoSwap(a)) {
      srcA = a.src[0]!;
      transA = true;
    }

    let srcB = b;
    let transB = false;
    if (isLastTwoSwap(b)) {
      srcB = b.src[0]!;
      transB = true;
    }

    const batchA = a.shape.slice(0, -2);
    const batchB = b.shape.slice(0, -2);
    const batchOut = broadcastShapes(batchA, batchB);
    const outShape = [...batchOut, M, N];
    const arg: MatmulArg = { transA, transB, M, K: Ka, N };
    return makeUOp(Op.MATMUL, a.dtype, outShape, [srcA, srcB], arg);
  },
};

export function broadcastShapes(a: readonly number[], b: readonly number[]): number[] {
  const rank = Math.max(a.length, b.length);
  const out: number[] = new Array(rank);
  for (let i = 0; i < rank; i++) {
    const da = i < rank - a.length ? 1 : a[i - (rank - a.length)]!;
    const db = i < rank - b.length ? 1 : b[i - (rank - b.length)]!;
    if (da !== db && da !== 1 && db !== 1) {
      throw new Error(
        `Incompatible shapes for broadcast: [${a.join(",")}] and [${b.join(",")}]`,
      );
    }
    out[i] = Math.max(da, db);
  }
  return out;
}
