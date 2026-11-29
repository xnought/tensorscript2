import { type MatmulArg, Op, type UOp, UOps } from "./ir/uop.js";
import type { Tensor } from "./tensor.js";

/**
 * Purely functional reverse-mode automatic differentiation on the UOp graph.
 *
 * Emits standard UOps for all gradients so forward + backward + optimizer
 * automatically fuse through the exact same scheduler & jit() compiler!
 */
export function gradUOps(loss: UOp, wrt: readonly UOp[]): UOp[] {
  // 1. Collect reachable DAG in topological order (inputs before outputs)
  const visited = new Set<number>();
  const topo: UOp[] = [];
  const dfs = (u: UOp) => {
    if (visited.has(u.id)) return;
    visited.add(u.id);
    for (const s of u.src) dfs(s);
    topo.push(u);
  };
  dfs(loss);

  // 2. Seed gradient of loss with 1.0 of matching shape
  const grads = new Map<number, UOp>();
  grads.set(loss.id, UOps.const(1.0, loss.shape, loss.dtype));

  const accum = (target: UOp, delta: UOp) => {
    const existing = grads.get(target.id);
    if (!existing) {
      grads.set(target.id, delta);
    } else {
      grads.set(target.id, UOps.binary(Op.ADD, existing, delta));
    }
  };

  // Helper: sum-reduce `g` back to `targetShape` when broadcasting expanded dims
  const unbroadcast = (g: UOp, targetShape: readonly number[]): UOp => {
    let cur = g;
    // Sum leading extra dimensions
    const extraDims = cur.shape.length - targetShape.length;
    if (extraDims > 0) {
      const leadAxes = Array.from({ length: extraDims }, (_, i) => i);
      cur = UOps.reduce(Op.REDUCE_ADD, cur, leadAxes, false);
    }
    // Sum axes that were size 1 in targetShape
    const sumAxes: number[] = [];
    for (let i = 0; i < targetShape.length; i++) {
      if (targetShape[i] === 1 && cur.shape[i]! > 1) {
        sumAxes.push(i);
      }
    }
    if (sumAxes.length > 0) {
      cur = UOps.reduce(Op.REDUCE_ADD, cur, sumAxes, true);
    }
    return UOps.reshape(cur, targetShape);
  };

  // 3. Reverse topological sweep
  for (let i = topo.length - 1; i >= 0; i--) {
    const u = topo[i]!;
    const g = grads.get(u.id);
    if (!g) continue;

    switch (u.op) {
      case Op.BUFFER:
      case Op.CONST:
        break;

      case Op.CONTIGUOUS:
        accum(u.src[0]!, g);
        break;

      // Movement ops
      case Op.RESHAPE:
        accum(u.src[0]!, UOps.reshape(g, u.src[0]!.shape));
        break;

      case Op.PERMUTE: {
        const order = u.arg as number[];
        const inv = new Array<number>(order.length);
        for (let d = 0; d < order.length; d++) inv[order[d]!] = d;
        accum(u.src[0]!, UOps.permute(g, inv));
        break;
      }

      case Op.EXPAND: {
        const src = u.src[0]!;
        accum(src, unbroadcast(g, src.shape));
        break;
      }

      case Op.SHRINK: {
        const src = u.src[0]!;
        const bounds = u.arg as [number, number][];
        const padding: [number, number][] = bounds.map(([lo, hi], d) => [
          lo,
          src.shape[d]! - hi,
        ]);
        accum(src, UOps.pad(g, padding));
        break;
      }

      case Op.PAD: {
        const src = u.src[0]!;
        const padding = u.arg as [number, number][];
        const bounds: [number, number][] = padding.map(([lo], d) => [
          lo,
          lo + src.shape[d]!,
        ]);
        accum(src, UOps.shrink(g, bounds));
        break;
      }

      // Unary ops
      case Op.NEG:
        accum(u.src[0]!, UOps.unary(Op.NEG, g));
        break;

      case Op.EXP:
        accum(u.src[0]!, UOps.binary(Op.MUL, g, u));
        break;

      case Op.LOG:
        accum(u.src[0]!, UOps.binary(Op.DIV, g, u.src[0]!));
        break;

      case Op.SQRT: {
        const twoSqrt = UOps.binary(Op.MUL, UOps.const(2.0, [], u.dtype), u);
        accum(u.src[0]!, UOps.binary(Op.DIV, g, twoSqrt));
        break;
      }

      case Op.SIN:
        accum(u.src[0]!, UOps.binary(Op.MUL, g, UOps.unary(Op.COS, u.src[0]!)));
        break;

      case Op.COS: {
        const negSin = UOps.unary(Op.NEG, UOps.unary(Op.SIN, u.src[0]!));
        accum(u.src[0]!, UOps.binary(Op.MUL, g, negSin));
        break;
      }

      case Op.RECIP: {
        const negOutSq = UOps.unary(Op.NEG, UOps.binary(Op.MUL, u, u));
        accum(u.src[0]!, UOps.binary(Op.MUL, g, negOutSq));
        break;
      }

      case Op.RELU: {
        const zero = UOps.const(0.0, [], u.dtype);
        const pos = UOps.binary(Op.CMPLT, zero, u.src[0]!);
        accum(u.src[0]!, UOps.where(pos, g, zero));
        break;
      }

      case Op.ABS: {
        const a = u.src[0]!;
        const zero = UOps.const(0.0, [], u.dtype);
        const pos = UOps.binary(Op.CMPLT, zero, a);
        const neg = UOps.binary(Op.CMPLT, a, zero);
        const negG = UOps.unary(Op.NEG, g);
        accum(a, UOps.where(pos, g, UOps.where(neg, negG, zero)));
        break;
      }

      // Binary ops
      case Op.ADD:
        accum(u.src[0]!, g);
        accum(u.src[1]!, g);
        break;

      case Op.SUB:
        accum(u.src[0]!, g);
        accum(u.src[1]!, UOps.unary(Op.NEG, g));
        break;

      case Op.MUL:
        accum(u.src[0]!, UOps.binary(Op.MUL, g, u.src[1]!));
        accum(u.src[1]!, UOps.binary(Op.MUL, g, u.src[0]!));
        break;

      case Op.DIV: {
        const a = u.src[0]!;
        const b = u.src[1]!;
        accum(a, UOps.binary(Op.DIV, g, b));
        const bSq = UOps.binary(Op.MUL, b, b);
        const dB = UOps.unary(
          Op.NEG,
          UOps.binary(Op.DIV, UOps.binary(Op.MUL, g, a), bSq),
        );
        accum(b, dB);
        break;
      }

      case Op.POW: {
        const a = u.src[0]!;
        const b = u.src[1]!;
        const bMinus1 = UOps.binary(Op.SUB, b, UOps.const(1.0, [], u.dtype));
        const dA = UOps.binary(
          Op.MUL,
          g,
          UOps.binary(Op.MUL, b, UOps.binary(Op.POW, a, bMinus1)),
        );
        accum(a, dA);
        if (b.op !== Op.CONST) {
          const dB = UOps.binary(
            Op.MUL,
            g,
            UOps.binary(Op.MUL, u, UOps.unary(Op.LOG, a)),
          );
          accum(b, dB);
        }
        break;
      }

      case Op.MAX: {
        const a = u.src[0]!;
        const b = u.src[1]!;
        const zero = UOps.const(0.0, [], u.dtype);
        const aLtB = UOps.binary(Op.CMPLT, a, b);
        const aEqB = UOps.binary(Op.CMPEQ, a, b);
        const halfG = UOps.binary(Op.MUL, g, UOps.const(0.5, [], u.dtype));
        accum(a, UOps.where(aLtB, zero, UOps.where(aEqB, halfG, g)));
        accum(b, UOps.where(aLtB, g, UOps.where(aEqB, halfG, zero)));
        break;
      }

      case Op.WHERE: {
        const cond = u.src[0]!;
        const zero = UOps.const(0.0, [], u.dtype);
        accum(u.src[1]!, UOps.where(cond, g, zero));
        accum(u.src[2]!, UOps.where(cond, zero, g));
        break;
      }

      case Op.CMPLT:
      case Op.CMPEQ:
        break;

      // Reductions
      case Op.REDUCE_ADD: {
        const src = u.src[0]!;
        accum(src, UOps.expand(g, src.shape));
        break;
      }

      case Op.REDUCE_MAX: {
        const src = u.src[0]!;
        const axes = (u.arg as { axes: number[] }).axes;
        const maxExp = UOps.expand(u, src.shape);
        const isMax = UOps.binary(Op.CMPEQ, src, maxExp);
        const one = UOps.const(1.0, [], u.dtype);
        const zero = UOps.const(0.0, [], u.dtype);
        const mask = UOps.where(isMax, one, zero);
        // Divide equally among ties so subgradient matches finite differences
        const tieCount = UOps.expand(
          UOps.reduce(Op.REDUCE_ADD, mask, axes, true),
          src.shape,
        );
        const gExp = UOps.expand(g, src.shape);
        accum(src, UOps.binary(Op.DIV, UOps.binary(Op.MUL, gExp, mask), tieCount));
        break;
      }

      // Dedicated Matmul (with zero-copy transA/transB and batch unbroadcasting!)
      case Op.MATMUL: {
        const srcA = u.src[0]!;
        const srcB = u.src[1]!;
        const { transA, transB } = u.arg as MatmulArg;

        const swapLastTwo = (x: UOp): UOp => {
          const r = x.shape.length;
          const order = Array.from({ length: r }, (_, idx) => idx);
          order[r - 2] = r - 1;
          order[r - 1] = r - 2;
          return UOps.permute(x, order);
        };

        // Logical operands A_log [..., M, K] and B_log [..., K, N]
        const aLog = transA ? swapLastTwo(srcA) : srcA;
        const bLog = transB ? swapLastTwo(srcB) : srcB;

        // dA_log = g @ B_log^T  (..., M, K)
        const dALog = UOps.matmul(g, swapLastTwo(bLog));
        // dB_log = A_log^T @ g  (..., K, N)
        const dBLog = UOps.matmul(swapLastTwo(aLog), g);

        const dA = transA ? swapLastTwo(dALog) : dALog;
        const dB = transB ? swapLastTwo(dBLog) : dBLog;

        accum(srcA, unbroadcast(dA, srcA.shape));
        accum(srcB, unbroadcast(dB, srcB.shape));
        break;
      }
    }
  }

  return wrt.map((w) => grads.get(w.id) ?? UOps.const(0.0, w.shape, w.dtype));
}

/**
 * Compute lazy gradient Tensors `d(loss)/d(w)` for each tensor in `wrt`.
 * Because gradients are lazy Tensors, they fuse automatically with forward + optimizer!
 */
export function grad(loss: Tensor, wrt: readonly Tensor[]): Tensor[] {
  const gUOps = gradUOps(
    loss.uop,
    wrt.map((t) => t.uop),
  );
  return gUOps.map((gu, i) => wrt[i]!._wrapLike(gu));
}
