import { BINARY_OPS, type MatmulArg, numel, Op, REDUCE_OPS, UNARY_OPS, type UOp } from "../ir/uop.js";
import type { KernelPlan } from "./scheduler.js";

export interface KernelEstimate {
  /** Estimated floating-point ops (excluding index arithmetic). */
  readonly ops: number;
  /** Estimated unique global DRAM bytes read + written (capped per buffer size). */
  readonly memBytes: number;
  /** Arithmetic intensity = ops / memBytes (FLOP/byte). */
  readonly ai: number;
  /** Rough roofline tag: MEM (memory-bound) vs CMP (compute-bound). */
  readonly bound: "MEM" | "CMP";
}

/**
 * Tinygrad-style static IR cost estimator: computes FLOPs, unique DRAM bytes,
 * and arithmetic intensity directly from a KernelPlan without manual annotations.
 */
export function estimateKernel(plan: KernelPlan): KernelEstimate {
  const inputIds = new Set(plan.inputs.map((inp) => inp.id));
  const outN = numel(plan.root.shape);

  // Unique DRAM bytes: each input buffer read at most once (capped at buffer size) + output write
  let memBytes = outN * 4;
  for (const inp of plan.inputs) {
    memBytes += numel(inp.shape) * 4;
  }

  // Count ALU ops inside the kernel slice, weighting ops inside a REDUCE by the reduce size
  let ops = 0;
  const seen = new Set<number>();

  const walk = (u: UOp, mult: number, isRoot: boolean) => {
    if (seen.has(u.id)) return;
    seen.add(u.id);
    if (!isRoot && inputIds.has(u.id)) return;

    if (u.op === Op.MATMUL) {
      const { M, K, N } = u.arg as MatmulArg;
      const B = numel(u.shape.slice(0, -2));
      ops += 2 * B * M * K * N;
      return;
    }

    if (REDUCE_OPS.has(u.op)) {
      const src = u.src[0]!;
      const axes = (u.arg as { axes: number[] }).axes;
      let redN = 1;
      for (const a of axes) redN *= src.shape[a]!;
      // Reduction combines redN elements per output element
      ops += mult * redN;
      walk(src, mult * redN, false);
      return;
    }

    if (UNARY_OPS.has(u.op) || BINARY_OPS.has(u.op) || u.op === Op.WHERE) {
      ops += mult;
    }

    for (const s of u.src) {
      walk(s, mult, false);
    }
  };

  walk(plan.root, outN, true);

  const ai = memBytes > 0 ? ops / memBytes : 0;
  // On Apple Silicon / modern GPUs, ridge point is typically ~15-30 FLOP/byte
  const bound: "MEM" | "CMP" = ai >= 16 ? "CMP" : "MEM";

  return { ops, memBytes, ai, bound };
}
