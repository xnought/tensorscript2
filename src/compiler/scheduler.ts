import { MOVEMENT_OPS, numel, Op, REDUCE_OPS, type UOp } from "../ir/uop.js";

export interface FusedSoftmaxMeta {
  readonly input: UOp;
  readonly axisSize: number;
  readonly outerSize: number;
}

export interface KernelPlan {
  /** The UOp whose output this kernel computes and writes to a buffer. */
  readonly root: UOp;
  /** Realized input UOps (either Op.BUFFER or outputs of earlier KernelPlans). */
  readonly inputs: readonly UOp[];
  /** True if `root` is a requested final output (should not be freed automatically). */
  readonly isOutput: boolean;
  /** KernelPlan indices whose temporary output buffers can be freed right after this kernel runs. */
  freeAfter: number[];
  /** Present when this kernel is a fused single-pass last-axis Softmax. */
  readonly fusedSoftmax?: FusedSoftmaxMeta;
}

export interface SchedulePlan {
  readonly kernels: readonly KernelPlan[];
}

/**
 * Tinygrad-inspired 3-rule fusion scheduler + WebGPU 8-storage-buffer splitter.
 *
 * Rules:
 * 1. Fuse elementwise chains, movement ops, elementwise->reduce, reduce->elementwise.
 * 2. Realize boundaries on:
 *    - Explicit CONTIGUOUS and requested `roots`
 *    - Broadcast-after-reduce (EXPAND on an axis of a REDUCE or its downstream)
 *    - Nested REDUCE (reduce consuming another reduce)
 *    - Multi-consumer diamonds that contain a REDUCE or touch >3 input buffers
 * 3. Enforce WebGPU `maxStorageBuffers` (default 8 -> max 7 inputs + 1 output)
 *    by cutting the largest elementwise input subgraph until every kernel fits.
 */
export function scheduleGraph(
  roots: readonly UOp[],
  maxStorageBuffers = 8,
): SchedulePlan {
  const maxInputs = Math.max(2, maxStorageBuffers - 1);

  // 1. Collect reachable DAG in post-order (inputs before consumers) and count consumers
  const visited = new Set<number>();
  const postOrder: UOp[] = [];
  const consumers = new Map<number, UOp[]>();

  const dfs = (u: UOp) => {
    if (visited.has(u.id)) return;
    visited.add(u.id);
    for (const s of u.src) {
      let list = consumers.get(s.id);
      if (!list) {
        list = [];
        consumers.set(s.id, list);
      }
      list.push(u);
      dfs(s);
    }
    postOrder.push(u);
  };
  for (const r of roots) dfs(r);

  const rootIds = new Set(roots.map((r) => r.id));
  const realized = new Set<number>();

  // Always realize roots (unless already BUFFER), explicit CONTIGUOUS, and MATMUL inputs
  for (const u of postOrder) {
    if (u.op === Op.BUFFER) {
      realized.add(u.id);
    } else if (rootIds.has(u.id) || u.op === Op.CONTIGUOUS) {
      realized.add(u.id);
    }
    if (u.op === Op.MATMUL) {
      for (const s of u.src) {
        if (s.op !== Op.BUFFER) realized.add(s.id);
      }
    }
  }

  // 1b. Detect fused last-axis Softmax patterns:
  //   DIV(e, EXPAND(REDUCE_SUM(e, [last]))) where e = EXP(SUB(x, EXPAND(REDUCE_MAX(x, [last]))))
  // Fuses 3 kernels (REDUCE_MAX -> REDUCE_SUM -> DIV) into 1 single workgroup-local Softmax kernel!
  const fusedSoftmaxMap = new Map<number, { meta: FusedSoftmaxMeta; skipIds: Set<number> }>();
  for (const u of postOrder) {
    if (u.op !== Op.DIV) continue;
    const e = u.src[0]!;
    const expS = u.src[1]!;
    if (e.op !== Op.EXP || expS.op !== Op.EXPAND) continue;
    const s = expS.src[0]!;
    if (s.op !== Op.REDUCE_ADD || s.src[0]!.id !== e.id) continue;
    const sub = e.src[0]!;
    if (sub.op !== Op.SUB) continue;
    const x = sub.src[0]!;
    const expM = sub.src[1]!;
    if (expM.op !== Op.EXPAND) continue;
    const m = expM.src[0]!;
    if (m.op !== Op.REDUCE_MAX || m.src[0]!.id !== x.id) continue;

    const lastAxis = x.shape.length - 1;
    if (lastAxis < 0) continue;
    const mAxes = (m.arg as { axes: number[] }).axes;
    const sAxes = (s.arg as { axes: number[] }).axes;
    if (mAxes.length !== 1 || mAxes[0] !== lastAxis) continue;
    if (sAxes.length !== 1 || sAxes[0] !== lastAxis) continue;
    const axisSize = x.shape[lastAxis]!;
    if (axisSize < 16) continue;

    // Ensure intermediates (m, expM, sub, e, s, expS) are not requested roots or consumed externally
    const internalIds = new Set<number>([m.id, expM.id, sub.id, e.id, s.id, expS.id]);
    let leaked = false;
    for (const id of internalIds) {
      if (rootIds.has(id)) {
        leaked = true;
        break;
      }
      const cons = consumers.get(id) ?? [];
      for (const c of cons) {
        if (c.id !== u.id && !internalIds.has(c.id)) {
          leaked = true;
          break;
        }
      }
      if (leaked) break;
    }
    if (leaked) continue;

    // Match! Realize `u` (fused softmax output) and `x` (input buffer)
    realized.add(u.id);
    if (x.op !== Op.BUFFER) realized.add(x.id);
    fusedSoftmaxMap.set(u.id, {
      meta: { input: x, axisSize, outerSize: numel(x.shape) / axisSize },
      skipIds: internalIds,
    });
  }

  // Collect all internal nodes absorbed into fused softmax kernels so Rule 2 skips them
  const softmaxAbsorbed = new Set<number>();
  for (const entry of fusedSoftmaxMap.values()) {
    for (const id of entry.skipIds) softmaxAbsorbed.add(id);
  }

  // Helper: check if backward slice of `u` (stopping at realized nodes) contains a REDUCE or MATMUL
  const sliceInfo = (start: UOp) => {
    const bufs = new Set<number>();
    let hasReduce = false;
    let hasMatmul = false;
    const seen = new Set<number>();
    const walk = (n: UOp, isRoot: boolean) => {
      if (seen.has(n.id)) return;
      seen.add(n.id);
      if (!isRoot && realized.has(n.id)) {
        bufs.add(n.id);
        return;
      }
      if (REDUCE_OPS.has(n.op)) hasReduce = true;
      if (n.op === Op.MATMUL) {
        hasReduce = true;
        hasMatmul = true;
      }
      for (const s of n.src) walk(s, false);
    };
    walk(start, true);
    return { bufs, hasReduce, hasMatmul };
  };

  // 2. Apply Rule 2 (broadcast-after-reduce, nested reduce, movement-after-matmul, expensive diamonds)
  // Track whether a node has an unrealized REDUCE/MATMUL in its current kernel slice
  const hasUpstreamReduce = new Map<number, boolean>();
  for (const u of postOrder) {
    if (softmaxAbsorbed.has(u.id) || fusedSoftmaxMap.has(u.id)) {
      hasUpstreamReduce.set(u.id, false);
      continue;
    }
    const upstreamRed = u.src.some(
      (s) =>
        !realized.has(s.id) &&
        (REDUCE_OPS.has(s.op) || s.op === Op.MATMUL || hasUpstreamReduce.get(s.id)),
    );

    // A movement op (PERMUTE/EXPAND/PAD/SHRINK, or RESHAPE after MATMUL) cannot be fused as an epilogue!
    // Pure RESHAPE after REDUCE (e.g. squeezing size-1 dim in sum(axis=-1)) keeps the exact flat index and fuses cleanly!
    if (MOVEMENT_OPS.has(u.op) && upstreamRed) {
      const s = u.src[0]!;
      const info = sliceInfo(s);
      if (u.op !== Op.RESHAPE || info.hasMatmul) {
        if (u.op === Op.EXPAND || info.hasReduce) {
          if (!realized.has(s.id)) realized.add(s.id);
          hasUpstreamReduce.set(u.id, false);
          continue;
        }
      }
    }

    // Nested reduce / matmul: realize the inner reduce/matmul source (even if `u` is a root)
    if ((REDUCE_OPS.has(u.op) || u.op === Op.MATMUL) && upstreamRed) {
      for (const s of u.src) {
        if (
          !realized.has(s.id) &&
          (REDUCE_OPS.has(s.op) || s.op === Op.MATMUL || hasUpstreamReduce.get(s.id))
        ) {
          realized.add(s.id);
        }
      }
      hasUpstreamReduce.set(u.id, !realized.has(u.id));
      continue;
    }

    // If a binary/ternary op combines two branches that BOTH have unrealized reduces/matmuls, realize one
    // (must run even when `u` itself is a realized root like `a.matmul(b).add(c.matmul(d))`!)
    if (u.src.length > 1) {
      let seenRedBranch = false;
      for (const s of u.src) {
        if (
          !realized.has(s.id) &&
          (REDUCE_OPS.has(s.op) || s.op === Op.MATMUL || hasUpstreamReduce.get(s.id))
        ) {
          if (seenRedBranch) {
            realized.add(s.id);
          } else {
            seenRedBranch = true;
          }
        }
      }
    }

    if (realized.has(u.id)) {
      hasUpstreamReduce.set(u.id, false);
      continue;
    }

    hasUpstreamReduce.set(u.id, REDUCE_OPS.has(u.op) || u.op === Op.MATMUL || upstreamRed);

    // Multi-consumer diamond rule (Tinygrad's remove_stage heuristic)
    const cons = consumers.get(u.id);
    if (cons && cons.length > 1 && !MOVEMENT_OPS.has(u.op) && u.op !== Op.CONST) {
      const info = sliceInfo(u);
      // Recompute cheap elementwise diamonds (<=3 input buffers & no reduce); realize otherwise
      if (info.hasReduce || info.bufs.size > 3) {
        realized.add(u.id);
        hasUpstreamReduce.set(u.id, false);
      }
    }
  }

  // 3. Apply Rule 3 (WebGPU maxStorageBuffers limit: max `maxInputs` input buffers per kernel)
  // Iterate until every realized kernel root fits within `maxInputs`.
  let changed = true;
  while (changed) {
    changed = false;
    for (const u of postOrder) {
      if (!realized.has(u.id) || u.op === Op.BUFFER) continue;
      const { bufs } = sliceInfo(u);
      if (bufs.size <= maxInputs) continue;

      // Find the best non-realized interior node inside `u`'s slice to cut (realize):
      // Prefer a non-movement node whose slice touches between 2 and maxInputs buffers.
      let bestCut: UOp | null = null;
      let bestScore = -1;
      const seen = new Set<number>();
      const searchCut = (n: UOp) => {
        if (seen.has(n.id)) return;
        seen.add(n.id);
        for (const s of n.src) {
          if (realized.has(s.id) || s.op === Op.CONST) continue;
          const sInfo = sliceInfo(s);
          if (!MOVEMENT_OPS.has(s.op) && sInfo.bufs.size >= 2 && sInfo.bufs.size <= maxInputs) {
            if (sInfo.bufs.size > bestScore) {
              bestScore = sInfo.bufs.size;
              bestCut = s;
            }
          }
          searchCut(s);
        }
      };
      searchCut(u);

      if (!bestCut) {
        // Fallback: realize the direct non-realized child with the most buffers
        let fallbackBest = -1;
        for (const s of u.src) {
          if (realized.has(s.id) || s.op === Op.CONST) continue;
          const cnt = sliceInfo(s).bufs.size;
          if (cnt > fallbackBest) {
            fallbackBest = cnt;
            bestCut = s;
          }
        }
      }

      if (bestCut) {
        realized.add(bestCut.id);
        changed = true;
        break;
      }
    }
  }

  // 4. Build topologically ordered KernelPlans
  const kernels: KernelPlan[] = [];
  const kernelIndexByUOp = new Map<number, number>();

  for (const u of postOrder) {
    if (!realized.has(u.id) || u.op === Op.BUFFER || softmaxAbsorbed.has(u.id)) continue;

    const sm = fusedSoftmaxMap.get(u.id);
    if (sm) {
      const idx = kernels.length;
      kernelIndexByUOp.set(u.id, idx);
      kernels.push({
        root: u,
        inputs: [sm.meta.input],
        isOutput: rootIds.has(u.id),
        freeAfter: [],
        fusedSoftmax: sm.meta,
      });
      continue;
    }

    // Collect distinct realized inputs in deterministic order
    const inputs: UOp[] = [];
    const seenInput = new Set<number>();
    const seenNode = new Set<number>();
    const collectInputs = (n: UOp, isRoot: boolean) => {
      if (seenNode.has(n.id)) return;
      seenNode.add(n.id);
      if (!isRoot && realized.has(n.id)) {
        if (!seenInput.has(n.id)) {
          seenInput.add(n.id);
          inputs.push(n);
        }
        return;
      }
      for (const s of n.src) collectInputs(s, false);
    };
    collectInputs(u, true);

    const idx = kernels.length;
    kernelIndexByUOp.set(u.id, idx);
    kernels.push({
      root: u,
      inputs,
      isOutput: rootIds.has(u.id),
      freeAfter: [],
    });
  }

  // 5. Liveness analysis: find last kernel that consumes each temporary kernel's output
  const lastUse = new Map<number, number>();
  for (let i = 0; i < kernels.length; i++) {
    for (const inp of kernels[i]!.inputs) {
      const producerIdx = kernelIndexByUOp.get(inp.id);
      if (producerIdx !== undefined && !kernels[producerIdx]!.isOutput) {
        lastUse.set(producerIdx, i);
      }
    }
  }
  for (const [producerIdx, lastConsumerIdx] of lastUse.entries()) {
    kernels[lastConsumerIdx]!.freeAfter.push(producerIdx);
  }

  return { kernels };
}
