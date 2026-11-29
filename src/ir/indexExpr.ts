/**
 * Symbolic integer index & validity-mask expressions for Mini-Rangeify.
 * Tracks upper bounds `[0, max]` on non-negative index expressions so
 * `(x * K + y) / K => x` and `(x * K + y) % K => y` simplify away cleanly!
 */

export type IdxExpr =
  | { readonly kind: "const"; readonly val: number; readonly max: number }
  | { readonly kind: "var"; readonly name: string; readonly max: number }
  | { readonly kind: "add"; readonly a: IdxExpr; readonly b: IdxExpr; readonly max: number }
  | { readonly kind: "mul"; readonly a: IdxExpr; readonly b: IdxExpr; readonly max: number }
  | { readonly kind: "div"; readonly a: IdxExpr; readonly b: number; readonly max: number }
  | { readonly kind: "mod"; readonly a: IdxExpr; readonly b: number; readonly max: number };

export type BoolExpr =
  | { readonly kind: "bconst"; readonly val: boolean }
  | { readonly kind: "ge"; readonly expr: IdxExpr; readonly val: number }
  | { readonly kind: "lt"; readonly expr: IdxExpr; readonly val: number }
  | { readonly kind: "and"; readonly a: BoolExpr; readonly b: BoolExpr };

export const Idx = {
  const(val: number): IdxExpr {
    return { kind: "const", val, max: Math.max(0, val) };
  },

  var(name: string, bound: number): IdxExpr {
    if (bound <= 1) return Idx.const(0);
    return { kind: "var", name, max: bound - 1 };
  },

  add(a: IdxExpr, b: IdxExpr): IdxExpr {
    if (a.kind === "const" && a.val === 0) return b;
    if (b.kind === "const" && b.val === 0) return a;
    if (a.kind === "const" && b.kind === "const") return Idx.const(a.val + b.val);
    // Associate constants: (x + c1) + c2 => x + (c1 + c2)
    if (b.kind === "const" && a.kind === "add" && a.b.kind === "const") {
      return Idx.add(a.a, Idx.const(a.b.val + b.val));
    }
    const max = Math.max(0, a.max + (b.kind === "const" ? b.val : b.max));
    return { kind: "add", a, b, max };
  },

  mul(a: IdxExpr, b: IdxExpr): IdxExpr {
    if (a.kind === "const" && a.val === 0) return Idx.const(0);
    if (b.kind === "const" && b.val === 0) return Idx.const(0);
    if (a.kind === "const" && a.val === 1) return b;
    if (b.kind === "const" && b.val === 1) return a;
    if (a.kind === "const" && b.kind === "const") return Idx.const(a.val * b.val);
    // Associate constants: (x * c1) * c2 => x * (c1 * c2)
    if (b.kind === "const" && a.kind === "mul" && a.b.kind === "const") {
      return Idx.mul(a.a, Idx.const(a.b.val * b.val));
    }
    return { kind: "mul", a, b, max: a.max * b.max };
  },

  div(a: IdxExpr, k: number): IdxExpr {
    if (k === 1) return a;
    if (a.kind === "const") return Idx.const(Math.floor(a.val / k));
    if (a.max < k) return Idx.const(0);
    // (x * m) / k when m % k === 0 => x * (m / k)
    if (a.kind === "mul" && a.b.kind === "const" && a.b.val % k === 0) {
      return Idx.mul(a.a, Idx.const(a.b.val / k));
    }
    // (p + q) / k when p is multiple of k and q.max < k => p / k
    if (a.kind === "add") {
      const split = splitDivMod(a, k);
      if (split) return split.quot;
    }
    return { kind: "div", a, b: k, max: Math.floor(a.max / k) };
  },

  mod(a: IdxExpr, k: number): IdxExpr {
    if (k === 1) return Idx.const(0);
    if (a.kind === "const") return Idx.const(((a.val % k) + k) % k);
    if (a.max < k) return a;
    if (a.kind === "mul" && a.b.kind === "const" && a.b.val % k === 0) {
      return Idx.const(0);
    }
    if (a.kind === "add") {
      const split = splitDivMod(a, k);
      if (split) return split.rem;
    }
    return { kind: "mod", a, b: k, max: k - 1 };
  },
};

function isMultipleOf(e: IdxExpr, k: number): IdxExpr | null {
  if (e.kind === "const" && e.val % k === 0) return Idx.const(e.val / k);
  if (e.kind === "mul" && e.b.kind === "const" && e.b.val % k === 0) {
    return Idx.mul(e.a, Idx.const(e.b.val / k));
  }
  if (e.kind === "add") {
    const qa = isMultipleOf(e.a, k);
    const qb = isMultipleOf(e.b, k);
    if (qa && qb) return Idx.add(qa, qb);
  }
  return null;
}

/**
 * Flatten an add-tree into terms, separate terms divisible by `k` from remainder terms.
 * If the sum of remainder terms has `max < k`, then `(P*k + R) / k = P` and `% k = R`!
 */
function splitDivMod(e: IdxExpr, k: number): { quot: IdxExpr; rem: IdxExpr } | null {
  const terms: IdxExpr[] = [];
  const collect = (node: IdxExpr) => {
    if (node.kind === "add") {
      collect(node.a);
      collect(node.b);
    } else {
      terms.push(node);
    }
  };
  collect(e);

  let quot: IdxExpr = Idx.const(0);
  let rem: IdxExpr = Idx.const(0);
  let hasDivisible = false;

  for (const t of terms) {
    // Negative offsets (e.g. from PAD) violate non-negative remainder assumption
    if (t.kind === "const" && t.val < 0) return null;
    const q = isMultipleOf(t, k);
    if (q) {
      quot = Idx.add(quot, q);
      hasDivisible = true;
    } else {
      rem = Idx.add(rem, t);
    }
  }

  if (hasDivisible && rem.max < k) {
    return { quot, rem };
  }
  return null;
}

export const Bool = {
  true(): BoolExpr {
    return { kind: "bconst", val: true };
  },
  false(): BoolExpr {
    return { kind: "bconst", val: false };
  },
  ge(expr: IdxExpr, val: number): BoolExpr {
    if (val <= 0) return Bool.true();
    if (expr.kind === "const") return expr.val >= val ? Bool.true() : Bool.false();
    return { kind: "ge", expr, val };
  },
  lt(expr: IdxExpr, val: number): BoolExpr {
    if (expr.max < val) return Bool.true();
    if (expr.kind === "const") return expr.val < val ? Bool.true() : Bool.false();
    return { kind: "lt", expr, val };
  },
  and(a: BoolExpr, b: BoolExpr): BoolExpr {
    if (a.kind === "bconst") return a.val ? b : Bool.false();
    if (b.kind === "bconst") return b.val ? a : Bool.false();
    return { kind: "and", a, b };
  },
};

export function renderIdxWGSL(e: IdxExpr): string {
  switch (e.kind) {
    case "const":
      return `${e.val}u`;
    case "var":
      return e.name;
    case "add":
      if (e.b.kind === "const" && e.b.val < 0) {
        return `(${renderIdxWGSL(e.a)} - ${-e.b.val}u)`;
      }
      if (e.a.kind === "const" && e.a.val < 0) {
        return `(${renderIdxWGSL(e.b)} - ${-e.a.val}u)`;
      }
      return `(${renderIdxWGSL(e.a)} + ${renderIdxWGSL(e.b)})`;
    case "mul":
      return `(${renderIdxWGSL(e.a)} * ${renderIdxWGSL(e.b)})`;
    case "div":
      return `(${renderIdxWGSL(e.a)} / ${e.b}u)`;
    case "mod":
      return `(${renderIdxWGSL(e.a)} % ${e.b}u)`;
  }
}

export function renderBoolWGSL(b: BoolExpr): string {
  switch (b.kind) {
    case "bconst":
      return b.val ? "true" : "false";
    case "ge":
      return `(${renderIdxWGSL(b.expr)} >= ${b.val}u)`;
    case "lt":
      return `(${renderIdxWGSL(b.expr)} < ${b.val}u)`;
    case "and":
      return `(${renderBoolWGSL(b.a)} && ${renderBoolWGSL(b.b)})`;
  }
}

/**
 * Flatten multi-dimensional indices into a contiguous 1D offset for `shape`.
 */
export function flattenIndices(indices: readonly IdxExpr[], shape: readonly number[]): IdxExpr {
  let linear: IdxExpr = Idx.const(0);
  let stride = 1;
  for (let i = shape.length - 1; i >= 0; i--) {
    if (shape[i]! > 1) {
      linear = Idx.add(linear, Idx.mul(indices[i]!, Idx.const(stride)));
    }
    stride *= shape[i]!;
  }
  return linear;
}

/**
 * Unravel a 1D linear index into multi-dimensional indices for `shape`.
 */
export function unravelIndex(linear: IdxExpr, shape: readonly number[]): IdxExpr[] {
  const out: IdxExpr[] = new Array(shape.length);
  let stride = 1;
  for (let i = shape.length - 1; i >= 0; i--) {
    const dim = shape[i]!;
    if (dim <= 1) {
      out[i] = Idx.const(0);
    } else if (i === 0) {
      out[i] = Idx.div(linear, stride);
    } else {
      out[i] = Idx.mod(Idx.div(linear, stride), dim);
    }
    stride *= dim;
  }
  return out;
}

/**
 * Propagate output indices backward across a single movement op (Mini-Rangeify!).
 */
export function applyMovementBackward(
  op: "RESHAPE" | "PERMUTE" | "EXPAND" | "PAD" | "SHRINK",
  arg: unknown,
  inShape: readonly number[],
  outShape: readonly number[],
  outIdx: readonly IdxExpr[],
  valid: BoolExpr,
): { idx: IdxExpr[]; valid: BoolExpr } {
  switch (op) {
    case "RESHAPE": {
      const linear = flattenIndices(outIdx, outShape);
      return { idx: unravelIndex(linear, inShape), valid };
    }
    case "PERMUTE": {
      const order = arg as number[];
      const inIdx: IdxExpr[] = new Array(inShape.length);
      for (let outAxis = 0; outAxis < order.length; outAxis++) {
        inIdx[order[outAxis]!] = outIdx[outAxis]!;
      }
      return { idx: inIdx, valid };
    }
    case "EXPAND": {
      const inIdx = inShape.map((dim, i) => (dim === 1 ? Idx.const(0) : outIdx[i]!));
      return { idx: inIdx, valid };
    }
    case "SHRINK": {
      const bounds = arg as [number, number][];
      const inIdx = outIdx.map((r, i) => Idx.add(r, Idx.const(bounds[i]![0])));
      return { idx: inIdx, valid };
    }
    case "PAD": {
      const padding = arg as [number, number][];
      let nextValid = valid;
      const inIdx = outIdx.map((r, i) => {
        const [lo] = padding[i]!;
        const dim = inShape[i]!;
        if (lo > 0) nextValid = Bool.and(nextValid, Bool.ge(r, lo));
        if (lo + dim < outShape[i]!) {
          nextValid = Bool.and(nextValid, Bool.lt(r, lo + dim));
        }
        // Note: in WGSL we guard with `select(0.0, load, valid)`, and clamp/subtract safely
        return lo === 0 ? r : Idx.add(r, Idx.const(-lo));
      });
      return { idx: inIdx, valid: nextValid };
    }
  }
}
