import { grad } from "../autograd.js";
import type { Tensor } from "../tensor.js";

/**
 * Purely functional SGD update (fuses directly inside jit()!).
 */
export function sgdStep(
  params: readonly Tensor[],
  grads: readonly Tensor[],
  lr: number,
): Tensor[] {
  return params.map((p, i) => p.sub(grads[i]!.mul(lr)));
}

export interface AdamState {
  readonly m: Tensor[];
  readonly v: Tensor[];
}

/**
 * Purely functional Adam update (fuses directly inside jit()!).
 * `step` is 1-indexed (1, 2, 3, ...).
 */
export function adamStep(
  params: readonly Tensor[],
  grads: readonly Tensor[],
  m: readonly Tensor[],
  v: readonly Tensor[],
  step: number,
  lr = 1e-3,
  beta1 = 0.9,
  beta2 = 0.999,
  eps = 1e-8,
): { params: Tensor[]; m: Tensor[]; v: Tensor[] } {
  const bc1 = 1 - Math.pow(beta1, step);
  const bc2 = 1 - Math.pow(beta2, step);
  const newParams: Tensor[] = [];
  const newM: Tensor[] = [];
  const newV: Tensor[] = [];

  for (let i = 0; i < params.length; i++) {
    const g = grads[i]!;
    const mi = m[i]!.mul(beta1).add(g.mul(1 - beta1));
    const vi = v[i]!.mul(beta2).add(g.mul(g).mul(1 - beta2));
    const mHat = mi.div(bc1);
    const vHat = vi.div(bc2);
    const pi = params[i]!.sub(mHat.mul(lr).div(vHat.sqrt().add(eps)));
    newParams.push(pi);
    newM.push(mi);
    newV.push(vi);
  }

  return { params: newParams, m: newM, v: newV };
}

/**
 * Convenience helper returning `[loss, ...grads]` for functional training loops.
 */
export function valueAndGrad(
  lossFn: () => Tensor,
  params: readonly Tensor[],
): { loss: Tensor; grads: Tensor[] } {
  const loss = lossFn();
  const grads = grad(loss, params);
  return { loss, grads };
}
