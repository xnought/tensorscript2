/**
 * Structure comparison utilities: optimal superposition (Horn's quaternion method), RMSD and
 * TM-score for two equal-length point sets (C-alpha traces), and simple geometry checks.
 */

export interface Superposition {
  /** Row-major 3x3 rotation applied to the mobile set after centering. */
  readonly rot: Float64Array;
  readonly mobileCenter: [number, number, number];
  readonly targetCenter: [number, number, number];
  readonly rmsd: number;
}

function centroid(p: ArrayLike<number>, idx: readonly number[] | null, n: number): [number, number, number] {
  let x = 0;
  let y = 0;
  let z = 0;
  const count = idx ? idx.length : n;
  for (let k = 0; k < count; k++) {
    const i = idx ? idx[k]! : k;
    x += p[i * 3]!;
    y += p[i * 3 + 1]!;
    z += p[i * 3 + 2]!;
  }
  return [x / count, y / count, z / count];
}

/** Largest-eigenvalue eigenvector of a symmetric 4x4 matrix (cyclic Jacobi). */
function topEigenvector4(a: number[][]): number[] {
  const v = [
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
  ];
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let i = 0; i < 4; i++) for (let j = i + 1; j < 4; j++) off += a[i]![j]! * a[i]![j]!;
    if (off < 1e-22) break;
    for (let p = 0; p < 4; p++) {
      for (let q = p + 1; q < 4; q++) {
        if (Math.abs(a[p]![q]!) < 1e-300) continue;
        const theta = (a[q]![q]! - a[p]![p]!) / (2 * a[p]![q]!);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < 4; k++) {
          const akp = a[k]![p]!;
          const akq = a[k]![q]!;
          a[k]![p] = c * akp - s * akq;
          a[k]![q] = s * akp + c * akq;
        }
        for (let k = 0; k < 4; k++) {
          const apk = a[p]![k]!;
          const aqk = a[q]![k]!;
          a[p]![k] = c * apk - s * aqk;
          a[q]![k] = s * apk + c * aqk;
        }
        for (let k = 0; k < 4; k++) {
          const vkp = v[k]![p]!;
          const vkq = v[k]![q]!;
          v[k]![p] = c * vkp - s * vkq;
          v[k]![q] = s * vkp + c * vkq;
        }
      }
    }
  }
  let best = 0;
  for (let i = 1; i < 4; i++) if (a[i]![i]! > a[best]![best]!) best = i;
  return [v[0]![best]!, v[1]![best]!, v[2]![best]!, v[3]![best]!];
}

/**
 * Least-squares rigid superposition of `mobile` onto `target` (both `[n, 3]`), optionally using
 * only the point pairs listed in `subset`.
 */
export function superpose(
  mobile: ArrayLike<number>,
  target: ArrayLike<number>,
  n: number,
  subset: readonly number[] | null = null,
): Superposition {
  const mc = centroid(mobile, subset, n);
  const tc = centroid(target, subset, n);
  const count = subset ? subset.length : n;
  let sxx = 0, sxy = 0, sxz = 0, syx = 0, syy = 0, syz = 0, szx = 0, szy = 0, szz = 0;
  let e0 = 0;
  for (let k = 0; k < count; k++) {
    const i = subset ? subset[k]! : k;
    const ax = mobile[i * 3]! - mc[0];
    const ay = mobile[i * 3 + 1]! - mc[1];
    const az = mobile[i * 3 + 2]! - mc[2];
    const bx = target[i * 3]! - tc[0];
    const by = target[i * 3 + 1]! - tc[1];
    const bz = target[i * 3 + 2]! - tc[2];
    sxx += ax * bx; sxy += ax * by; sxz += ax * bz;
    syx += ay * bx; syy += ay * by; syz += ay * bz;
    szx += az * bx; szy += az * by; szz += az * bz;
    e0 += ax * ax + ay * ay + az * az + bx * bx + by * by + bz * bz;
  }
  const nMat = [
    [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
    [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
    [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
    [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
  ];
  const q = topEigenvector4(nMat.map((r) => r.slice())); // Jacobi diagonalizes its argument in place
  const norm = Math.hypot(q[0]!, q[1]!, q[2]!, q[3]!);
  const [w, x, y, z] = [q[0]! / norm, q[1]! / norm, q[2]! / norm, q[3]! / norm];
  const rot = new Float64Array([
    w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z,
  ]);
  // lambda_max = q^T N q
  let lambda = 0;
  const qq = [w, x, y, z];
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) lambda += qq[i]! * nMat[i]![j]! * qq[j]!;
  const rmsd = Math.sqrt(Math.max(0, (e0 - 2 * lambda) / count));
  return { rot, mobileCenter: mc, targetCenter: tc, rmsd };
}

/** Apply a superposition to `[n, 3]` points, returning coordinates in the target's frame. */
export function applySuperposition(points: ArrayLike<number>, n: number, sp: Superposition): Float32Array {
  const out = new Float32Array(n * 3);
  const r = sp.rot;
  for (let i = 0; i < n; i++) {
    const x = points[i * 3]! - sp.mobileCenter[0];
    const y = points[i * 3 + 1]! - sp.mobileCenter[1];
    const z = points[i * 3 + 2]! - sp.mobileCenter[2];
    out[i * 3] = r[0]! * x + r[1]! * y + r[2]! * z + sp.targetCenter[0];
    out[i * 3 + 1] = r[3]! * x + r[4]! * y + r[5]! * z + sp.targetCenter[1];
    out[i * 3 + 2] = r[6]! * x + r[7]! * y + r[8]! * z + sp.targetCenter[2];
  }
  return out;
}

export interface StructureScore {
  /** C-alpha RMSD after optimal superposition, in the input units (Angstrom). */
  readonly rmsd: number;
  /** TM-score normalized by the chain length (1 = identical fold, > 0.5 = same fold). */
  readonly tm: number;
}

/**
 * RMSD + TM-score of a predicted C-alpha trace against a reference of the same length and
 * residue order. TM-score is maximized over superpositions with the usual heuristic search:
 * start from the global fit and from local fragments, then iteratively refit on the residues
 * that currently lie within a distance cutoff.
 */
export function scoreStructure(pred: ArrayLike<number>, ref: ArrayLike<number>, n: number): StructureScore {
  const global = superpose(pred, ref, n);
  const d0 = n > 21 ? Math.max(0.5, 1.24 * Math.cbrt(n - 15) - 1.8) : 0.5;
  const tmOf = (sp: Superposition): { tm: number; dist: Float64Array } => {
    const moved = applySuperposition(pred, n, sp);
    const dist = new Float64Array(n);
    let tm = 0;
    for (let i = 0; i < n; i++) {
      const d = Math.hypot(moved[i * 3]! - ref[i * 3]!, moved[i * 3 + 1]! - ref[i * 3 + 1]!, moved[i * 3 + 2]! - ref[i * 3 + 2]!);
      dist[i] = d;
      tm += 1 / (1 + (d / d0) * (d / d0));
    }
    return { tm: tm / n, dist };
  };

  let best = tmOf(global);
  const seeds: number[][] = [];
  for (const frag of [n, Math.floor(n / 2), Math.floor(n / 4), 8]) {
    const len = Math.max(4, Math.min(n, frag));
    const stride = Math.max(1, Math.floor(len / 2));
    for (let start = 0; start + len <= n; start += stride) {
      seeds.push(Array.from({ length: len }, (_, k) => start + k));
    }
  }
  for (const seed of seeds) {
    let subset = seed;
    for (let iter = 0; iter < 12; iter++) {
      if (subset.length < 3) break;
      const sp = superpose(pred, ref, n, subset);
      const cur = tmOf(sp);
      if (cur.tm > best.tm) {
        best = cur;
      }
      const cutoff = Math.max(d0, 2) + (iter < 4 ? 2 : 0);
      const next: number[] = [];
      for (let i = 0; i < n; i++) if (cur.dist[i]! < cutoff) next.push(i);
      if (next.length === subset.length && next.every((v, k) => v === subset[k])) break;
      subset = next;
    }
  }
  return { rmsd: global.rmsd, tm: best.tm };
}

/** Mean and worst deviation of consecutive C-alpha distances from the ideal 3.8 A. */
export function caBondStats(ca: ArrayLike<number>, n: number): { mean: number; maxDeviation: number } {
  let sum = 0;
  let worst = 0;
  for (let i = 1; i < n; i++) {
    const d = Math.hypot(ca[i * 3]! - ca[(i - 1) * 3]!, ca[i * 3 + 1]! - ca[(i - 1) * 3 + 1]!, ca[i * 3 + 2]! - ca[(i - 1) * 3 + 2]!);
    sum += d;
    worst = Math.max(worst, Math.abs(d - 3.8));
  }
  return { mean: n > 1 ? sum / (n - 1) : 0, maxDeviation: worst };
}

/** Radius of gyration of `[n, 3]` points. */
export function radiusOfGyration(p: ArrayLike<number>, n: number): number {
  const c = centroid(p, null, n);
  let ss = 0;
  for (let i = 0; i < n; i++) {
    ss += (p[i * 3]! - c[0]) ** 2 + (p[i * 3 + 1]! - c[1]) ** 2 + (p[i * 3 + 2]! - c[2]) ** 2;
  }
  return Math.sqrt(ss / n);
}
