/**
 * Secondary structure from backbone coordinates, following DSSP (Kabsch & Sander, 1983):
 * backbone hydrogen bonds from the electrostatic model, alpha helices from consecutive
 * i -> i+4 turns, beta strands from parallel / antiparallel bridge patterns.
 */
import type { FoldFeatures } from "./features.js";

export const SS_COIL = 0;
export const SS_HELIX = 1;
export const SS_STRAND = 2;

/** DSSP coupling constant: 0.084 e^2 * 332 kcal/mol/A. */
const Q = 27.888;
const HBOND_CUTOFF = -0.5;

/**
 * Per-residue secondary structure (`SS_COIL` / `SS_HELIX` / `SS_STRAND`) for heavy-atom
 * coordinates in Angstrom. Every residue's first four atoms are N, CA, C, O.
 */
export function assignSecondaryStructure(feats: FoldFeatures, coords: ArrayLike<number>): Uint8Array {
  const M = feats.M;
  const ss = new Uint8Array(M);
  if (M < 5) return ss;
  const at = (m: number, k: number): number => (feats.residueAtomRange[m * 2]! + k) * 3;
  const dist = (a: number, b: number): number =>
    Math.hypot(coords[a]! - coords[b]!, coords[a + 1]! - coords[b + 1]!, coords[a + 2]! - coords[b + 2]!);

  // Amide hydrogen: 1 A from N along the previous residue's O -> C direction
  const h = new Float64Array(M * 3);
  const hasH = new Uint8Array(M);
  for (let m = 1; m < M; m++) {
    if (feats.sequence[m] === "P") continue;
    const c = at(m - 1, 2);
    const o = at(m - 1, 3);
    const n = at(m, 0);
    const len = dist(c, o);
    if (len < 1e-6) continue;
    for (let d = 0; d < 3; d++) h[m * 3 + d] = coords[n + d]! + (coords[c + d]! - coords[o + d]!) / len;
    hasH[m] = 1;
  }

  // Only a physically plausible backbone can carry secondary structure. Early sampler frames are
  // noise or a collapsed blob where atoms sit almost on top of each other, which would otherwise
  // score as a dense web of "hydrogen bonds": require consecutive C-alphas ~3.8 A apart and
  // sane peptide bond lengths around each residue.
  const sane = new Uint8Array(M);
  for (let m = 0; m < M; m++) {
    const prevOk = m === 0 || Math.abs(dist(at(m - 1, 1), at(m, 1)) - 3.8) < 0.5;
    const nextOk = m === M - 1 || Math.abs(dist(at(m, 1), at(m + 1, 1)) - 3.8) < 0.5;
    const co = dist(at(m, 2), at(m, 3));
    const nca = dist(at(m, 0), at(m, 1));
    sane[m] = prevOk && nextOk && co > 1.0 && co < 1.5 && nca > 1.2 && nca < 1.7 ? 1 : 0;
  }

  /** hb[i * M + j] = 1 when C=O of residue i accepts a hydrogen bond from N-H of residue j. */
  const hb = new Uint8Array(M * M);
  for (let i = 0; i < M; i++) {
    if (!sane[i]) continue;
    const c = at(i, 2);
    const o = at(i, 3);
    const cai = at(i, 1);
    for (let j = 0; j < M; j++) {
      if (Math.abs(i - j) < 2 || !hasH[j] || !sane[j]) continue;
      if (dist(cai, at(j, 1)) > 9) continue;
      const n = at(j, 0);
      const hx = h[j * 3]!;
      const hy = h[j * 3 + 1]!;
      const hz = h[j * 3 + 2]!;
      const dOH = Math.hypot(coords[o]! - hx, coords[o + 1]! - hy, coords[o + 2]! - hz);
      const dCH = Math.hypot(coords[c]! - hx, coords[c + 1]! - hy, coords[c + 2]! - hz);
      const dON = dist(o, n);
      const dCN = dist(c, n);
      if (dON < 2.3 || dOH < 1.3) continue; // closer than any real hydrogen bond
      if (Q * (1 / dON + 1 / dCH - 1 / dOH - 1 / dCN) < HBOND_CUTOFF) hb[i * M + j] = 1;
    }
  }
  const bond = (i: number, j: number): boolean => i >= 0 && j >= 0 && i < M && j < M && hb[i * M + j] === 1;

  // Alpha helix: two consecutive 4-turns starting at i-1 and i put residues i..i+3 in a helix
  for (let i = 1; i + 4 < M; i++) {
    if (bond(i - 1, i + 3) && bond(i, i + 4)) for (let k = i; k <= i + 3; k++) ss[k] = SS_HELIX;
  }

  // Beta bridges
  const strand = new Uint8Array(M);
  for (let i = 1; i < M - 1; i++) {
    for (let j = i + 3; j < M - 1; j++) {
      const anti = (bond(i, j) && bond(j, i)) || (bond(i - 1, j + 1) && bond(j - 1, i + 1));
      const para = (bond(i - 1, j) && bond(j, i + 1)) || (bond(j - 1, i) && bond(i, j + 1));
      if (anti || para) {
        strand[i] = 1;
        strand[j] = 1;
      }
    }
  }
  // Close single-residue gaps (beta bulges), then drop isolated one-residue bridges
  for (let i = 1; i < M - 1; i++) if (!strand[i] && strand[i - 1] && strand[i + 1]) strand[i] = 2;
  for (let i = 0; i < M; i++) {
    if (!strand[i]) continue;
    const alone = !(i > 0 && strand[i - 1]) && !(i < M - 1 && strand[i + 1]);
    if (!alone && ss[i] === SS_COIL) ss[i] = SS_STRAND;
  }
  return ss;
}

/** One-letter summary string (`H`, `E`, `-`) for logs and tests. */
export function secondaryStructureString(ss: Uint8Array): string {
  let out = "";
  for (const v of ss) out += v === SS_HELIX ? "H" : v === SS_STRAND ? "E" : "-";
  return out;
}
