/**
 * Sequence -> SimpleFold input features (single protein chain).
 *
 * Mirrors the Boltz featurizer + `ProteinDataProcessor.preprocess_inference` used by
 * apple/ml-simplefold: every residue contributes its heavy atoms with the CCD reference
 * conformer, atoms are padded up to a multiple of 32 (the local-attention query window),
 * and pad atoms keep all-zero features exactly like the reference.
 */

export interface ResidueAtom {
  readonly name: string;
  readonly element: number;
  readonly charge: number;
  /** Reference conformer position in Angstrom. */
  readonly pos: readonly [number, number, number];
}

export interface ResidueTable {
  readonly refScale: number;
  readonly coordScale: number;
  readonly residues: Readonly<Record<string, { readonly resType: number; readonly atoms: readonly ResidueAtom[] }>>;
}

export interface FoldFeatures {
  readonly sequence: string;
  /** Residue (token) count. */
  readonly M: number;
  /** Atom count padded to a multiple of 32. */
  readonly N: number;
  /** Real (non-pad) atom count. */
  readonly nAtoms: number;
  /** Model-space coordinate scale: Angstrom = model units * coordScale. */
  readonly coordScale: number;
  /** `[N, 3]` reference conformer positions divided by `refScale`. */
  readonly refPos: Float32Array;
  readonly refCharge: Float32Array;
  /** `[N]` 1 for real atoms, 0 for pad atoms. */
  readonly atomPadMask: Float32Array;
  readonly refElement: Int32Array;
  /** `[N, 4]` atom name characters encoded as `charCode - 32` (0 = empty). */
  readonly refAtomNameChars: Int32Array;
  /** `[N]` owning residue index (0 for pad atoms, matching `argmax` of an all-zero row). */
  readonly atomToToken: Int32Array;
  /** `[N]` running residue id used by the atom RoPE (0 for pad atoms). */
  readonly refSpaceUid: Int32Array;
  readonly residueIndex: Int32Array;
  readonly resType: Int32Array;
  /** `[M, 2]` (first atom, atom count) per residue. */
  readonly residueAtomRange: Uint32Array;
  /** `[M]` atom index of each residue's C-alpha. */
  readonly caIndex: Int32Array;
  readonly atomNames: readonly string[];
}

export const ATOM_QUERY_WINDOW = 32;
export const ATOM_KEY_WINDOW = 128;
export const FOURIER_NUM_FREQS = 128;
export const FOURIER_DIM = 3 + 3 * FOURIER_NUM_FREQS * 2; // 771
export const AA_POS_DIM = 769;
export const ATOM_FEAT_DIM = FOURIER_DIM + AA_POS_DIM + 427; // 1967
const NUM_RES_TOKENS = 33;
const NUM_ELEMENTS = 128;

export const AMINO_ACIDS = "ARNDCQEGHILKMFPSTWYV";

/** Strip whitespace / FASTA headers and validate against the 20 standard amino acids. */
export function cleanSequence(raw: string): { sequence: string; invalid: string[] } {
  const lines = raw.split(/\r?\n/).filter((l) => !l.trim().startsWith(">"));
  const seq = lines.join("").replace(/\s+/g, "").toUpperCase();
  const invalid = Array.from(new Set(Array.from(seq).filter((c) => !AMINO_ACIDS.includes(c))));
  return { sequence: seq, invalid };
}

export function buildFoldFeatures(sequence: string, table: ResidueTable): FoldFeatures {
  const M = sequence.length;
  if (M === 0) throw new Error("[fold] empty sequence");
  let nAtoms = 0;
  for (const aa of sequence) {
    const res = table.residues[aa];
    if (!res) throw new Error(`[fold] unsupported residue '${aa}' (only the 20 standard amino acids)`);
    nAtoms += res.atoms.length;
  }
  const N = Math.ceil(nAtoms / ATOM_QUERY_WINDOW) * ATOM_QUERY_WINDOW;

  const refPos = new Float32Array(N * 3);
  const refCharge = new Float32Array(N);
  const atomPadMask = new Float32Array(N);
  const refElement = new Int32Array(N);
  const refAtomNameChars = new Int32Array(N * 4);
  const atomToToken = new Int32Array(N);
  const refSpaceUid = new Int32Array(N);
  const residueIndex = new Int32Array(M);
  const resType = new Int32Array(M);
  const residueAtomRange = new Uint32Array(M * 2);
  const caIndex = new Int32Array(M);
  const atomNames: string[] = [];

  let a = 0;
  for (let m = 0; m < M; m++) {
    const res = table.residues[sequence[m]!]!;
    residueIndex[m] = m;
    resType[m] = res.resType;
    residueAtomRange[m * 2] = a;
    residueAtomRange[m * 2 + 1] = res.atoms.length;
    for (const atom of res.atoms) {
      refPos[a * 3] = atom.pos[0] / table.refScale;
      refPos[a * 3 + 1] = atom.pos[1] / table.refScale;
      refPos[a * 3 + 2] = atom.pos[2] / table.refScale;
      refCharge[a] = atom.charge;
      atomPadMask[a] = 1;
      refElement[a] = atom.element;
      for (let c = 0; c < Math.min(4, atom.name.length); c++) {
        refAtomNameChars[a * 4 + c] = atom.name.charCodeAt(c) - 32;
      }
      atomToToken[a] = m;
      refSpaceUid[a] = m;
      if (atom.name === "CA") caIndex[m] = a;
      atomNames.push(atom.name);
      a++;
    }
  }

  return {
    sequence,
    M,
    N,
    nAtoms,
    coordScale: table.coordScale,
    refPos,
    refCharge,
    atomPadMask,
    refElement,
    refAtomNameChars,
    atomToToken,
    refSpaceUid,
    residueIndex,
    resType,
    residueAtomRange,
    caIndex,
    atomNames,
  };
}

/** `torch.linspace(start, end, steps)` in f32 (same two-sided evaluation as PyTorch). */
function linspaceF32(start: number, end: number, steps: number): Float32Array {
  const out = new Float32Array(steps);
  const step = Math.fround((end - start) / (steps - 1));
  const halfway = Math.floor(steps / 2);
  for (let i = 0; i < steps; i++) {
    out[i] = i < halfway ? start + Math.fround(i * step) : end - Math.fround((steps - 1 - i) * step);
  }
  return out;
}

/** `2^linspace(0, 12, 128)` rounded to f32, exactly as `FourierPositionEncoding.freq_bands`. */
export function fourierFreqBands(): Float32Array {
  return linspaceF32(0, 12, FOURIER_NUM_FREQS).map((e) => Math.pow(2, e));
}

/**
 * Constant per-sequence atom feature matrix `[N, 1967]` fed to `atom_feat_proj`:
 *   fourier(ref_pos)[771] | residue features[41] | residue-position encoding[769] |
 *   charge[1] | pad mask[1] | element one-hot[128] | atom-name one-hot[4 * 64]
 */
export function buildAtomFeatureMatrix(f: FoldFeatures): Float32Array {
  const D = ATOM_FEAT_DIM;
  const out = new Float32Array(f.N * D);
  const freqs = fourierFreqBands();
  const nf = FOURIER_NUM_FREQS;

  // `AbsolutePositionEncoding`: omega = pi * 2^linspace(0, log2(224) - 1, 384)
  const half = 384;
  const omega = linspaceF32(0, Math.log2(224) - 1, half).map(
    (e) => Math.fround(Math.pow(2, e)) * Math.fround(Math.PI),
  );

  for (let n = 0; n < f.N; n++) {
    const row = n * D;
    const real = f.atomPadMask[n]! > 0;
    // 1. Fourier encoding of the reference conformer position
    for (let d = 0; d < 3; d++) {
      const p = f.refPos[n * 3 + d]!;
      out[row + d] = p;
      for (let k = 0; k < nf; k++) {
        const arg = Math.fround(p * freqs[k]!);
        out[row + 3 + d * nf + k] = Math.sin(arg);
        out[row + 3 + 3 * nf + d * nf + k] = Math.cos(arg);
      }
    }
    let o = row + FOURIER_DIM;
    // 2. Residue features: mol_type one-hot[4] | res_type one-hot[33] | pocket one-hot[4]
    if (real) {
      out[o] = 1; // PROTEIN
      out[o + 4 + f.resType[f.atomToToken[n]!]!] = 1;
      out[o + 4 + NUM_RES_TOKENS] = 1; // UNSPECIFIED pocket
    }
    o += 41;
    // 3. Residue-position encoding: sin[384] | cos[384] | index
    const tok = f.atomToToken[n]!;
    for (let i = 0; i < half; i++) {
      const arg = Math.fround(tok * omega[i]!);
      out[o + i] = Math.sin(arg);
      out[o + half + i] = Math.cos(arg);
    }
    out[o + 2 * half] = tok;
    o += AA_POS_DIM;
    // 4. Charge, pad mask, element, atom-name characters
    out[o] = f.refCharge[n]!;
    out[o + 1] = f.atomPadMask[n]!;
    o += 2;
    if (real) {
      out[o + f.refElement[n]!] = 1;
      for (let c = 0; c < 4; c++) out[o + NUM_ELEMENTS + c * 64 + (f.refAtomNameChars[n * 4 + c]! % 64)] = 1;
    }
  }
  return out;
}

/**
 * Axial RoPE table `[rows, 64]` = `cos[32] | sin[32]` for 4 position axes x 8 frequencies
 * (`AxialRotaryPositionEncoding(in_dim=4, head_dim=64, base=100)`).
 */
export function buildAxialRopeTable(pos4: Float32Array, rows: number): Float32Array {
  const out = new Float32Array(rows * 64);
  const freq = new Float32Array(8);
  for (let j = 0; j < 8; j++) freq[j] = 1 / Math.fround(Math.pow(100, Math.fround((8 * j) / 64)));
  for (let r = 0; r < rows; r++) {
    for (let axis = 0; axis < 4; axis++) {
      const p = pos4[r * 4 + axis]!;
      for (let j = 0; j < 8; j++) {
        const ang = Math.fround(p * freq[j]!);
        out[r * 64 + axis * 8 + j] = Math.cos(ang);
        out[r * 64 + 32 + axis * 8 + j] = Math.sin(ang);
      }
    }
  }
  return out;
}

/** Atom RoPE positions `[N, 4]` = (residue uid, ref_pos xyz). */
export function atomRopePositions(f: FoldFeatures): Float32Array {
  const out = new Float32Array(f.N * 4);
  for (let n = 0; n < f.N; n++) {
    out[n * 4] = f.refSpaceUid[n]!;
    out[n * 4 + 1] = f.refPos[n * 3]!;
    out[n * 4 + 2] = f.refPos[n * 3 + 1]!;
    out[n * 4 + 3] = f.refPos[n * 3 + 2]!;
  }
  return out;
}

/** Residue RoPE positions `[M, 4]` = (residue index, entity, asym, sym) with a single chain. */
export function tokenRopePositions(f: FoldFeatures): Float32Array {
  const out = new Float32Array(f.M * 4);
  for (let m = 0; m < f.M; m++) out[m * 4] = f.residueIndex[m]!;
  return out;
}

/** Write heavy-atom coordinates (Angstrom) as a PDB file. */
export function toPdb(f: FoldFeatures, coords: Float32Array, table: ResidueTable): string {
  const three: Record<string, string> = {
    A: "ALA", R: "ARG", N: "ASN", D: "ASP", C: "CYS", Q: "GLN", E: "GLU", G: "GLY", H: "HIS", I: "ILE",
    L: "LEU", K: "LYS", M: "MET", F: "PHE", P: "PRO", S: "SER", T: "THR", W: "TRP", Y: "TYR", V: "VAL",
  };
  const elem: Record<number, string> = { 6: "C", 7: "N", 8: "O", 16: "S" };
  const lines: string[] = [];
  let a = 0;
  for (let m = 0; m < f.M; m++) {
    const aa = f.sequence[m]!;
    for (const atom of table.residues[aa]!.atoms) {
      const name = atom.name.length < 4 ? ` ${atom.name}`.padEnd(4) : atom.name;
      const x = coords[a * 3]!.toFixed(3).padStart(8);
      const y = coords[a * 3 + 1]!.toFixed(3).padStart(8);
      const z = coords[a * 3 + 2]!.toFixed(3).padStart(8);
      lines.push(
        `ATOM  ${String(a + 1).padStart(5)} ${name} ${three[aa]} A${String(m + 1).padStart(4)}    ${x}${y}${z}  1.00  0.00          ${(elem[atom.element] ?? "X").padStart(2)}`,
      );
      a++;
    }
  }
  lines.push("END");
  return lines.join("\n");
}
