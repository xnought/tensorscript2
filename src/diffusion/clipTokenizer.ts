/**
 * Zero-dependency OpenCLIP / CLIP Byte-Level BPE Tokenizer (`vocab.json` + `merges.txt`).
 * Matches HuggingFace `CLIPTokenizer` for SD-Turbo (`bos=49406`, `eos=49407`, `pad=0`, `maxLen=77`).
 */

function bytesToUnicode(): Map<number, string> {
  const bs: number[] = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const map = new Map<number, string>();
  for (let i = 0; i < bs.length; i++) {
    map.set(bs[i]!, String.fromCharCode(cs[i]!));
  }
  return map;
}

const BYTE_ENCODER = bytesToUnicode();
const textEncoder = new TextEncoder();

export interface ClipTokenized {
  readonly ids: Uint32Array; // length 77
  readonly tokens: readonly string[]; // human-readable tokens for active positions (for heatmap UI)
  readonly activeCount: number; // number of non-padding tokens (including BOS & EOS)
}

export class ClipTokenizer {
  private readonly encoder: Map<string, number>;
  private readonly decoder: Map<number, string>;
  private readonly bpeRanks: Map<string, number>;
  private readonly cache = new Map<string, string[]>();

  readonly bosId = 49406;
  readonly eosId = 49407;
  readonly padId: number; // SD-Turbo / OpenCLIP ViT-H uses pad_token="!" (id 0)
  readonly maxLen = 77;

  constructor(vocabJson: Record<string, number>, mergesText: string, padId = 0) {
    this.padId = padId;
    this.encoder = new Map<string, number>();
    this.decoder = new Map<number, string>();
    for (const [tok, id] of Object.entries(vocabJson)) {
      this.encoder.set(tok, id);
      this.decoder.set(id, tok);
    }

    this.bpeRanks = new Map<string, number>();
    const lines = mergesText.split(/\r?\n/);
    // CLIP merges.txt has header on line 0 and 48894 merges (up to line 49152 - 256 - 2)
    let rank = 0;
    for (let i = 1; i < lines.length; i++) {
      const line = lines[i]!.trim();
      if (!line) continue;
      this.bpeRanks.set(line, rank++);
    }
  }

  private bpe(token: string): string[] {
    const cached = this.cache.get(token);
    if (cached) return cached;

    let word = Array.from(token);
    if (word.length === 0) return [];
    word[word.length - 1] = word[word.length - 1] + "</w>";

    while (word.length > 1) {
      let bestRank = Infinity;
      let bestPair: [string, string] | null = null;
      for (let i = 0; i < word.length - 1; i++) {
        const key = `${word[i]} ${word[i + 1]}`;
        const r = this.bpeRanks.get(key);
        if (r !== undefined && r < bestRank) {
          bestRank = r;
          bestPair = [word[i]!, word[i + 1]!];
        }
      }
      if (!bestPair) break;

      const [first, second] = bestPair;
      const next: string[] = [];
      let i = 0;
      while (i < word.length) {
        if (i < word.length - 1 && word[i] === first && word[i + 1] === second) {
          next.push(first + second);
          i += 2;
        } else {
          next.push(word[i]!);
          i += 1;
        }
      }
      word = next;
    }

    this.cache.set(token, word);
    return word;
  }

  encode(prompt: string): ClipTokenized {
    const cleaned = prompt.trim().replace(/\s+/g, " ").toLowerCase();
    const ids = new Uint32Array(this.maxLen);
    ids.fill(this.padId);

    const outIds: number[] = [this.bosId];
    const outTokens: string[] = ["<BOS>"];

    // Standard CLIP pre-tokenization regex
    const pat = /<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+/gu;
    const matches = cleaned.match(pat) ?? [];

    for (const m of matches) {
      const bytes = textEncoder.encode(m);
      let byteStr = "";
      for (let i = 0; i < bytes.length; i++) {
        byteStr += BYTE_ENCODER.get(bytes[i]!) ?? "";
      }
      const bpeToks = this.bpe(byteStr);
      for (const bt of bpeToks) {
        if (outIds.length >= this.maxLen - 1) break;
        const id = this.encoder.get(bt);
        if (id !== undefined) {
          outIds.push(id);
          outTokens.push(bt.replace(/<\/w>$/, ""));
        }
      }
      if (outIds.length >= this.maxLen - 1) break;
    }

    outIds.push(this.eosId);
    outTokens.push("<EOS>");

    for (let i = 0; i < outIds.length; i++) {
      ids[i] = outIds[i]!;
    }

    return { ids, tokens: outTokens, activeCount: outIds.length };
  }
}
