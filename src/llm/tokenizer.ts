/**
 * Zero-dependency GPT-2 byte-level BPE tokenizer loaded directly from GGUF metadata.
 * Supports both IBM Granite 3.1 (`granitemoe`) and Qwen3 (`qwen3`) vocabularies & chat templates.
 */
import type { GgufFile } from "./gguf.js";

function buildByteToUnicode(): { b2u: string[]; u2b: Map<string, number> } {
  const bs: number[] = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = [...bs];
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const b2u = new Array<string>(256);
  const u2b = new Map<string, number>();
  for (let i = 0; i < bs.length; i++) {
    const ch = String.fromCodePoint(cs[i]!);
    b2u[bs[i]!] = ch;
    u2b.set(ch, bs[i]!);
  }
  return { b2u, u2b };
}

const { b2u: BYTE_TO_UNICODE, u2b: UNICODE_TO_BYTE } = buildByteToUnicode();
const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder("utf-8", { fatal: false });

export interface ChatMessage {
  role: "system" | "user" | "assistant";
  content: string;
}

export class GgufTokenizer {
  readonly vocab: readonly string[];
  readonly tokenToId: ReadonlyMap<string, number>;
  readonly merges: ReadonlyMap<string, number>;
  readonly specialTokens: readonly { text: string; id: number }[];
  readonly eosTokenId: number;
  readonly stopTokenIds: ReadonlySet<number>;
  readonly arch: string;

  constructor(gguf: GgufFile) {
    const tokens = (gguf.metadata.get("tokenizer.ggml.tokens") as string[]) ?? [];
    const mergeList = (gguf.metadata.get("tokenizer.ggml.merges") as string[]) ?? [];
    const tokenTypes = (gguf.metadata.get("tokenizer.ggml.token_type") as number[]) ?? [];

    this.vocab = tokens;
    this.arch = String(gguf.metadata.get("general.architecture") ?? "unknown");
    this.eosTokenId = (gguf.metadata.get("tokenizer.ggml.eos_token_id") as number) ?? 0;

    const map = new Map<string, number>();
    const specials: { text: string; id: number }[] = [];
    for (let i = 0; i < tokens.length; i++) {
      const t = tokens[i]!;
      map.set(t, i);
      // GGML token_type: 3 = CONTROL, 4 = USER_DEFINED
      const tt = tokenTypes[i] ?? 1;
      if (tt === 3 || tt === 4 || (t.startsWith("<|") && t.endsWith("|>"))) {
        if (t.length >= 3) specials.push({ text: t, id: i });
      }
    }
    // Match longest special tokens first
    specials.sort((a, b) => b.text.length - a.text.length);
    this.tokenToId = map;
    this.specialTokens = specials;

    const mMap = new Map<string, number>();
    for (let i = 0; i < mergeList.length; i++) {
      mMap.set(mergeList[i]!, i);
    }
    this.merges = mMap;

    const stops = new Set<number>([this.eosTokenId]);
    for (const st of ["<|end_of_text|>", "<|im_end|>", "<|endoftext|>", "<|end_of_role|>"]) {
      const id = map.get(st);
      if (id !== undefined && st !== "<|end_of_role|>") stops.add(id);
    }
    this.stopTokenIds = stops;
  }

  /** Format chat messages using the model's exact instruct template. */
  formatChat(messages: readonly ChatMessage[], enableThinking = true): string {
    if (this.arch === "granitemoe") {
      let out = "";
      const hasSys = messages.length > 0 && messages[0]!.role === "system";
      if (!hasSys) {
        out += `<|start_of_role|>system<|end_of_role|>Knowledge Cutoff Date: April 2024. You are Granite, developed by IBM. You are a helpful AI assistant.<|end_of_text|>\n`;
      }
      for (const m of messages) {
        out += `<|start_of_role|>${m.role}<|end_of_role|>${m.content}<|end_of_text|>\n`;
      }
      out += `<|start_of_role|>assistant<|end_of_role|>`;
      return out;
    }
    if (this.arch === "olmoe") {
      const eos = this.vocab[this.eosTokenId] ?? "<|endoftext|>";
      let out = eos;
      for (const m of messages) {
        if (m.role === "system") out += `<|system|>\n${m.content}\n`;
        else if (m.role === "user") out += `<|user|>\n${m.content}\n`;
        else out += `<|assistant|>\n${m.content}${eos}\n`;
      }
      out += `<|assistant|>\n`;
      return out;
    }
    // Qwen3 / Qwen3-MoE ChatML format with native <think> reasoning support
    let out = "";
    for (const m of messages) {
      out += `<|im_start|>${m.role}\n${m.content}<|im_end|>\n`;
    }
    out += enableThinking
      ? `<|im_start|>assistant\n`
      : `<|im_start|>assistant\n<think>\n\n</think>\n\n`;
    return out;
  }

  private bpeEncodeChunk(chunk: string): number[] {
    const rawBytes = textEncoder.encode(chunk);
    let word: string[] = new Array(rawBytes.length);
    for (let i = 0; i < rawBytes.length; i++) {
      word[i] = BYTE_TO_UNICODE[rawBytes[i]!]!;
    }

    while (word.length > 1) {
      let bestRank = Infinity;
      let bestIdx = -1;
      for (let i = 0; i < word.length - 1; i++) {
        const rank = this.merges.get(`${word[i]} ${word[i + 1]}`);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestIdx = i;
        }
      }
      if (bestIdx === -1) break;
      const merged = word[bestIdx]! + word[bestIdx + 1]!;
      const next: string[] = [];
      for (let i = 0; i < word.length; i++) {
        if (i === bestIdx) {
          next.push(merged);
          i++;
        } else {
          next.push(word[i]!);
        }
      }
      word = next;
    }

    const ids: number[] = [];
    for (const piece of word) {
      const id = this.tokenToId.get(piece);
      if (id !== undefined) ids.push(id);
    }
    return ids;
  }

  encode(text: string): number[] {
    const ids: number[] = [];
    let pos = 0;
    // Split on special tokens first, then GPT-2 regex pre-tokenization
    const preRe = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

    const encodePlain = (plain: string) => {
      if (!plain) return;
      for (const m of plain.matchAll(preRe)) {
        const pieceIds = this.bpeEncodeChunk(m[0]);
        for (const id of pieceIds) ids.push(id);
      }
    };

    while (pos < text.length) {
      let matchedSpecial: { text: string; id: number } | null = null;
      if (text[pos] === "<") {
        for (const sp of this.specialTokens) {
          if (text.startsWith(sp.text, pos)) {
            matchedSpecial = sp;
            break;
          }
        }
      }
      if (matchedSpecial) {
        ids.push(matchedSpecial.id);
        pos += matchedSpecial.text.length;
      } else {
        let nextSpecial = text.indexOf("<", pos);
        if (nextSpecial === -1) nextSpecial = text.length;
        if (nextSpecial === pos) nextSpecial = pos + 1;
        encodePlain(text.slice(pos, nextSpecial));
        pos = nextSpecial;
      }
    }
    return ids;
  }

  decode(ids: readonly number[]): string {
    const byteChunks: number[] = [];
    for (const id of ids) {
      if (this.stopTokenIds.has(id)) continue;
      const piece = this.vocab[id];
      if (!piece) continue;
      if (piece === "<think>" || piece === "</think>") {
        const raw = textEncoder.encode(piece);
        for (let i = 0; i < raw.length; i++) byteChunks.push(raw[i]!);
        continue;
      }
      if (piece.startsWith("<|") && piece.endsWith("|>")) continue;
      for (const ch of piece) {
        const b = UNICODE_TO_BYTE.get(ch);
        if (b !== undefined) byteChunks.push(b);
      }
    }
    return textDecoder.decode(new Uint8Array(byteChunks));
  }

  decodeToken(id: number): string {
    return this.decode([id]);
  }
}
