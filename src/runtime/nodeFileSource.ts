/**
 * Node-only random-access file source (same `GgufSource` contract as the browser HTTP Range
 * source). Kept out of `src/index.ts` so browser bundles never pull in `node:fs`.
 */
import { closeSync, openSync, readSync, statSync } from "node:fs";
import type { GgufSource } from "../llm/gguf.js";

export function createFileSource(path: string): GgufSource & { close(): void } {
  const fd = openSync(path, "r");
  return {
    byteLength: statSync(path).size,
    async readRange(offset: number, length: number): Promise<Uint8Array> {
      const out = new Uint8Array(length);
      let done = 0;
      while (done < length) {
        const n = readSync(fd, out, done, length - done, offset + done);
        if (n <= 0) break;
        done += n;
      }
      return out;
    },
    close: () => closeSync(fd),
  };
}
