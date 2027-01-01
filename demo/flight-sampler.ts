import { combine, WORKERS, type Batch } from "../src/flight/parallel.js";
import type { Method } from "../src/flight/game.js";

export function createSampler() {
  const workers = Array.from(
    { length: WORKERS },
    () => new Worker(new URL("./flight.worker.ts", import.meta.url), { type: "module" }),
  );
  async function sample(policy: Float32Array, seed: number, gap: number, method: Method, ticks?: number) {
    const parts = await Promise.all(
      workers.map(
        (worker, i) =>
          new Promise<Batch>((resolve, reject) => {
            worker.onmessage = ({ data }: MessageEvent<Batch>) => resolve(data);
            worker.onerror = (e) => reject(new Error(e.message || "Flight worker failed"));
            worker.postMessage({ policy, seed: (seed + Math.imul(i, 0x9e3779b9)) >>> 0, gap, method, ticks });
          }),
      ),
    );
    return combine(parts, method);
  }
  return { sample, dispose: () => workers.forEach((worker) => worker.terminate()) };
}
