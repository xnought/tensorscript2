import { createHash } from "node:crypto";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { DispatchSpec } from "../src/runtime/executor.js";

/** Aggregate repeated dispatches without merging different stages or grids.
 * Each sample covers a full run. Kernel numbers match the 1-based demo selector. */
export function profileDispatches(
  steps: readonly DispatchSpec[],
  samples: readonly (readonly number[] | undefined)[],
  dumpDir?: string,
) {
  if (dumpDir) mkdirSync(dumpDir, { recursive: true });
  const valid = samples.filter(
    (s): s is readonly number[] =>
      !!s && s.length === steps.length && s.every((ms) => Number.isFinite(ms) && ms >= 0),
  );
  const stages: Record<string, number> = Object.create(null);
  const sources = new Map<string, string>();
  const storage = new Map<GPUBuffer, number>();
  const bufferBytes: number[] = [];
  const families = new Map<
    string,
    {
      stage: string;
      shader: string;
      grid: string;
      calls: number;
      first: number;
      gpuMs: number | null;
      zeroSamples: number;
    }
  >();
  const dispatches = steps.map((s, i) => {
    const stage = s.label ?? "unlabeled";
    let shader = sources.get(s.wgsl);
    if (!shader) {
      shader = createHash("sha256").update(s.wgsl).digest("hex").slice(0, 16);
      sources.set(s.wgsl, shader);
      if (dumpDir) writeFileSync(join(dumpDir, shader + ".wgsl"), s.wgsl);
    }
    const grid = s.workgroups.join("x");
    const key = JSON.stringify([stage, shader, grid]);
    const family = families.get(key) ?? {
      stage,
      shader,
      grid,
      calls: 0,
      first: i + 1,
      gpuMs: valid.length ? 0 : null,
      zeroSamples: 0,
    };
    family.calls++;
    const gpuMs = valid.length ? valid.reduce((sum, row) => sum + row[i]!, 0) / valid.length : null;
    if (gpuMs !== null) {
      family.gpuMs = family.gpuMs! + gpuMs;
      family.zeroSamples += valid.filter((row) => row[i] === 0).length;
      stages[stage] = (stages[stage] ?? 0) + gpuMs;
    }
    families.set(key, family);
    const bindings = s.buffers.map((b) => {
      if (!storage.has(b.gpuBuffer)) {
        storage.set(b.gpuBuffer, storage.size);
        bufferBytes.push(b.bucketBytes);
      }
      return storage.get(b.gpuBuffer)!;
    });
    return { id: i + 1, first: family.first, bindings, gpuMs };
  });
  const total = Object.values(stages).reduce((a, b) => a + b, 0);
  const ranked = [...families.values()]
    .sort((a, b) => (b.gpuMs ?? 0) - (a.gpuMs ?? 0))
    .map((f) => ({
      ...f,
      sharePct: total ? (100 * f.gpuMs!) / total : null,
    }));
  return { samples: valid.length, requested: samples.length, stages, ranked, dispatches, bufferBytes };
}
