import { collect, type Method } from "./game.js";

export const WORKERS = 4,
  WALL_GROUPS = 64;
export interface Request {
  policy: Float32Array;
  seed: number;
  gap: number;
  method: Method;
  ticks?: number;
}
export type Batch = ReturnType<typeof collect>;
export function sampleShard({ policy, seed, gap, method, ticks }: Request) {
  return collect(policy, seed, gap, method, ticks, WALL_GROUPS / WORKERS, false);
}

// Each worker normalizes its own loss. Restore the global action weighting
// for DAPO, including partial and completely tied shards. GRPO weights each
// flight equally because every shard has the same number of initial groups.
export function combine(parts: Batch[], method: Method): Batch {
  const sum = (field: "tokens" | "trainingTokens" | "useful" | "replaced" | "mean") =>
    parts.reduce((total, p) => total + p[field], 0);
  const tokens = sum("tokens"),
    trainingTokens = sum("trainingTokens");
  const mass = parts[0]!.mass.map((row) => new Float32Array(row.length));
  for (const part of parts) {
    const weight = method === "grpo" ? 1 / parts.length : part.trainingTokens / (trainingTokens || 1);
    part.mass.forEach((values, k) => {
      const dest = mass[k]!;
      for (let i = 0; i < values.length; i++) dest[i] = dest[i]! + values[i]! * weight;
    });
  }
  const groups = parts.flatMap((p) => p.groups);
  if (method === "dapo") groups.sort((a, b) => Number(b.useful) - Number(a.useful));
  return {
    groups,
    gap: parts[0]!.gap,
    ticks: parts[0]!.ticks,
    tokens,
    trainingTokens,
    useful: sum("useful"),
    replaced: sum("replaced"),
    mean: sum("mean") / parts.length,
    entropy: parts.reduce((s, p) => s + p.entropy * p.tokens, 0) / tokens,
    mass,
  };
}
