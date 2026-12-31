import { numel, Op, REDUCE_OPS, type UOp } from "../ir/uop.js";
import type { ManagedBuffer } from "../runtime/bufferPool.js";
import type { RuntimeContext } from "../runtime/device.js";
import { MATMUL_CANDIDATE_CONFIGS } from "./matmul.js";
import type { KernelPlan } from "./scheduler.js";
import {
  type CompiledKernel,
  compileKernelToWGSL,
  isVec4Eligible,
  type KernelConfig,
} from "./wgsl.js";

export interface KernelOverride {
  readonly wgsl: string;
  readonly workgroups: [number, number, number];
  readonly label?: string;
}

const wgslOverrides = new Map<string, KernelOverride>();
const tunedCache = new Map<string, KernelConfig>();
const DISK_CACHE_PATH = ".cache/autotune.json";
let diskCacheLoaded = false;

function isNodeEnv(): boolean {
  return typeof process !== "undefined" && Boolean(process.versions?.node);
}

function hashKey(s: string): string {
  // Fast FNV-1a 64-bit-ish hex key for compact disk cache keys
  let h1 = 0x811c9dc5;
  let h2 = 0x01000193;
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 0x01000193);
    h2 = Math.imul(h2 ^ (c + i), 0x85ebca6b);
  }
  return `${(h1 >>> 0).toString(16)}_${(h2 >>> 0).toString(16)}_${s.length}`;
}

async function loadDiskCache(): Promise<void> {
  if (diskCacheLoaded || !isNodeEnv()) return;
  diskCacheLoaded = true;
  if (process.env.IGNORE_BEAM_CACHE === "1") return;
  try {
    const fsMod = "node:fs";
    const fs = await import(/* @vite-ignore */ fsMod);
    if (fs.existsSync(DISK_CACHE_PATH)) {
      const raw = JSON.parse(fs.readFileSync(DISK_CACHE_PATH, "utf-8")) as Record<
        string,
        KernelConfig
      >;
      for (const [k, v] of Object.entries(raw)) {
        tunedCache.set(k, v);
      }
    }
  } catch {
    // Ignore corrupt cache or browser env
  }
}

async function saveDiskCache(): Promise<void> {
  if (!isNodeEnv() || process.env.IGNORE_BEAM_CACHE === "1") return;
  try {
    const fsMod = "node:fs";
    const pathMod = "node:path";
    const fs = await import(/* @vite-ignore */ fsMod);
    const path = await import(/* @vite-ignore */ pathMod);
    fs.mkdirSync(path.dirname(DISK_CACHE_PATH), { recursive: true });
    const obj: Record<string, KernelConfig> = {};
    for (const [k, v] of tunedCache.entries()) obj[k] = v;
    fs.writeFileSync(DISK_CACHE_PATH, JSON.stringify(obj, null, 2));
  } catch {
    // Ignore read-only fs / browser environments
  }
}

export function isAutotuneEnabled(): boolean {
  if (typeof process === "undefined") return false;
  return (
    process.env.AUTOTUNE === "1" ||
    process.env.AUTOTUNE === "true" ||
    Number(process.env.BEAM || 0) > 0
  );
}

/**
 * Register a custom (human- or LLM-edited) WGSL kernel for a given structural key.
 */
export function registerKernelOverride(
  structuralKey: string,
  override: KernelOverride,
): void {
  wgslOverrides.set(structuralKey, override);
}

export function clearKernelOverrides(): void {
  wgslOverrides.clear();
}

export function clearAutotuneCache(): void {
  tunedCache.clear();
}

export function getAutotuneCacheSize(): number {
  return tunedCache.size;
}

/**
 * Compute a config-independent structural key for a KernelPlan.
 * Uses the default compiled WGSL string so identical shapes & fused graphs
 * share one tuned config / override entry.
 */
export function getKernelStructuralKey(plan: KernelPlan): string {
  return compileKernelToWGSL(plan).wgsl;
}

function kernelHasOp(plan: KernelPlan, target: Op | Set<Op>): boolean {
  const inputIds = new Set(plan.inputs.map((inp) => inp.id));
  const seen = new Set<number>();
  let found = false;
  const walk = (u: UOp, isRoot: boolean) => {
    if (found || seen.has(u.id)) return;
    seen.add(u.id);
    if (!isRoot && inputIds.has(u.id)) return;
    if (typeof target === "string" ? u.op === target : target.has(u.op)) {
      found = true;
      return;
    }
    for (const s of u.src) walk(s, false);
  };
  walk(plan.root, true);
  return found;
}

/**
 * Generate hardware candidate configs for a KernelPlan (Tinygrad BEAM-style).
 */
export function generateCandidateConfigs(plan: KernelPlan): KernelConfig[] {
  if (kernelHasOp(plan, Op.MATMUL)) {
    // An empty config preserves shape-aware selection across disk-cache
    // serialization. Explicit configurations request a particular tile.
    return [{}, ...MATMUL_CANDIDATE_CONFIGS.slice(1).map((matmul) => ({ matmul }))];
  }

  if (kernelHasOp(plan, REDUCE_OPS)) {
    return [{ wgSize: 256 }, { wgSize: 128 }, { wgSize: 64 }];
  }

  // Elementwise / view kernel
  const configs: KernelConfig[] = [
    { wgSize: 256, vec4: false },
    { wgSize: 128, vec4: false },
    { wgSize: 64, vec4: false },
  ];
  if (isVec4Eligible(plan)) {
    configs.push(
      { wgSize: 256, vec4: true },
      { wgSize: 128, vec4: true },
      { wgSize: 64, vec4: true },
    );
  }
  return configs;
}

/**
 * Compile a KernelPlan, honoring:
 * 1. Explicit WGSL overrides (LLM / human custom kernels)
 * 2. Cached hardware-autotuned KernelConfig
 * 3. Default KernelConfig
 */
export function compileKernelWithOverrides(plan: KernelPlan, hasSubgroups = false): CompiledKernel {
  const defaultCompiled = compileKernelToWGSL(plan, { hasSubgroups });
  const sKey = compileKernelToWGSL(plan).wgsl;
  const override = wgslOverrides.get(sKey);
  if (override) {
    return {
      key: override.wgsl,
      wgsl: override.wgsl,
      workgroups: override.workgroups,
      label: override.label ?? `override_${plan.root.op}`,
    };
  }
  const cachedCfg = tunedCache.get(hashKey(sKey));
  if (cachedCfg) {
    return compileKernelToWGSL(plan, { ...cachedCfg, hasSubgroups });
  }
  return defaultCompiled;
}

/**
 * Tinygrad BEAM-style hardware autotuner:
 * - Deduplicates identical generated WGSL (`seenWgsl`)
 * - Batches multiple dispatches per submission so sub-65us kernels get accurate GPU timestamps
 * - Early-stops slow candidates (>3x best)
 * - Verifies every faster candidate numerically against the default kernel
 * - Persists winning configs to `.cache/autotune.json`
 */
export async function autotuneKernel(
  plan: KernelPlan,
  inputBufs: readonly ManagedBuffer[],
  ctx: RuntimeContext,
  options: { runs?: number; verbose?: boolean } = {},
): Promise<CompiledKernel> {
  await loadDiskCache();
  const sKey = getKernelStructuralKey(plan);
  const cacheKey = hashKey(sKey);

  // 1. Explicit override always wins
  const override = wgslOverrides.get(sKey);
  if (override) {
    return {
      key: override.wgsl,
      wgsl: override.wgsl,
      workgroups: override.workgroups,
      label: override.label ?? `override_${plan.root.op}`,
    };
  }

  const compile = (config: KernelConfig) =>
    compileKernelToWGSL(plan, { ...config, hasSubgroups: ctx.hasSubgroups });

  // 2. Cached tuned config (memory or disk)
  const cached = tunedCache.get(cacheKey);
  if (cached) {
    return compile(cached);
  }

  const candidates = generateCandidateConfigs(plan);
  if (candidates.length <= 1) {
    const compiled = compile({});
    tunedCache.set(cacheKey, {});
    return compiled;
  }

  const outCount = numel(plan.root.shape);
  const outBytes = outCount * 4;
  const runs = options.runs ?? 3;
  const verbose = options.verbose ?? true;

  // Batch multiple back-to-back dispatches in 1 CommandEncoder so sub-65us Apple GPU
  // timestamp ticks accumulate cleanly (never mixing GPU timestamps with wall-clock!).
  const timeCandidate = async (
    compiled: CompiledKernel,
    outBuf: ManagedBuffer,
    batchReps: number,
    earlyStopMs: number,
  ): Promise<number> => {
    const spec = {
      key: compiled.key,
      wgsl: compiled.wgsl,
      buffers: [outBuf, ...inputBufs],
      workgroups: compiled.workgroups,
      label: compiled.label,
    };
    // Warmup 1 pass
    await ctx.executor.runBatch([spec], false);
    await ctx.executor.sync();

    const batch = Array.from({ length: batchReps }, () => spec);
    let bestMs = Infinity;
    for (let r = 0; r < runs; r++) {
      const t0 = performance.now();
      const res = await ctx.executor.runBatch(batch, ctx.hasTimestampQuery);
      await ctx.executor.sync();
      const ms = ctx.hasTimestampQuery
        ? (res.gpuTimeMs ?? Infinity) / batchReps
        : (performance.now() - t0) / batchReps;
      if (ms < bestMs) bestMs = ms;
      if (bestMs > earlyStopMs) break;
    }
    return bestMs;
  };

  // Evaluate default (candidate 0) as ground-truth reference & calibrate batchReps
  const defaultCfg = candidates[0]!;
  const defaultCompiled = compile(defaultCfg);
  const refBuf = ctx.bufferPool.acquireStorage(outBytes);
  const candBuf = ctx.bufferPool.acquireStorage(outBytes);

  let bestCfg = defaultCfg;
  let bestCompiled = defaultCompiled;
  let defaultMs = Infinity;
  let bestMs = Infinity;

  try {
    // Quick probe to pick batchReps: fast kernels (<0.3ms) get 8 batched reps for high resolution
    const probeMs = await timeCandidate(defaultCompiled, refBuf, 1, Infinity);
    const batchReps = probeMs < 0.3 ? 8 : 1;

    defaultMs =
      batchReps > 1
        ? await timeCandidate(defaultCompiled, refBuf, batchReps, Infinity)
        : probeMs;
    bestMs = defaultMs;

    const seenWgsl = new Set<string>([defaultCompiled.wgsl]);
    const checkCount = Math.min(outCount, 4096);
    const refData = await ctx.bufferPool.readFloat32(refBuf, checkCount);

    for (let i = 1; i < candidates.length; i++) {
      const cfg = candidates[i]!;
      const compiled = compile(cfg);
      if (seenWgsl.has(compiled.wgsl)) continue;
      seenWgsl.add(compiled.wgsl);

      try {
        const ms = await timeCandidate(compiled, candBuf, batchReps, bestMs * 3);
        // Require at least 2% real improvement to switch off default
        if (ms < bestMs * 0.98) {
          const candData = await ctx.bufferPool.readFloat32(candBuf, checkCount);
          let ok = true;
          for (let j = 0; j < checkCount; j++) {
            const diff = Math.abs(candData[j]! - refData[j]!);
            const tol = 1e-3 + 1e-3 * Math.abs(refData[j]!);
            if (!Number.isFinite(candData[j]!) || diff > tol) {
              ok = false;
              break;
            }
          }
          if (ok) {
            bestMs = ms;
            bestCfg = cfg;
            bestCompiled = compiled;
          }
        }
      } catch {
        // Skip any candidate that exceeds device limits on this GPU
      }
    }
  } finally {
    ctx.bufferPool.release(refBuf);
    ctx.bufferPool.release(candBuf);
  }

  tunedCache.set(cacheKey, bestCfg);
  await saveDiskCache();

  if (verbose) {
    const speedup = bestMs > 0 ? defaultMs / bestMs : 1;
    console.log(
      `[AUTOTUNE] ${bestCompiled.label} (${bestMs.toFixed(3)}ms) vs default ${defaultCompiled.label} (${defaultMs.toFixed(3)}ms) -> ${speedup.toFixed(2)}x`,
    );
  }

  return bestCompiled;
}
