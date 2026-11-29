import type { KernelEstimate } from "../compiler/estimates.js";

const ANSI = {
  reset: "\x1b[0m",
  green: "\x1b[32m",
  yellow: "\x1b[33m",
  cyan: "\x1b[36m",
  magenta: "\x1b[35m",
  dim: "\x1b[2m",
};

export function getDebugLevel(): number {
  const raw = typeof process !== "undefined" ? process.env.DEBUG : undefined;
  return raw ? Number(raw) || 0 : 0;
}

export function isCpuValidationEnabled(): boolean {
  const raw =
    typeof process !== "undefined" ? process.env.VALIDATE_WITH_CPU : undefined;
  return raw === "1" || raw === "true";
}

function fmtTime(ms: number): string {
  if (ms < 1) return `${(ms * 1000).toFixed(1).padStart(7)}us`;
  if (ms < 1000) return `${ms.toFixed(2).padStart(7)}ms`;
  return `${(ms / 1000).toFixed(2).padStart(7)}s `;
}

export class DebugTracker {
  kernelCount = 0;
  cumulativeMs = 0;

  logKernel(params: {
    label: string;
    numBuffers: number;
    activeBytes: number;
    estimate: KernelEstimate;
    gpuMs?: number;
    cold: boolean;
    wgsl?: string;
  }): void {
    const dbg = getDebugLevel();
    if (dbg < 2) return;

    this.kernelCount++;
    const ms = params.gpuMs ?? 0;
    this.cumulativeMs += ms;

    const headerColor = params.cold ? ANSI.green : "";
    const header = `${headerColor}*** WEBGPU ${String(this.kernelCount).padStart(4)}${ANSI.reset}`;
    const name = params.label.slice(0, 30).padEnd(30);
    const args = `arg ${String(params.numBuffers).padStart(2)}`;
    const mem = `mem ${(params.activeBytes / 1e6).toFixed(1).padStart(6)} MB`;

    let perf = "";
    if (params.gpuMs !== undefined && params.gpuMs > 0) {
      const sec = params.gpuMs / 1000;
      const gflops = params.estimate.ops / sec / 1e9;
      const gbps = params.estimate.memBytes / sec / 1e9;
      const tmColor = params.gpuMs > 10 ? ANSI.yellow : "";
      const tmStr = `${tmColor}${fmtTime(params.gpuMs)}${ANSI.reset}/${this.cumulativeMs.toFixed(2).padStart(7)}ms`;
      const boundTag =
        params.estimate.bound === "CMP"
          ? `${ANSI.magenta}CMP${ANSI.reset}`
          : `${ANSI.cyan}MEM${ANSI.reset}`;
      perf = ` tm ${tmStr} (${gflops.toFixed(1).padStart(6)} GF/s | ${gbps.toFixed(1).padStart(6)} GB/s | AI ${params.estimate.ai.toFixed(2).padStart(5)} ${boundTag})`;
    } else if (params.gpuMs === 0) {
      perf = ` tm   <0.1us/${this.cumulativeMs.toFixed(2).padStart(7)}ms`;
    }

    console.log(`${header} ${name} ${args} ${mem}${perf}`);

    if (dbg >= 4 && params.wgsl && params.cold) {
      console.log(`${ANSI.dim}${params.wgsl}${ANSI.reset}\n`);
    }
  }

  reset(): void {
    this.kernelCount = 0;
    this.cumulativeMs = 0;
  }
}
