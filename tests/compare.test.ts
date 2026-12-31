import { readFileSync } from "node:fs";
import { expect, it } from "vitest";
import { formatMs, latency } from "../benchmarks/compare/stats.js";
import report from "../benchmarks/compare/m3-max.json";
import { cases } from "../benchmarks/compare/workloads.js";

it("reports robust spread without changing the sample order", () => {
  const samples = [2, 100, 1, 2, 3];
  expect(latency(samples)).toEqual({ ms: 2, mad: 1 });
  expect(samples[1]).toBe(100);
  expect(formatMs(0.4625, 0.0475)).toBe("0.463 ± 0.048");
});

it("reproduces the published medians and resolves every dispatch in the WGSL viewer", () => {
  const readme = readFileSync(new URL("../README.md", import.meta.url), "utf8").replaceAll("**", "");
  expect(report.summary.map((r) => r.name)).toEqual(cases);
  for (const row of report.summary) {
    for (const label of ["agent", "tfjs"] as const) {
      const samples = report.trials.flatMap((trial) => {
        const result = trial.results.find((r) => r.name === row.name && r.label === label)!;
        expect(result.times).toHaveLength(trial.rounds);
        expect(result.relativeL2).toBeLessThan(1e-4);
        if (label === "agent") {
          expect(result.profile).toHaveLength(result.dispatches!);
          for (const dispatch of result.profile!) {
            expect(trial.shaders[dispatch.shader]).toContain("@compute");
          }
        }
        return result.times;
      });
      const { ms, mad } = latency(samples);
      expect(ms).toBe(row[label]);
      expect(mad).toBe(row[label === "agent" ? "agentMad" : "tfjsMad"]);
    }
    expect(row.ratio).toBe(row.tfjs / row.agent);
    const link = `https://xnought.github.io/tensorscript2/kernels.html?workload=${row.name}`;
    const tfjs = formatMs(row.tfjs, row.tfjsMad);
    const agent = formatMs(row.agent, row.agentMad);
    expect(readme).toContain(`| ${tfjs} | [${agent}](${link}) | ${row.ratio.toFixed(2)}× |`);
  }
});
