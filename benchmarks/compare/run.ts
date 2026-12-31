import { mkdirSync, writeFileSync } from "node:fs";
import { cpus } from "node:os";
import { chromium } from "playwright";
import { build } from "vite";
import { cases } from "./workloads.js";
import type { run } from "./browser.js";

mkdirSync(".cache", { recursive: true });
const built = await build({
  configFile: false,
  logLevel: "error",
  build: {
    write: false,
    minify: false,
    lib: { entry: "benchmarks/compare/browser.ts", formats: ["es"] },
    rollupOptions: { external: ["webgpu"] },
  },
});
const bundle = Array.isArray(built) ? built[0]! : built;
if (!("output" in bundle) || bundle.output.length !== 1 || bundle.output[0]?.type !== "chunk")
  throw Error("Expected one browser bundle");
const js = bundle.output[0].code;
const browser = await chromium.launch({
  args: ["--enable-unsafe-webgpu", ...(process.platform === "darwin" ? ["--use-angle=metal"] : [])],
});
try {
  const trials: Awaited<ReturnType<typeof run>>[] = [];
  for (let i = 0; i < 3; i++) {
    const page = await browser.newPage();
    page.on("console", (msg) => console.log(msg.text()));
    page.on("pageerror", (err) => console.error(err));
    await page.route("http://localhost/**", (route) => {
      const pathname = new URL(route.request().url()).pathname;
      return route.fulfill({
        contentType: pathname === "/" ? "text/html" : "text/javascript",
        headers: {
          "Cross-Origin-Opener-Policy": "same-origin",
          "Cross-Origin-Embedder-Policy": "require-corp",
        },
        body: pathname === "/" ? "<!doctype html><title>WebGPU comparison</title>" : js,
      });
    });
    await page.goto("http://localhost/");
    const report = await page.evaluate(async () => {
      const src = "/benchmark.js";
      return (await import(src)).run();
    });
    trials.push(report);
    await page.close();
  }
  const ref = trials[0]!;
  if (trials.some((t) => JSON.stringify(t.info) !== JSON.stringify(ref.info)))
    throw Error("GPU changed between trials");
  const summary = cases.map((name) => {
    const median = (label: "tfjs" | "agent") => {
      const samples = trials
        .flatMap((t) => {
          const row = t.results.find((r) => r.name === name && r.label === label);
          if (row?.times.length !== ref.rounds) throw Error("Incomplete run");
          return row.times;
        })
        .sort((a, b) => a - b);
      const n = samples.length / 2;
      return (samples[n - 1]! + samples[n]!) / 2;
    };
    const tfjs = median("tfjs");
    const agent = median("agent");
    return { name, tfjs, agent, ratio: tfjs / agent };
  });
  console.table(
    summary.map(({ name, tfjs, agent, ratio }) => ({
      name,
      "TF.js (ms)": tfjs,
      "Best TensorScript v2 (ms)": agent,
      speedup: ratio.toFixed(2) + "×",
    })),
  );
  const out = process.argv[2] ?? ".cache/compare.json";
  writeFileSync(
    out,
    JSON.stringify({ chromium: browser.version(), host: cpus()[0]?.model, summary, trials }) + "\n",
  );
  console.log("Wrote", out);
} finally {
  await browser.close();
}
