import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { cpus } from "node:os";
import { chromium } from "playwright";
import { build } from "vite";
import { cases } from "./workloads.js";
import type { run } from "./browser.js";

const revision = "8ed877dad64f15c02cfd52c1944e80fd40a69cf0";
const path = ".cache/v1/tensorscript.js";
mkdirSync(".cache/v1", { recursive: true });
const v1 = existsSync(path)
  ? readFileSync(path, "utf8")
  : await (
      await fetch("https://raw.githubusercontent.com/xnought/tensorscript/" + revision + "/tensorscript.js")
    ).text();
if (
  createHash("sha256").update(v1).digest("hex") !==
  "5598db8222675f07a4a3e487bc13cb43272df7c965503e488c82df674aaafa26"
)
  throw Error("Unexpected TensorScript v1 source");
writeFileSync(path, v1);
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
        body:
          pathname === "/"
            ? "<!doctype html><title>WebGPU comparison</title>"
            : pathname === "/v1.js"
              ? v1
              : js,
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
    const rows = trials.flatMap((t) => t.results.filter((r) => r.name === name));
    const medians: Record<string, number> = {};
    for (const { label } of ref.results.filter((r) => r.name === name)) {
      const samples = rows
        .filter((r) => r.label === label)
        .flatMap((r) => r.times)
        .sort((a, b) => a - b);
      if (samples.length !== trials.length * ref.rounds) throw Error("Incomplete run");
      const n = samples.length / 2;
      medians[label] = (samples[n - 1]! + samples[n]!) / 2;
    }
    const ratio = medians.tfjs! / (medians.agent ?? medians.beam!);
    return { name, ...medians, ratio };
  });
  console.table(summary);
  const out = process.argv[2] ?? ".cache/compare.json";
  writeFileSync(
    out,
    JSON.stringify({ chromium: browser.version(), host: cpus()[0]?.model, revision, summary, trials }) + "\n",
  );
  console.log("Wrote", out);
} finally {
  await browser.close();
}
