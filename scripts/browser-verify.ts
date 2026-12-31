import { mkdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { chromium } from "playwright";
import { createServer, type ViteDevServer } from "vite";

interface CliOpts {
  url?: string;
  screenshot?: string;
  waitFor: string;
  waitMs: number;
  headed: boolean;
  fakeCamera?: boolean;
  cameraFile?: string;
  measureFrames?: number;
  checkWgsl?: boolean;
  checkPlayback?: boolean;
  upload?: { selector: string; path: string };
  timeoutMs: number;
  clicks: string[];
  selects: { selector: string; value: string }[];
  drags: { selector: string; dx: number; dy: number }[];
  /** Page path (and query) appended to the auto-started Vite URL, e.g. `fold.html?preset=gb1`. */
  page?: string;
  viewport: { width: number; height: number };
  fills: { selector: string; value: string }[];
  /** After the actions, wait until `#metrics` text contains this substring. */
  waitMetrics?: string;
  /** Before any action, wait until each element's text contains the given substring. */
  waitTexts: { selector: string; value: string }[];
}

function parseArgs(argv: string[]): CliOpts {
  const opts: CliOpts = {
    waitFor: 'body[data-ready="true"]',
    waitMs: 0,
    headed: false,
    timeoutMs: 15000,
    clicks: [],
    selects: [],
    drags: [],
    viewport: { width: 900, height: 700 },
    fills: [],
    waitTexts: [],
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]!;
    if (a === "--url" && argv[i + 1]) opts.url = argv[++i]!;
    else if (a === "--screenshot" && argv[i + 1]) opts.screenshot = argv[++i]!;
    else if (a === "--wait-for" && argv[i + 1]) opts.waitFor = argv[++i]!;
    else if (a === "--wait-ms" && argv[i + 1]) opts.waitMs = Number(argv[++i]!);
    else if (a === "--timeout" && argv[i + 1]) opts.timeoutMs = Number(argv[++i]!);
    else if (a === "--camera-file" && argv[i + 1]) {
      opts.cameraFile = resolve(argv[++i]!);
      opts.fakeCamera = true;
    }
    else if (a === "--measure-frames" && argv[i + 1]) {
      opts.measureFrames = Number(argv[++i]!);
      if (!Number.isInteger(opts.measureFrames) || opts.measureFrames < 2) throw Error("Expected at least 2 frames");
    }
    else if (a === "--check-wgsl") opts.checkWgsl = true;
    else if (a === "--check-playback") opts.checkPlayback = true;
    else if (a === "--fake-camera") opts.fakeCamera = true;
    else if (a === "--upload" && argv[i + 1]) {
      const raw = argv[++i]!;
      const eq = raw.indexOf("=");
      if (eq < 1) throw Error("--upload expects selector=path");
      opts.upload = { selector: raw.slice(0, eq), path: raw.slice(eq + 1) };
    }
    else if (a === "--headed") opts.headed = true;
    else if (a === "--page" && argv[i + 1]) opts.page = argv[++i]!;
    else if (a === "--wait-metrics" && argv[i + 1]) opts.waitMetrics = argv[++i]!;
    else if (a === "--viewport" && argv[i + 1]) {
      const [w, h] = argv[++i]!.split("x").map(Number);
      if (w && h) opts.viewport = { width: w, height: h };
    } else if (a === "--wait-text" && argv[i + 1]) {
      const raw = argv[++i]!;
      const eq = raw.indexOf("=");
      if (eq > 0) opts.waitTexts.push({ selector: raw.slice(0, eq), value: raw.slice(eq + 1) });
    } else if (a === "--fill" && argv[i + 1]) {
      const raw = argv[++i]!;
      const eq = raw.indexOf("=");
      if (eq > 0) opts.fills.push({ selector: raw.slice(0, eq), value: raw.slice(eq + 1) });
    }
    else if (a === "--click" && argv[i + 1]) opts.clicks.push(argv[++i]!);
    else if (a === "--select" && argv[i + 1]) {
      const [selector, value] = argv[++i]!.split("=");
      if (selector && value !== undefined) opts.selects.push({ selector, value });
    } else if (a === "--drag" && argv[i + 1]) {
      const [selector, delta] = argv[++i]!.split("=");
      const [dxStr, dyStr] = (delta ?? "").split(",");
      if (selector && dxStr && dyStr) {
        opts.drags.push({ selector, dx: Number(dxStr), dy: Number(dyStr) });
      }
    }
  }
  return opts;
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  let server: ViteDevServer | undefined;
  let targetUrl = opts.url;

  if (!targetUrl) {
    server = await createServer({
      configFile: "vite.config.ts",
      logLevel: "error",
    });
    await server.listen();
    const addr = server.resolvedUrls?.local[0];
    if (!addr) throw new Error("Failed to resolve Vite dev server URL");
    targetUrl = addr;
  }
  if (opts.page) targetUrl = new URL(opts.page, targetUrl.endsWith("/") ? targetUrl : `${targetUrl}/`).toString();

  // Launch Chromium with WebGPU enabled on macOS Metal / Linux Vulkan
  const browser = await chromium.launch({
    headless: !opts.headed,
    args: [
      ...(opts.fakeCamera ? ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"] : []),
      ...(opts.cameraFile ? [`--use-file-for-fake-video-capture=${opts.cameraFile}`] : []),
      "--enable-unsafe-webgpu",
      "--enable-features=Vulkan,UseSkiaRenderer",
      "--use-angle=metal",
    ],
  });

  const consoleLogs: { type: string; text: string }[] = [];
  const errors: string[] = [];

  try {
    const page = await browser.newPage({ viewport: opts.viewport });

    page.on("console", (msg) => {
      const entry = { type: msg.type(), text: msg.text() };
      consoleLogs.push(entry);
      if (msg.type() === "error") errors.push(`console.error: ${msg.text()}`);
    });
    page.on("pageerror", (err) => {
      errors.push(`pageerror: ${err.message}`);
    });
    page.on("requestfailed", (req) => {
      errors.push(`requestfailed: ${req.url()} (${req.failure()?.errorText ?? "failed"})`);
    });
    page.on("response", (res) => {
      if (res.status() >= 400) {
        errors.push(`http ${res.status()}: ${res.url()}`);
      }
    });

    console.log(`Navigating to ${targetUrl} (headless=${!opts.headed})...`);
    await page.goto(targetUrl, { waitUntil: "domcontentloaded", timeout: opts.timeoutMs });

    // Wait for either ready selector or error flag
    await page.waitForSelector(`${opts.waitFor}, body[data-error="true"]`, {
      timeout: opts.timeoutMs,
    });

    for (const wt of opts.waitTexts) {
      console.log(`Waiting for ${wt.selector} to contain "${wt.value}"...`);
      await page.waitForFunction(
        ({ selector, value }) => (document.querySelector(selector)?.textContent ?? "").includes(value),
        wt,
        { timeout: opts.timeoutMs },
      );
    }
    for (const sel of opts.selects) {
      console.log(`Selecting ${sel.selector} = ${sel.value}...`);
      await page.selectOption(sel.selector, sel.value);
    }
    for (const fill of opts.fills) {
      console.log(`Filling ${fill.selector} (${fill.value.length} chars)...`);
      await page.fill(fill.selector, fill.value);
    }
    if (opts.upload) await page.setInputFiles(opts.upload.selector, opts.upload.path);
    for (const selector of opts.clicks) {
      console.log(`Clicking ${selector}...`);
      await page.click(selector);
    }
    if (opts.waitMetrics) {
      console.log(`Waiting for #metrics to contain ${opts.waitMetrics}...`);
      await page.waitForFunction(
        (needle) => (document.getElementById("metrics")?.textContent ?? "").includes(needle),
        opts.waitMetrics,
        { timeout: opts.timeoutMs },
      );
    }

    if (opts.waitMs > 0) {
      await page.waitForTimeout(opts.waitMs);
    }

    if (opts.checkWgsl) {
      const tab = page.locator('[data-ktab="wgsl"], #vtab-wgsl');
      if (await tab.count()) await tab.click();
      if (await page.locator("details #wgsl").count()) {
        await page.locator("details:has(#wgsl)").evaluate((el) => (el as HTMLDetailsElement).open = true);
      }
      const code = page.locator("#wgsl, #wgsl-code, #wgsl-view");
      await code.waitFor({ state: "visible", timeout: opts.timeoutMs });
      const readShader = () => code.evaluate((el) => {
        const colors = new Set([...el.querySelectorAll("span")].map((s) => getComputedStyle(s).color));
        const src = el.textContent ?? "";
        if (!src.includes("@compute") || colors.size < 4) throw Error("Missing highlighted WGSL");
        return src;
      });
      const first = await readShader();
      const alternate = page.locator("#kernel-tabs button:not(.active), #wgsl-list button:not(.active)").first();
      if (await alternate.count()) await alternate.click();
      else if (await page.locator("#kernel").count()) await page.selectOption("#kernel", { index: 1 });
      else await page.selectOption("#workload", { index: 1 });
      if (first === await readShader()) throw Error("Shader selection did not change the source");
      console.log("Verified highlighted WGSL and kernel switching.");
    }

    if (opts.checkPlayback) {
      // Reproduce the previous rewind, which happened on the first timer tick
      // after a quick fold. Observe past that tick even when the slider is at max.
      await page.waitForFunction(() => document.getElementById("btn-play")!.textContent!.includes("PLAY"));
      for (const action of ["btn-fold", "btn-play"]) {
        const before = JSON.parse((await page.locator("#metrics").textContent())!).foldCount;
        await page.click("#" + action);
        const frames = await page.evaluate(async ({ timeout, target }) => {
          const slider = document.querySelector<HTMLInputElement>("#traj-slider")!;
          const fold = document.querySelector<HTMLButtonElement>("#btn-fold")!;
          const play = document.getElementById("btn-play")!;
          const metrics = document.getElementById("metrics")!;
          const last = JSON.parse(metrics.textContent!).steps;
          const start = performance.now();
          let complete = 0;
          const seen: number[] = [];
          while (performance.now() - start < timeout) {
            const value = Number(slider.value);
            // While folding, the slider max grows with the number of available frames.
            if (value < last || seen.length) {
              if (value < (seen.at(-1) ?? 0)) throw Error("Trajectory rewound");
              if (value !== seen.at(-1)) seen.push(value);
            }
            if (!fold.disabled && value === last && play.textContent!.includes("PLAY")
                && JSON.parse(metrics.textContent!).foldCount === target) {
              if (!complete) complete = performance.now();
              if (performance.now() - complete > 600) return seen;
            } else if (complete) throw Error("Unexpected replay after completion");
            await new Promise(requestAnimationFrame);
          }
          throw Error("Timed out waiting for final trajectory frame");
        }, { timeout: opts.timeoutMs, target: before + Number(action === "btn-fold") });
        if (action === "btn-play" && frames.length < 2) throw Error("Replay did not advance");
        console.log(action, "held final frame", frames.length, "observed positions");
      }
    }

    if (opts.measureFrames) {
      // Sample the application's completed-frame notifications, independently of display refresh.
      const result = await page.evaluate(({ count, timeout }) => new Promise((done, reject) => {
        const metrics = document.getElementById("metrics")!;
        const times: number[] = [];
        const buffers = new Set<number>();
        let start = 0, last = -1;
        const timer = setTimeout(() => {
          observer.disconnect();
          reject(Error(`Only ${times.length} frames completed`));
        }, timeout);
        const observer = new MutationObserver(() => {
          const { frames, ms, buffers: live } = JSON.parse(metrics.textContent!);
          if (frames === last || !Number.isFinite(ms)) return;
          if (!times.length) start = performance.now();
          last = frames;
          times.push(ms);
          buffers.add(live);
          if (times.length === count) {
            const fps = (count - 1) * 1000 / (performance.now() - start);
            clearTimeout(timer);
            observer.disconnect();
            times.sort((a, b) => a - b);
            done({ count, fps, p50: times[Math.floor(count * .5)], p95: times[Math.floor(count * .95)], buffers: [...buffers] });
          }
        });
        observer.observe(metrics, { childList: true });
      }), { count: opts.measureFrames, timeout: opts.timeoutMs });
      console.log("Completed frames:", result);
    }

    for (const drag of opts.drags) {
      const box = await page.locator(drag.selector).boundingBox();
      if (box) {
        const sx = box.x + box.width / 2;
        const sy = box.y + box.height / 2;
        console.log(`Dragging ${drag.selector} by (${drag.dx}, ${drag.dy})...`);
        await page.mouse.move(sx, sy);
        await page.mouse.down();
        await page.mouse.move(sx + drag.dx, sy + drag.dy, { steps: 10 });
        await page.mouse.up();
        await page.waitForTimeout(150);
      }
    }

    const hasPageErrorFlag = await page.evaluate(
      () => document.body.dataset.error === "true",
    );
    const [statusText, metricsText] = await page.evaluate(() =>
      ["status", "metrics"].map((id) => document.getElementById(id)?.textContent ?? null),
    );

    if (opts.screenshot) {
      mkdirSync(dirname(opts.screenshot), { recursive: true });
      await page.screenshot({ path: opts.screenshot, fullPage: true });
      console.log(`Saved screenshot: ${opts.screenshot}`);
    }

    console.log("\n--- Browser Console ---");
    for (const l of consoleLogs) {
      console.log(`[${l.type}] ${l.text}`);
    }
    if (statusText) console.log(`\nStatus: ${statusText.trim()}`);
    if (metricsText) console.log(`Metrics:\n${metricsText.trim()}`);

    if (hasPageErrorFlag || errors.length > 0) {
      console.error("\nBrowser verification FAILED:");
      for (const e of errors) console.error(`  - ${e}`);
      process.exitCode = 1;
    } else {
      console.log("\nBrowser verification PASSED.");
    }
  } finally {
    await browser.close();
    if (server) await server.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
