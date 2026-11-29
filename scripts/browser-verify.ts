import { mkdirSync } from "node:fs";
import { dirname } from "node:path";
import { chromium } from "playwright";
import { createServer, type ViteDevServer } from "vite";

interface CliOpts {
  url?: string;
  screenshot?: string;
  waitFor: string;
  waitMs: number;
  headed: boolean;
  timeoutMs: number;
  clicks: string[];
  selects: { selector: string; value: string }[];
  drags: { selector: string; dx: number; dy: number }[];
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
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]!;
    if (a === "--url" && argv[i + 1]) opts.url = argv[++i]!;
    else if (a === "--screenshot" && argv[i + 1]) opts.screenshot = argv[++i]!;
    else if (a === "--wait-for" && argv[i + 1]) opts.waitFor = argv[++i]!;
    else if (a === "--wait-ms" && argv[i + 1]) opts.waitMs = Number(argv[++i]!);
    else if (a === "--timeout" && argv[i + 1]) opts.timeoutMs = Number(argv[++i]!);
    else if (a === "--headed") opts.headed = true;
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

  // Launch Chromium with WebGPU enabled on macOS Metal / Linux Vulkan
  const browser = await chromium.launch({
    headless: !opts.headed,
    args: [
      "--enable-unsafe-webgpu",
      "--enable-features=Vulkan,UseSkiaRenderer",
      "--use-angle=metal",
    ],
  });

  const consoleLogs: { type: string; text: string }[] = [];
  const errors: string[] = [];

  try {
    const page = await browser.newPage({ viewport: { width: 900, height: 700 } });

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

    for (const sel of opts.selects) {
      console.log(`Selecting ${sel.selector} = ${sel.value}...`);
      await page.selectOption(sel.selector, sel.value);
    }
    for (const selector of opts.clicks) {
      console.log(`Clicking ${selector}...`);
      await page.click(selector);
    }

    if (opts.waitMs > 0) {
      await page.waitForTimeout(opts.waitMs);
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
    const statusText = await page
      .locator("#status")
      .textContent()
      .catch(() => null);
    const metricsText = await page
      .locator("#metrics")
      .textContent()
      .catch(() => null);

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
