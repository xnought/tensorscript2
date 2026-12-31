/**
 * Record `assets/fold-demo.gif` from the live fold demo in real Chromium (macOS: frames are
 * assembled with ImageIO through a tiny Swift script, so no ffmpeg is needed).
 *
 *   pnpm tsx scripts/record-fold-demo.ts
 */
import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";
import { createServer } from "vite";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const OUT_GIF = resolve(ROOT, "assets/fold-demo.gif");
const TMP_DIR = mkdtempSync(join(tmpdir(), "tsv2-fold-gif-"));
mkdirSync(`${TMP_DIR}/frames`, { recursive: true });

const SWIFT_GIF_SCRIPT = `
import Foundation
import ImageIO
import UniformTypeIdentifiers

let args = CommandLine.arguments
let framesDir = args[1]
let outPath = args[2]
let files = try FileManager.default.contentsOfDirectory(atPath: framesDir).filter { $0.hasSuffix(".png") }.sorted()
guard let dest = CGImageDestinationCreateWithURL(URL(fileURLWithPath: outPath) as CFURL, UTType.gif.identifier as CFString, files.count, nil) else {
  fatalError("Failed to create GIF destination")
}
CGImageDestinationSetProperties(dest, [kCGImagePropertyGIFDictionary: [kCGImagePropertyGIFLoopCount: 0]] as CFDictionary)
for f in files {
  let parts = f.replacingOccurrences(of: ".png", with: "").split(separator: "_")
  let delaySec = (Double(parts.last ?? "400") ?? 400.0) / 1000.0
  let frameProps = [kCGImagePropertyGIFDictionary: [kCGImagePropertyGIFDelayTime: delaySec]] as CFDictionary
  if let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: framesDir + "/" + f) as CFURL, nil),
     let img = CGImageSourceCreateImageAtIndex(src, 0, nil) {
    CGImageDestinationAddImage(dest, img, frameProps)
  }
}
if !CGImageDestinationFinalize(dest) { fatalError("Failed to finalize GIF") }
print("Wrote \\(files.count) frames -> \\(outPath)")
`;

async function main(): Promise<void> {
  const server = await createServer({ configFile: resolve(ROOT, "vite.config.ts"), logLevel: "error" });
  await server.listen();
  const base = server.resolvedUrls?.local[0];
  if (!base) throw new Error("vite did not start");
  const browser = await chromium.launch({
    headless: true,
    args: ["--enable-unsafe-webgpu", "--enable-features=Vulkan,UseSkiaRenderer", "--use-angle=metal"],
  });
  try {
    // Match the aspect ratio of the adjacent diffusion demo in the README.
    const page = await browser.newPage({ viewport: { width: 560, height: 380 }, deviceScaleFactor: 2 });
    page.on("pageerror", (err) => console.error(err));
    page.on("console", (msg) => { if (msg.type() === "error") console.error(msg.text()); });
    await page.clock.install();
    await page.goto(new URL("fold.html?preset=lysozyme", base).toString(), { waitUntil: "domcontentloaded" });
    await page.waitForSelector("body[data-ready], body[data-error]", { timeout: 240000 });
    if (await page.locator("body[data-error=true]").count()) throw new Error("Fold demo failed to load");

    console.log("Demo ready");
    await page.selectOption("#steps-select", "200");
    await page.waitForFunction(() => {
      const slider = document.querySelector<HTMLInputElement>("#traj-slider")!;
      return slider.max === "200" && !document.querySelector<HTMLButtonElement>("#btn-fold")!.disabled;
    }, undefined, { timeout: 120000 });

    console.log("Trajectory ready");
    // Keep only the 3D stage. Disable overlays and let the trajectory drive the motion.
    await page.evaluate(() => {
      for (const id of ["opt-arcs", "opt-ref", "opt-spin"]) document.getElementById(id)!.click();
      document.body.append(document.getElementById("canvas-stage")!);
    });
    await page.addStyleTag({ content: `
      #canvas-stage { position: fixed; inset: 0; width: 100vw; height: 100vh; z-index: 9999; border: none; }
      .canvas-hud { display: none; }
    ` });
    // Advance the camera easing on a fixed clock, independent of screenshot speed.
    await page.clock.pauseAt(new Date(await page.evaluate(() => Date.now()) + 500));
    const intervals = 65;
    for (let i = 0; i <= intervals; i++) {
      // Preserve every early step, then accelerate as the structure settles.
      const t = i / intervals;
      const step = i + Math.round((200 - intervals) * t ** 3);
      await page.evaluate((value) => {
        const slider = document.querySelector<HTMLInputElement>("#traj-slider")!;
        slider.value = String(value);
        slider.dispatchEvent(new Event("input"));
      }, step);
      await page.clock.runFor(i === 0 ? 800 : 40);
      const delay = i === intervals ? 600 : 40;
      const name = `f_${String(i).padStart(4, "0")}_${delay}.png`;
      await page.screenshot({ path: join(TMP_DIR, "frames", name) });
    }
  } finally {
    await browser.close();
    await server.close();
  }
  const swiftPath = `${TMP_DIR}/mk_gif.swift`;
  writeFileSync(swiftPath, SWIFT_GIF_SCRIPT);
  execFileSync("swift", [swiftPath, `${TMP_DIR}/frames`, OUT_GIF], { stdio: "inherit" });
  rmSync(TMP_DIR, { recursive: true, force: true });
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
