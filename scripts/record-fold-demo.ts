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
    const page = await browser.newPage({ viewport: { width: 1180, height: 800 }, deviceScaleFactor: 1 });
    await page.goto(new URL("fold.html?preset=lysozyme", base).toString(), { waitUntil: "domcontentloaded" });
    await page.waitForSelector('body[data-ready="true"]', { timeout: 120000 });

    let idx = 0;
    const snap = async (delayMs: number): Promise<void> => {
      const name = `f_${String(idx++).padStart(4, "0")}_${String(delayMs).padStart(4, "0")}.png`;
      await page.screenshot({ path: `${TMP_DIR}/frames/${name}` });
    };
    const idle = async (): Promise<void> => {
      await page.waitForFunction(() => !(document.getElementById("btn-fold") as HTMLButtonElement).disabled, undefined, { timeout: 120000 });
      await page.waitForTimeout(150);
    };
    const scrub = async (fraction: number): Promise<void> => {
      await page.evaluate((f) => {
        const slider = document.getElementById("traj-slider") as HTMLInputElement;
        slider.value = String(Math.round(Number(slider.max) * f));
        slider.dispatchEvent(new Event("input"));
      }, fraction);
      await page.waitForTimeout(90);
    };

    // 1. Lysozyme, 200-step trajectory: Gaussian noise -> folded structure
    await page.selectOption("#steps-select", "200");
    await idle();
    // Log-spaced schedule: most of the visible folding happens in the first steps
    for (const f of [0, 0.005, 0.01, 0.02, 0.03, 0.045, 0.06, 0.08, 0.11, 0.15, 0.22, 0.35, 0.6, 1]) {
      await scrub(f);
      await snap(f === 0 ? 600 : f === 1 ? 1300 : 200);
    }
    // 2. Colour by deviation from the crystal structure
    await page.click("#opt-dev");
    await page.waitForTimeout(250);
    await snap(1100);
    await page.click("#opt-dev");

    // 3. Other proteins fold in a fraction of a second
    for (const id of ["ubiquitin", "t4lysozyme", "adk"]) {
      await page.selectOption("#steps-select", "50");
      await idle();
      await page.click(`.preset-btn[data-id="${id}"]`);
      await idle();
      await page.waitForTimeout(4200); // let the trajectory replay finish
      await snap(1100);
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
