---
name: browser-verification
description: >-
  How to launch real Chromium with WebGPU via Playwright from the CLI, verify
  browser demos/pages in tensorscriptv2, capture console logs, WebGPU errors,
  DOM metrics, and screenshots, and visually inspect rendered output. Use whenever
  developing or testing browser demos, Vite bundling, or real-browser WebGPU behavior.
---

# TensorScript v2 Browser Verification CLI (Playwright + Chromium WebGPU)

Use this skill to verify that `tensorscriptv2` works cleanly in a real Chromium browser with hardware WebGPU (catching bundler issues, browser-only WebGPU quirks, runtime errors, and visual regressions).

## 1. Quick Start

Run the browser verifier against the built-in Vite demo (`demo/index.html` + `demo/main.ts`):

```bash
# Headless Chromium with WebGPU enabled, auto-starts & stops Vite
pnpm verify:browser

# Capture a screenshot to inspect visually (use read_file on the PNG!)
pnpm verify:browser -- --screenshot screenshots/smoke.png
```

## 2. CLI Options (`scripts/browser-verify.ts`)

```bash
pnpm verify:browser -- [options]
```

| Flag | Default | Description |
|---|---|---|
| `--url <url>` | Auto-started Vite (`vite.config.ts`) | Connect to an already-running dev server instead of spawning Vite. |
| `--screenshot <path>` | *(none)* | Save a full-page PNG screenshot after the page is ready. |
| `--wait-for <selector>` | `body[data-ready="true"]` | CSS selector indicating the demo finished its check/render. |
| `--wait-ms <ms>` | `0` | Extra wait time after `--wait-for` (useful for animations / training loops). |
| `--click <selector>` | *(none)* | Click a UI element after ready (repeatable, e.g. `--click "#btn-reset"`). |
| `--select <sel>=<val>` | *(none)* | Change a `<select>` option after ready (repeatable, e.g. `--select "#select-scene=geometry"`). |
| `--drag <sel>=<dx>,<dy>` | *(none)* | Mouse-drag an element (e.g. 3D orbit canvas `--drag "#canvas-pred=90,-30"`). |
| `--page <path>` | *(server root)* | Page path + query appended to the auto-started Vite URL (e.g. `--page "fold.html?preset=gb1"`). |
| `--viewport <WxH>` | `900x700` | Browser viewport (the Mission Control pages are designed for ~`1520x1000`). |
| `--wait-text <sel>=<text>` | *(none)* | Before any action, wait until the element's text contains `<text>` (repeatable; e.g. wait for a lazy model load). |
| `--fill <sel>=<text>` | *(none)* | Fill an input / textarea (fires `input`, so live-typing paths run). Runs before `--click`. |
| `--wait-metrics <text>` | *(none)* | After the actions, wait until `#metrics` contains `<text>` (e.g. `'"foldCount":2'` to measure a warm run). |
| `--timeout <ms>` | `15000` | Timeout waiting for page load and `--wait-for`. |
| `--fake-camera` | off | Use Chromium synthetic camera and simulated permission, e.g. `--page depth.html --fake-camera --wait-ms 20000`. |
| `--camera-file <file.y4m>` | none | Simulate camera capture with a prerecorded Y4M file. Enables `--fake-camera`. |
| `--check-wgsl` | off | Open the WGSL inspector, check computed token colors and select a second shader. |
| `--check-playback` | off | After the opening Fold animation, test a new fold and a manual replay for unexpected rewinds. |
| `--measure-frames <count>` | none | After waiting, measure completed frame rate and median/p95 processing ms from depth demo `#metrics` updates. |
| `--upload <sel>=<path>` | none | Set a file input after fills, before clicks. |
| `--headed` | `false` | Launch a visible Chromium window instead of headless mode. |

### Exit Codes & What It Checks
- Automatically fails (exit code `1`) if:
  - Any `console.error`, uncaught `pageerror`, failed network request (`requestfailed`), or HTTP `>= 400` response occurs.
  - The page sets `document.body.dataset.error = "true"`.
  - `--wait-for` times out.
- Prints all browser `console` logs, `#status`, and `#metrics` text straight to stdout.

## 3. Page Contract for New Demos
When adding a new interactive demo page under `demo/`, follow this tiny contract so `pnpm verify:browser` works out of the box:
1. Render status into `#status` and JSON/text telemetry into `#metrics`.
2. Set `document.body.dataset.ready = "true"` once WebGPU init and initial render/step succeed.
3. On error, set `document.body.dataset.error = "true"` and log to `console.error`.
4. After capturing a `--screenshot`, inspect it directly (e.g. with `read_file`) to confirm the canvas actually rendered as expected.

### Measuring in the page, not just loading it
Cold runs include shader compilation. To get real numbers, have the page count completed runs in `#metrics` and wait for the second one (`--click "#btn-fold" --wait-metrics '"foldCount":2'`). `fold.html?bench=1` additionally reports per-step loop vs single-submission time and the cost of a sequence-length change, which is how the shader-recompile bottleneck was found.

## 4. Extending Observability
If you need greater browser observability than the CLI currently provides (e.g., clicking UI controls, dragging canvas orbits, asserting FPS/loss drop over time, tracing WebGPU device lost events, or dumping DOM snapshots), **implement the improvement directly in `scripts/browser-verify.ts`** and **update this `SKILL.md` file** so future runs can use it.
