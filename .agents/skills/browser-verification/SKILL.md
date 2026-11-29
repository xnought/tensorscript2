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
| `--timeout <ms>` | `15000` | Timeout waiting for page load and `--wait-for`. |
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

## 4. Extending Observability
If you need greater browser observability than the CLI currently provides (e.g., clicking UI controls, dragging canvas orbits, asserting FPS/loss drop over time, tracing WebGPU device lost events, or dumping DOM snapshots), **implement the improvement directly in `scripts/browser-verify.ts`** and **update this `SKILL.md` file** so future runs can use it.
