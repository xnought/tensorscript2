import type { Run } from "../src/flight/game.js";

// Zoom the wall itself, keeping the same course in view as training starts.
export function createIntro(fleet: HTMLElement, views: CanvasRenderingContext2D[]) {
  const viewport = fleet.parentElement!;
  let shot:
    | {
        index: number;
        start: number;
        cx: number;
        cy: number;
        width: number;
        height: number;
        zoom: number;
        viewHeight: number;
        failure: number;
        duration: number;
      }
    | undefined;
  let offset = 0;
  function finish() {
    if (!shot) return;
    const ctx = views[shot.index]!;
    ctx.canvas.width = 240;
    ctx.canvas.height = 128;
    ctx.imageSmoothingEnabled = false;
    shot = undefined;
    fleet.style.removeProperty("transform");
    fleet.style.removeProperty("--labels");
    viewport.style.removeProperty("height");
    window.removeEventListener("resize", finish);
    window.removeEventListener("pointerdown", finish, true);
    window.removeEventListener("keydown", finish, true);
  }
  function begin(groups: { runs: Run[]; duration: number; start: number }[]) {
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    // Prefer a group that reaches the first gate but fails to clear it.
    const candidates = groups
      .map(({ runs }, i) => ({ i, last: Math.max(...runs.map((r) => r.frames.at(-1)!.hitAt)) }))
      .filter(({ last }) => last > 10 && last < 16);
    if (!candidates.length) return;
    const { i: index, last } = candidates[Math.floor(candidates.length / 2)]!;
    const tile = views[index]!.canvas;
    const rect = tile.getBoundingClientRect(),
      bounds = fleet.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const { width, height } = bounds;
    const viewHeight = Math.min(height, width * 0.56);
    const zoom = Math.max(width / rect.width, viewHeight / rect.height);
    shot = {
      index,
      start: performance.now(),
      width,
      height,
      zoom,
      viewHeight,
      failure: last * 100,
      duration: groups[index]!.duration,
      cx: rect.left - bounds.left + rect.width / 2,
      cy: rect.top - bounds.top + rect.height / 2,
    };
    for (const group of groups) group.start = shot.start;
    tile.width = 576;
    tile.height = 336;
    views[index]!.imageSmoothingEnabled = false;
    window.addEventListener("resize", finish);
    window.addEventListener("pointerdown", finish, true);
    window.addEventListener("keydown", finish, true);
  }
  function frame(now: number) {
    if (!shot) return;
    const { index, start, cx, cy, width, height, zoom, viewHeight, failure, duration } = shot;
    const elapsed = Math.max(0, now - start - 240);
    const zoomTime = Math.max(0, elapsed - failure - 240);
    const t = Math.min(1, zoomTime / 1650);
    const p = t * t * (3 - 2 * t);
    // Keep the failed flight at contact briefly, then ramp up to wall speed.
    const wallTime =
      Math.min(1, elapsed / failure) * (duration - 0.01) +
      1650 * (t ** 3 - 0.5 * t ** 4) +
      Math.max(0, zoomTime - 1650);
    offset = now - start - wallTime;
    if (t === 1) {
      finish();
      return;
    }
    const scale = zoom ** (1 - p);
    const h = viewHeight + (height - viewHeight) * p;
    const x = (width / 2 - cx) * (1 - p) + cx * (1 - scale);
    const y = (h / 2 - cy) * (1 - p) + cy * (1 - scale);
    viewport.style.height = h + "px";
    fleet.style.transform = `translate(${x}px,${y}px) scale(${scale})`;
    fleet.style.setProperty("--labels", String(Math.max(0, (p - 0.7) / 0.3)));
    return { index, beforeTraining: t === 0, hold: t < 0.5, failed: elapsed >= failure };
  }
  return { begin, frame, time: (now: number) => now - offset };
}
