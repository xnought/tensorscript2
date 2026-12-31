// Shared four-stage loader for model demos. A mode change can start another
// build before the previous fade-out timer has fired.
const el = (id: string) => document.getElementById(id)!;
let dismissTimer: number | undefined;

export function showBootScreen(): void {
  window.clearTimeout(dismissTimer);
  el("boot-screen").classList.remove("boot-hidden", "boot-exit");
}

export function dismissBootScreen(): void {
  const screen = el("boot-screen");
  screen.classList.add("boot-exit");
  dismissTimer = window.setTimeout(() => screen.classList.add("boot-hidden"), 280);
}

export function setBootStep(idx: number, state: "wait" | "active" | "done" | "error", label: string): void {
  el(`bstep-${idx}`).className = state === "wait" ? "boot-step" : `boot-step ${state}`;
  el(`bstat-${idx}`).textContent = label;
}

export function setBootProgress(pct: number, msg: string): void {
  const value = Math.max(0, Math.min(100, pct));
  el("boot-bar").style.width = `${value}%`;
  el("boot-pct").textContent = `${Math.round(value)}%`;
  el("boot-msg").textContent = msg;
}
