import type { Run } from "../src/flight/game.js";

const el = (id: string) => document.getElementById(id)!;
const signed = (x: number) => (x > 0 ? "+" : "") + x.toFixed(2);
const surface = (id: string) => (el(id) as HTMLCanvasElement).getContext("2d")!;
const pct = (x: number) => Math.round(x * 100) + "%";
const green = "#7ee787",
  amber = "#ffcf72",
  coral = "#ff8975";
export function rows(runs: Run[], focus: number) {
  runs.forEach((a, i) => {
    const row = el("runs").children[i]!;
    const v = a.advantage;
    const tile = el("tiles").children[i]!;
    tile.setAttribute("aria-pressed", String(i === focus));
    tile.setAttribute(
      "title",
      `Pup ${i + 1} · ${a.frames.at(-1)!.score} gates · Reward ${signed(a.reward)} · Advantage ${signed(v)}`,
    );
    tile.querySelector("span")!.innerHTML =
      `<span class="${a.reward < 0 ? "negative" : "positive"}">${signed(a.reward)}</span><span class="${v < 0 ? "negative" : v > 0 ? "positive" : ""}">${signed(v)}</span>`;
    const amount = Math.min(50, Math.abs(v) * 12.5);
    row.setAttribute("aria-pressed", String(i === focus));
    row.innerHTML = `<span>${String(i + 1).padStart(2, "0")}${i === focus ? " ◂" : ""}</span>
      <span>${a.frames.at(-1)!.score}</span><span>${signed(a.reward)}</span>
      <span class="${v < 0 ? "negative" : v > 0 ? "positive" : ""}"><i class="track"><i style="left:${50 - (v < 0 ? amount : 0)}%;width:${amount}%"></i></i>${signed(v).padStart(5, " ")}</span>`;
  });
}

export function chart(values: number[]) {
  const c = surface("chart");
  c.clearRect(0, 0, 720, 172);
  c.font = "20px monospace";
  const step = Math.max(2, Math.ceil(Math.max(...values) / 3));
  const y = (v: number) => 148 - ((v + 1) * 132) / (1 + step * 3);
  for (const v of [-1, 0, step, step * 2, step * 3]) {
    c.fillStyle = v === 0 ? "#45674e" : "#18321e";
    c.fillRect(50, y(v), 664, 2);
    c.fillStyle = "#90b89b";
    if (v !== -1 || step <= 2) c.fillText(String(v), 6, y(v) + 6);
  }
  c.beginPath();
  let x = 50;
  values.forEach((v, i) => {
    x = 50 + (i * 655) / Math.max(19, values.length - 1);
    c.lineTo(x, y(v));
  });
  c.lineWidth = 4;
  c.strokeStyle = green;
  c.stroke();
  const last = values.at(-1)!;
  c.fillStyle = amber;
  c.fillRect(x - 5, y(last) - 5, 10, 10);
  el("mean").textContent = signed(last);
}

export function weights(head: Float32Array, initial: Float32Array) {
  const c = surface("weights");
  let total = 0,
    size = 0,
    peak = 0;
  head.forEach((v, i) => {
    const diff = v - initial[i]!;
    total += diff ** 2;
    size += initial[i]! ** 2;
    peak = Math.max(peak, Math.abs(diff));
  });
  c.clearRect(0, 0, 720, 172);
  head.forEach((v, i) => {
    const diff = v - initial[i]!;
    c.fillStyle = diff < 0 ? coral : green;
    c.globalAlpha = 0.1 + (0.9 * Math.abs(diff)) / Math.max(0.0002, peak);
    const cols = head.length === 64 ? 16 : 32;
    const dx = 704 / cols,
      dy = 160 / (head.length / cols);
    c.fillRect(8 + (i % cols) * dx, 6 + Math.floor(i / cols) * dy, dx - 3, dy - 2);
  });
  c.globalAlpha = 1;
  el("delta").textContent = "Δ L2 " + (100 * Math.sqrt(total / size)).toFixed(1) + "%";
}

export function policyMap(initial: Float32Array, current: Float32Array, id: number) {
  const c = surface("map");
  c.clearRect(0, 0, 720, 172);
  const time = id % 8;
  const bin = Math.floor(id / 8);
  for (let side = 0; side < 2; side++) {
    const table = side ? current : initial;
    for (let index = 0; index < 189; index++) {
      const x = 13 + side * 370 + (index % 21) * 16;
      const y = 5 + Math.floor(index / 21) * 18;
      const p = table[index * 8 + time]!;
      c.fillStyle = `rgb(${10 + p * 117},${34 + p * 201},${27 + p * 115})`;
      c.fillRect(x, y, 14, 16);
      if (index === bin) {
        c.strokeStyle = amber;
        c.lineWidth = 3;
        c.strokeRect(x - 1, y - 1, 16, 18);
      }
    }
  }
  el("probs").textContent = pct(initial[id]!) + " → " + pct(current[id]!);
  const dy = (Math.floor(bin / 9) - 10) * 12,
    speed = (bin % 9) * 6 - 15;
  el("observation").textContent = `ΔY ${dy} · V ${speed} · T ${time * 2 + 1}–${time * 2 + 2}`;
}

export function mapCell(event: PointerEvent) {
  const box = el("map").getBoundingClientRect();
  const x = ((event.clientX - box.left - 12) / (box.width - 24)) * 720;
  const y = ((event.clientY - box.top - 7) / (box.height - 14)) * 172;
  const dx = Math.floor(((x >= 360 ? x - 370 : x) - 13) / 16);
  const dy = Math.floor((y - 5) / 18);
  return dx < 0 || dx >= 21 || dy < 0 || dy >= 9 ? null : dx * 9 + dy;
}
