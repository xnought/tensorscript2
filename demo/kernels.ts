import { formatMs } from "../benchmarks/compare/stats.js";
import report from "../benchmarks/compare/m3-max.json";
import { highlightWGSL } from "./wgsl.js";

const workloads: Record<string, string> = {
  chain: "Elementwise chain · 1M, 4 ops",
  mm512: "Matmul · 512²",
  mm1024: "Matmul · 1024²",
  sum: "Row sum · 1024 × 1024",
  softmax: "Softmax · 1024 × 512",
  mlp: "ReLU MLP · 512 → 512 → 256",
  residualNorm: "Residual + LayerNorm · 1024 × 512",
  attention: "Attention · 8 × 256 × 64",
  ffn: "Pre-norm FFN · 512 → 2048 → 512",
  encoder: "Full encoder · 256 tokens, width 512",
};

const el = (id: string) => document.getElementById(id)!;
const workload = el("workload") as HTMLSelectElement;
const trial = el("trial") as HTMLSelectElement;
const code = el("wgsl");
const copy = el("copy");
const params = new URLSearchParams(location.search);
for (const { name } of report.summary) workload.add(new Option(workloads[name] ?? name, name));
report.trials.forEach((_, i) => trial.add(new Option(String(i + 1))));
workload.value = params.get("workload") ?? "chain";
if (workload.selectedIndex < 0) workload.selectedIndex = 0;
trial.value = params.get("trial") ?? "1";
if (trial.selectedIndex < 0) trial.selectedIndex = 0;

function render(index: number) {
  const { name, agent, agentMad } = report.summary[workload.selectedIndex]!;
  const run = report.trials[trial.selectedIndex]!;
  const row = run.results.find((r) => r.name === name && r.label === "agent")!;
  const steps = row.profile!;
  if (!Number.isInteger(index) || !steps[index]) index = 0;
  const step = steps[index]!;
  const source = run.shaders[step.shader]!;
  const labels: Record<string, string[]> = {
    chain: ["Fused chain"], mm512: ["Matmul"], mm1024: ["Matmul"], sum: ["Row sum"], softmax: ["Softmax"],
    mlp: ["Hidden + ReLU", "Projection"],
    residualNorm: ["Mean", "Variance", "Normalize"],
    attention: ["Attention"],
    ffn: ["LayerNorm", "Expand + ReLU", "Project + add"],
    encoder: ["LayerNorm", "Query", "Key", "Value", "Attention", "Output + add", "LayerNorm", "Expand + ReLU", "Project", "Residual"],
  };
  const buttons = steps.map((s, i) => {
    const button = document.createElement("button");
    button.textContent = String(i + 1).padStart(2, "0") + "  " + (labels[name]?.[i] ?? s.origin).toUpperCase();
    const duration = document.createElement("span");
    duration.textContent = s.ms == null ? "—" : s.ms === 0 ? "< RES" : (s.ms * 1000).toFixed(2);
    button.append(duration);
    button.setAttribute("aria-pressed", String(i === index));
    button.onclick = () => {
      render(i);
      const active = el("steps").querySelector<HTMLButtonElement>('[aria-pressed="true"]')!;
      active.focus({ preventScroll: true });
    };
    return button;
  });
  el("steps").replaceChildren(...buttons);
  buttons[index]!.scrollIntoView({ block: "nearest", inline: "nearest" });
  const size = step.wg.split(",").map((x) => x.trim());
  while (size.length < 3) size.push("1");
  el("meta").textContent = `${step.origin.toUpperCase()} · GRID ${step.grid.join(" × ")}  ·  WORKGROUP ${size.join(" × ")}`;
  el("latency").textContent = `MEDIAN ${formatMs(agent, agentMad)} ms`;
  el("note").textContent = `${report.host} · Chromium ${report.chromium} · Median ± median absolute deviation over ${run.rounds * report.trials.length} warm runs. GPU times average eight separate profiling passes in trial ${trial.value}. < RES means below timestamp resolution.`;
  code.innerHTML = highlightWGSL(source);
  code.scrollTop = code.scrollLeft = 0;
  copy.textContent = "COPY WGSL";
  copy.onclick = async () => {
    try {
      await navigator.clipboard.writeText(source);
      if (code.textContent === source) copy.textContent = "COPIED";
    } catch {
      const range = document.createRange();
      range.selectNodeContents(code);
      window.getSelection()?.removeAllRanges();
      window.getSelection()?.addRange(range);
      copy.textContent = "SELECTED";
    }
  };
  const url = new URL(location.href);
  url.search = new URLSearchParams({ workload: name, trial: trial.value, step: String(index + 1) }).toString();
  history.replaceState(null, "", url);
}

workload.onchange = trial.onchange = () => render(0);
matchMedia("(max-width: 800px)").addEventListener("change", () => {
  el("steps").querySelector('[aria-pressed="true"]')?.scrollIntoView({ block: "nearest", inline: "nearest" });
});
render(Number(params.get("step")) - 1);
document.body.dataset.ready = "true";
