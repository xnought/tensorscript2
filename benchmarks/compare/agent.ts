import { clearAutotuneCache } from "../../src/compiler/autotune.js";
import type { ProgramOptions } from "../../src/compiler/program.js";
import { VisionProgram } from "../../src/nn/vision.js";
import type { RuntimeContext } from "../../src/runtime/device.js";
import type { Tensor } from "../../src/tensor.js";
import { forward, shapes, type Case, type Ops } from "./workloads.js";

// Offline choices from the M3 Max search. Freeze these before timing.
// BEAM still selects tile sizes etc. on the actual GPU during compilation.
export const settings = {
  chain:        { vanilla: true,  autotune: false },
  mm512:        { vanilla: true,  autotune: false },
  mm1024:       { vanilla: true,  autotune: true },
  sum:          { vanilla: true,  autotune: false },
  softmax:      { vanilla: true,  autotune: false },
  mlp:          { vanilla: true,  autotune: true },
  residualNorm: { vanilla: true,  autotune: true },
  attention:    { vanilla: false, autotune: false },
  ffn:          { vanilla: false, autotune: false },
  encoder:      { vanilla: false, autotune: true },
} satisfies Record<Case, ProgramOptions>;

export async function compileAgentProgram(ctx: RuntimeContext, name: Case) {
  clearAutotuneCache();
  const p = new VisionProgram(ctx);
  const args = shapes[name].map((shape) => p.input(shape));
  const ops: Ops<Tensor> = {
    chain: (x, a, b, c) => x.mul(a).add(b).sub(c).relu(),
    mm: (x, w, relu) => (relu ? x.matmul(w).relu() : x.matmul(w)),
    add: (x, y) => x.add(y),
    sum: (x) => x.sum(-1, true),
    softmax: (x) => x.softmax(),
    norm: (x, w, b) => p.norm(x, w, b, 1e-5),
    attention: (q, k, v) => p.attention(q, k, v, 8),
  };
  const out = p.block(forward(name, ops, args));
  const compiled = await p.compile(args, [out], settings[name]);
  return { args, out, compiled };
}
