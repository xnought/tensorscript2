import { parseSafetensorsFromSource, decodeSafetensorF32 } from "../diffusion/safetensors.js";
import { createMemoryGgufSource } from "../llm/gguf.js";
import type { RuntimeContext } from "../runtime/device.js";
import type { ProgramOptions } from "../compiler/program.js";
import type { Tensor } from "../tensor.js";
import { VisionProgram, expand2d } from "../nn/vision.js";
import { positions } from "./positions.js";

export const sizes = { fast: [224, 126], balanced: [336, 196], quality: [448, 252] } as const;
export type Mode = keyof typeof sizes;

/** Depth Anything V2 Small. Input: normalized HWC RGB; output: relative inverse depth. */
export async function createDepth(
  ctx: RuntimeContext,
  bytes: Uint8Array,
  mode: Mode = "balanced",
  trace = false,
  options: ProgramOptions = {},
) {
  const [width, height] = sizes[mode];
  const w = width / 14,
    h = height / 14,
    n = w * h,
    m = n + 1;
  const file = await parseSafetensorsFromSource(createMemoryGgufSource(bytes));
  const g = new VisionProgram(ctx);
  function info(name: string) {
    const t = file.tensors.get(name);
    if (!t) throw Error("Missing depth weight " + name);
    return t;
  }
  function floats(name: string) {
    const t = info(name),
      start = file.dataStart + t.dataOffset;
    return decodeSafetensorF32(bytes.subarray(start, start + t.byteLength), t);
  }
  const weights = new Map<string, Tensor>();
  function weight(name: string) {
    let t = weights.get(name);
    if (!t) {
      t = g.constant(info(name).shape, () => floats(name));
      weights.set(name, t);
    }
    return t;
  }
  const taps = new Map<string, Tensor>();
  const mark = (name: string, t: Tensor) => {
    if (trace) taps.set(name, t);
    return t;
  };
  const linear = (x: Tensor, name: string, gelu = false) =>
    g.linear(x, weight(name + ".weight"), weight(name + ".bias"), gelu);
  const norm = (x: Tensor, name: string) => g.norm(x, weight(name + ".weight"), weight(name + ".bias"));
  const pointwise = (x: Tensor, name: string) =>
    g.conv(x, weight(name + ".weight"), weight(name + ".bias"), 1, 0);
  const conv = (x: Tensor, name: string, stride = 1, relu = false, skip?: Tensor) => {
    const bias = name + ".bias";
    return g.conv(
      x,
      weight(name + ".weight"),
      file.tensors.has(bias) ? weight(bias) : undefined,
      stride,
      1,
      relu,
      skip,
    );
  };

  g.stage = "Patches";
  const input = g.input([height, width, 3]);
  const emb = "backbone.embeddings.";
  const patches = g.conv(
    input,
    weight(emb + "patch_embeddings.projection.weight"),
    weight(emb + "patch_embeddings.projection.bias"),
    14,
    0,
  );
  // Constant-fold the class token and bicubic resampling of the learned position table.
  const pos = g.constant([m, 384], () =>
    positions(floats(emb + "position_embeddings"), floats(emb + "cls_token"), w, h),
  );
  let x = mark(
    "embed0",
    g.block(
      patches
        .reshape([n, 384])
        .pad([
          [1, 0],
          [0, 0],
        ])
        .add(pos),
    ),
  );
  const levels: Tensor[] = [];
  g.stage = "ViT-S/14";
  for (let i = 0; i < 12; i++) {
    const l = "backbone.encoder.layer." + i + ".";
    const ln = norm(x, l + "norm1");
    const project = (suffix: string) => linear(ln, l + "attention.attention." + suffix);
    const attention = g.attention(project("query"), project("key"), project("value"), 6);
    const proj = linear(attention, l + "attention.output.dense");
    x = g.block(x.add(proj.mul(weight(l + "layer_scale1.lambda1"))));
    const hidden = linear(norm(x, l + "norm2"), l + "mlp.fc1", true);
    const mlp = linear(hidden, l + "mlp.fc2");
    x = mark("block" + i + "-0", g.block(x.add(mlp.mul(weight(l + "layer_scale2.lambda1")))));
    if ((i + 1) % 3 === 0) {
      levels.push(
        g.block(
          norm(x, "backbone.layernorm").shrink([
            [1, m],
            [0, 384],
          ]),
        ),
      );
    }
  }

  g.stage = "Reassemble";
  const pyramid = levels
    .map((level, i) => {
      const l = "neck.reassemble_stage.layers." + i + ".";
      let y = pointwise(level.reshape([h, w, 384]), l + "projection");
      if (i < 2) y = g.block(expand2d(y, weight(l + "resize.weight"), weight(l + "resize.bias")));
      if (i === 3) y = conv(y, l + "resize", 2);
      return conv(y, "neck.convs." + i);
    })
    .reverse();

  g.stage = "Fusion";
  let fused: Tensor | undefined;
  for (const [i, y] of pyramid.entries()) {
    const l = "neck.fusion_stage.layers." + i + ".";
    function residual(b: Tensor, j: number) {
      const path = l + "residual_layer" + j + ".convolution";
      const act = g.block(b.relu());
      return conv(conv(act, path + "1", 1, true), path + "2", 1, false, b);
    }
    const joined: Tensor = fused ? g.block(fused.add(residual(y, 1))) : y;
    const [H, W] = pyramid[i + 1]?.shape ?? [h * 8, w * 8];
    const up = g.resize(residual(joined, 2), H!, W!);
    fused = mark("fusion" + i, pointwise(up, l + "projection"));
  }
  g.stage = "Depth head";
  const small = conv(fused!, "head.conv1");
  const features = conv(g.resize(small, height, width), "head.conv2", 1, true);
  const output = g.block(
    features
      .mul(weight("head.conv3.weight").reshape([32]))
      .sum(-1)
      .add(weight("head.conv3.bias"))
      .relu(),
  );

  const { bindings, ...program } = await g.compile([input], [output, ...taps.values()], options);
  return {
    ...program,
    width,
    height,
    input: bindings.get(input)!,
    output: bindings.get(output)!,
    taps: new Map([...taps].map(([name, t]) => [name, bindings.get(t)!])),
  };
}
export type DepthEngine = Awaited<ReturnType<typeof createDepth>>;
