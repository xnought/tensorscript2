import {
  planLinear,
  compileLinearSplitReduceIR,
  compileF16Conv2d3x3IR,
  compileF16LinearIR,
  compileLayerNormIR,
  compileMultiHeadAttnIR,
} from "../diffusion/kernels.js";
import {
  parseSafetensorsFromSource,
  decodeSafetensorF32,
  packConv2dOhwiF16U32,
  packLinearTiledF16U32,
  f16ViewOf,
} from "../diffusion/safetensors.js";
import { createMemoryGgufSource } from "../llm/gguf.js";
import type { RuntimeContext } from "../runtime/device.js";
import type { ManagedBuffer as Buf } from "../runtime/bufferPool.js";
import type { DispatchSpec } from "../runtime/executor.js";
import { positions, patchify, bilinear, expand, elementwise } from "./kernels.js";

export const sizes = { fast: [224, 126], balanced: [336, 196], quality: [448, 252] } as const;
export type Mode = keyof typeof sizes;

/** Fixed-shape Depth Anything V2 Small. Input: normalized HWC RGB; output: relative inverse depth. */
export async function createDepth(
  ctx: RuntimeContext,
  bytes: Uint8Array,
  mode: Mode = "balanced",
  trace = false,
) {
  const [width, height] = sizes[mode];
  const w = width / 14,
    h = height / 14,
    n = w * h,
    m = n + 1;
  const file = await parseSafetensorsFromSource(createMemoryGgufSource(bytes));
  const owned: Buf[] = [];
  const dispose = () => {
    for (const b of owned) ctx.bufferPool.release(b);
    owned.length = 0;
  };
  function allocate(count: number, data?: ArrayBufferView) {
    const b = ctx.bufferPool.acquireExactStorage(data?.byteLength ?? count * 4);
    owned.push(b);
    if (data) ctx.bufferPool.upload(b, data);
    return b;
  }
  const upload = (data: ArrayBufferView) => allocate(0, data);
  function tensor(name: string) {
    const info = file.tensors.get(name);
    if (!info) throw new Error("Missing depth weight " + name);
    const start = file.dataStart + info.dataOffset;
    return { info, raw: bytes.subarray(start, start + info.byteLength) };
  }
  function floats(name: string) {
    const { info, raw } = tensor(name);
    return decodeSafetensorF32(raw, info);
  }
  const weights = new Map<string, Buf>();
  function weight(name: string) {
    let b = weights.get(name);
    if (!b) {
      b = upload(floats(name));
      weights.set(name, b);
    }
    return b;
  }
  const steps: DispatchSpec[] = [];
  let stage = "Patches";
  function emit(wgsl: string, buffers: Buf[], workgroups: [number, number, number]) {
    steps.push({ key: wgsl, wgsl, buffers, workgroups, label: stage });
    return buffers[0]!;
  }
  function map(count: number, inputs: Record<string, Buf>, code: string, out = allocate(count)) {
    return emit(
      elementwise(count, Object.keys(inputs), code),
      [out, ...Object.values(inputs)],
      [Math.ceil(count / 256), 1, 1],
    );
  }
  // Scratch for one linear at a time. Split short, deep products over the reduction axis.
  const partials = allocate(m * 384 * 8);
  function dense(x: Buf, name: string, rows: number, out?: Buf, gelu = false) {
    const { info, raw } = tensor(name + ".weight");
    const dim = info.shape[0]!,
      k = info.shape[1]!;
    const b = upload(packLinearTiledF16U32(f16ViewOf(raw, info), dim, k));
    const dest = out ?? allocate(rows * dim),
      bias = weight(name + ".bias"),
      act = gelu ? "gelu_erf" : "none";
    const { rowThreads, kSplit, workgroups } = planLinear(rows, k, dim);
    if (kSplit > 1 && rows * dim * kSplit <= partials.byteLength / 4) {
      emit(
        compileF16LinearIR(rows, k, dim, false, "none", undefined, kSplit, rowThreads, "tiled").wgsl,
        [partials, x, b],
        workgroups,
      );
      return emit(
        compileLinearSplitReduceIR(rows, dim, kSplit, true, act).wgsl,
        [dest, partials, bias],
        [Math.ceil((rows * dim) / 256), 1, 1],
      );
    }
    return emit(
      compileF16LinearIR(rows, k, dim, true, act, undefined, 1, rowThreads, "tiled").wgsl,
      [dest, x, b, bias],
      [workgroups[0], workgroups[1], 1],
    );
  }
  function conv(x: Buf, name: string, W: number, H: number, stride = 1, relu = false, skip?: Buf) {
    const { info, raw } = tensor(name + ".weight");
    const [co, ci] = info.shape as [number, number, number, number];
    const rows = Math.ceil(W / stride) * Math.ceil(H / stride);
    const bias = file.tensors.has(name + ".bias");
    // The two deepest 3x3 layers have very few output pixels but 3456 channels
    // per dot product. Materialize just these windows to parallelize over K.
    if (ci === 384 && rows <= n && !relu && !skip) {
      const cols = map(
        rows * 3456,
        { a: x },
        `
    let r=i/3456u; let kernel=(i/384u)%9u;
    let px=i32((r%${Math.ceil(W / stride)}u)*${stride}u+kernel%3u)-1;
    let py=i32((r/${Math.ceil(W / stride)}u)*${stride}u+kernel/3u)-1;
    var v=0.0;
    if(px>=0 && px<${W} && py>=0 && py<${H}){v=a[u32(py*${W}+px)*384u+i%384u];}
    dst[i]=v;`,
      );
      const { packed } = packConv2dOhwiF16U32(raw, info);
      const tiled = upload(packLinearTiledF16U32(new Uint16Array(packed.buffer), co, 3456));
      const plan = planLinear(rows, 3456, co);
      if (rows * co * plan.kSplit > partials.byteLength / 4)
        throw Error("Insufficient convolution scratch space");
      emit(
        compileF16LinearIR(rows, 3456, co, false, "none", undefined, plan.kSplit, plan.rowThreads, "tiled")
          .wgsl,
        [partials, cols, tiled],
        plan.workgroups,
      );
      return emit(
        compileLinearSplitReduceIR(rows, co, plan.kSplit, bias).wgsl,
        [allocate(rows * co), partials, ...(bias ? [weight(name + ".bias")] : [])],
        [Math.ceil((rows * co) / 256), 1, 1],
      );
    }
    const buffers = [allocate(rows * co), x, upload(packConv2dOhwiF16U32(raw, info).packed)];
    if (bias) buffers.push(weight(name + ".bias"));
    if (skip) buffers.push(skip);
    return emit(compileF16Conv2d3x3IR(H, W, ci, co, stride, bias, relu, !!skip).wgsl, buffers, [
      Math.ceil(co / (co <= 64 ? 64 : 128)),
      Math.ceil(rows / 64),
      1,
    ]);
  }
  const norm = (x: Buf, name: string, out: Buf) =>
    emit(
      compileLayerNormIR(m, 384, 1e-6).wgsl,
      [out, x, weight(name + ".weight"), weight(name + ".bias")],
      [m, 1, 1],
    );
  const taps = new Map<string, Buf>();
  const mark = (name: string, x: Buf) => {
    if (trace) taps.set(name, x);
    return x;
  };
  try {
    const input = allocate(width * height * 3);
    const patches = map(n * 588, { rgb: input }, patchify(width));
    // The learned 14x14 patch projection is stored in OIHW order. Flatten to HWC.
    const emb = "backbone.embeddings.";
    const kernel = tensor(emb + "patch_embeddings.projection.weight");
    const projected = emit(
      compileF16LinearIR(n, 588, 384, true).wgsl,
      [
        allocate(n * 384),
        patches,
        upload(packConv2dOhwiF16U32(kernel.raw, kernel.info).packed),
        weight(emb + "patch_embeddings.projection.bias"),
      ],
      [3, Math.ceil(n / 64), 1],
    );
    const pos = upload(positions(floats(emb + "position_embeddings"), floats(emb + "cls_token"), w, h));
    const d = m * 384;
    let x = mark(
      "embed0",
      map(d, { pos, projected }, "dst[i]=pos[i]; if(i>=384u){dst[i]+=projected[i-384u];}"),
    );
    const tmp = () => allocate(d);
    const q = tmp(),
      k = tmp(),
      v = tmp(),
      a = tmp(),
      ln = tmp(),
      proj = tmp(),
      hidden = allocate(d * 4),
      mid = tmp(),
      next = trace ? undefined : tmp();
    const levels: Buf[] = [];
    const sg = ctx.hasSubgroups;
    stage = "ViT-S/14";
    for (let i = 0; i < 12; i++) {
      const l = "backbone.encoder.layer." + i + ".";
      norm(x, l + "norm1", ln);
      dense(ln, l + "attention.attention.query", m, q);
      dense(ln, l + "attention.attention.key", m, k);
      dense(ln, l + "attention.attention.value", m, v);
      emit(
        compileMultiHeadAttnIR(m, m, 6, 64, false, false, sg).wgsl,
        [a, q, k, v],
        [Math.ceil(m / (sg ? 4 : 64)), 6, 1],
      );
      dense(a, l + "attention.output.dense", m, proj);
      const res = "dst[i]=base[i]+proj[i]*scale[i%384u];";
      map(d, { base: x, proj, scale: weight(l + "layer_scale1.lambda1") }, res, mid);
      norm(mid, l + "norm2", ln);
      dense(ln, l + "mlp.fc1", m, hidden, true);
      dense(hidden, l + "mlp.fc2", m, proj);
      x = mark(
        "block" + i + "-0",
        map(d, { base: mid, proj, scale: weight(l + "layer_scale2.lambda1") }, res, next),
      );
      if ((i + 1) % 3 === 0) {
        norm(x, "backbone.layernorm", ln);
        levels.push(map(n * 384, { a: ln }, "dst[i]=a[i+384u];"));
      }
    }
    stage = "Reassemble";
    const pyramid = levels
      .map((level, i) => {
        const l = "neck.reassemble_stage.layers." + i + ".";
        const c = [48, 96, 192, 384][i]!;
        const scale = 4 / 2 ** i;
        let y = dense(level, l + "projection", n);
        if (scale > 1)
          y = map(
            n * c * scale ** 2,
            { a: y, weight: weight(l + "resize.weight"), bias: weight(l + "resize.bias") },
            expand(w, c, scale),
          );
        if (scale < 1) y = conv(y, l + "resize", w, h, 2);
        const W = Math.ceil(w * scale),
          H = Math.ceil(h * scale);
        return { W, H, y: conv(y, "neck.convs." + i, W, H) };
      })
      .reverse();
    stage = "Fusion";
    let fused: Buf | undefined;
    for (const [i, { W, H, y }] of pyramid.entries()) {
      const l = "neck.fusion_stage.layers." + i + ".";
      const count = W * H * 64;
      function residual(b: Buf, j: number) {
        const path = l + "residual_layer" + j + ".convolution";
        const act = map(count, { a: b }, "dst[i]=max(a[i],0.0);");
        return conv(conv(act, path + "1", W, H, 1, true), path + "2", W, H, 1, false, b);
      }
      const joined: Buf = fused ? map(count, { a: fused, b: residual(y, 1) }, "dst[i]=a[i]+b[i];") : y;
      const nw = pyramid[i + 1]?.W ?? W * 2,
        nh = pyramid[i + 1]?.H ?? H * 2;
      const up = map(nw * nh * 64, { a: residual(joined, 2) }, bilinear(W, H, nw, nh, 64));
      fused = mark("fusion" + i, dense(up, l + "projection", nw * nh));
    }
    stage = "Depth head";
    const small = conv(fused!, "head.conv1", 8 * w, 8 * h);
    const count = width * height;
    const up = map(count * 32, { a: small }, bilinear(8 * w, 8 * h, width, height, 32));
    const features = conv(up, "head.conv2", width, height, 1, true);
    const output = map(
      count,
      { a: features, k: weight("head.conv3.weight"), b: weight("head.conv3.bias") },
      "var z=b[0];for(var j=0u;j<32u;j++){z+=a[i*32u+j]*k[j];}dst[i]=max(z,0.0);",
    );
    const prepared = ctx.executor.prepareBatch(steps);
    return {
      width,
      height,
      input,
      output,
      taps,
      steps,
      dispose,
      run: (profile = false) => ctx.executor.runPreparedBatch(prepared, profile),
    };
  } catch (e) {
    dispose();
    throw e;
  }
}
export type DepthEngine = Awaited<ReturnType<typeof createDepth>>;
