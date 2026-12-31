import type { DepthEngine } from "../src/depth/engine.js";

// Only this pass accesses the camera texture. Keep the center crop identical
// for the network, RGB preview and point cloud, including mirrored selfies.
const capture = `
@group(0) @binding(0) var frame:texture_2d<f32>;
@group(0) @binding(1) var linearSampler:sampler;
@group(0) @binding(2) var<storage,read_write> rgb:array<f32>;
@group(0) @binding(3) var<uniform> config:vec4f;
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3u){
 if(any(id.xy>=vec2u(config.xy))){return;}
 let ratio=vec2f(textureDimensions(frame))/config.xy;
 var uv=((vec2f(id.xy)+0.5)/config.xy-0.5)*min(ratio.x,ratio.y)/ratio+0.5;
 if(config.z>0.0){uv.x=1.0-uv.x;}
 let color=textureSampleLevel(frame,linearSampler,uv,0.0).rgb;
 let norm=(color-vec3f(0.485,0.456,0.406))/vec3f(0.229,0.224,0.225);
 let off=(id.y*u32(config.x)+id.x)*3u;
 rgb[off]=norm.x;rgb[off+1u]=norm.y;rgb[off+2u]=norm.z;
}`;

// One group reduces the range without mapping any pixels back to JS.
const normalize = `
@group(0) @binding(0) var<storage,read> rgb:array<f32>;
@group(0) @binding(1) var<storage,read> depth:array<f32>;
@group(0) @binding(2) var<storage,read_write> points:array<vec4f>;
@group(0) @binding(3) var<storage,read_write> bounds:vec2f;
@group(0) @binding(4) var<uniform> config:vec4f;
var<workgroup> ranges:array<vec2f,256>;
@compute @workgroup_size(256)
fn range(@builtin(local_invocation_index) j:u32){
 var p=vec2f(1e9);
 for(var i=j;i<u32(config.x*config.y);i+=256u){p=min(p,vec2f(depth[i],-depth[i]));}
 ranges[j]=p;workgroupBarrier();
 for(var s=128u;s>0u;s>>=1u){
 if(j<s){ranges[j]=min(ranges[j],ranges[j+s]);}
 workgroupBarrier();}
 if(j==0u){bounds=mix(ranges[0]*vec2f(1,-1),bounds,config.w);}
}
@compute @workgroup_size(256)
fn stabilize(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if(i>=u32(config.x*config.y)){return;}
 let color=vec3f(rgb[3u*i],rgb[3u*i+1u],rgb[3u*i+2u])*vec3f(0.229,0.224,0.225)+vec3f(0.485,0.456,0.406);
 let z=clamp((depth[i]-bounds.x)/max(0.0001,bounds.y-bounds.x),0.0,1.0);
 let old=points[i];
 let keep=config.w*(1.0-smoothstep(0.015,0.12,abs(z-old.w)+length(color-old.rgb)*0.25));
 points[i]=vec4f(color,mix(z,old.w,keep));
}`;

// Shared by the displayed geometry and the PLY exporter.
const far = 1.45,
  disparity = 1.1,
  pivot = 1.04;
const render = `
struct Settings {size:vec2f, yaw:f32,pitch:f32,zoom:f32,gain:f32,gray:f32,tint:f32,aspect:f32,radius:f32}
@group(0) @binding(0) var<storage,read> points:array<vec4f>;
@group(0) @binding(1) var<uniform> s:Settings;
fn palette(t:f32)->vec3f{
 if(s.gray>0.5){return vec3f(t);}
 let colors=array<vec3f,9>(vec3f(0,0,4),vec3f(32,12,74),vec3f(87,16,110),vec3f(138,34,106),
 vec3f(188,55,84),vec3f(227,89,51),vec3f(249,140,10),vec3f(249,201,50),vec3f(252,255,164));
 let i=min(u32(t*8.0),7u);return mix(colors[i],colors[i+1u],t*8.0-f32(i))/255.0;
}
struct V { @builtin(position) p:vec4f, @location(0) color:vec3f, @location(1) uv:vec2f }
@vertex fn panel(@builtin(vertex_index) id:u32,@builtin(instance_index) ix:u32)->V{
 let uv=vec2f(f32((id<<1u)&2u),f32(id&2u));
 return V(vec4f(uv*vec2f(2,-2)+vec2f(-1,1),0,1),vec3f(f32(ix)),uv);
}
@fragment fn preview(v:V)->@location(0) vec4f{
 let xy=vec2u(v.uv*s.size);
 let p=points[xy.y*u32(s.size.x)+xy.x];
 return vec4f(select(p.rgb,palette(p.w),v.color.x>0.5),1);
}
@vertex fn cloud(@builtin(vertex_index) j:u32,@builtin(instance_index) i:u32)->V{
 let p=points[i];
 let uv=(vec2f(f32(i%u32(s.size.x)),f32(i/u32(s.size.x)))+0.5)/s.size;
 let xy=(uv-0.5)*vec2f(s.size.x/s.size.y,-1.0);
 // Relative disparity has unknown scale and offset. Use a bounded virtual frustum.
 let z=${far}/(1.0+${disparity}*p.w);
 let xyz=vec3f(xy*z,(${pivot}-z)*s.gain);
 let x=dot(xyz.xz,vec2f(cos(s.yaw),sin(s.yaw)));
 let r=dot(xyz.xz,vec2f(-sin(s.yaw),cos(s.yaw)));
 let y=dot(vec2f(xyz.y,r),vec2f(cos(s.pitch),-sin(s.pitch)));
 let d=3.8-dot(vec2f(xyz.y,r),vec2f(sin(s.pitch),cos(s.pitch)));
 let corner=vec2f(f32(j&1u),f32(j>>1u))*2.0-1.0;
 let coord=(vec2f(x,y)+corner*s.radius*z/s.size.y)*s.zoom*6.3/vec2f(s.aspect,1.0);
 return V(vec4f(coord,d-0.5,d),select(p.rgb,palette(p.w),s.tint>0.5),corner);
}
@fragment fn paint(v:V)->@location(0) vec4f{
 if(dot(v.uv,v.uv)>1.0){discard;}return vec4f(v.color,1);
}`;

export function createView(device: GPUDevice, model: DepthEngine, canvases: HTMLCanvasElement[]) {
  const { width: w, height: h, input, output } = model;
  const format = navigator.gpu.getPreferredCanvasFormat();
  const contexts = canvases.map((canvas) => {
    const ctx = canvas.getContext("webgpu")!;
    ctx.configure({ device, format, alphaMode: "premultiplied" });
    return ctx;
  });
  const buffer = (size: number, usage = GPUBufferUsage.STORAGE) =>
    device.createBuffer({ size, usage: usage | GPUBufferUsage.COPY_DST });
  const points = buffer(w * h * 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC),
    bounds = buffer(8),
    config = buffer(16, GPUBufferUsage.UNIFORM),
    settings = buffer(48, GPUBufferUsage.UNIFORM);
  const compute = (code: string, entryPoint: string) =>
    device.createComputePipeline({
      layout: "auto",
      compute: { module: device.createShaderModule({ code }), entryPoint },
    });
  const grab = compute(capture, "main"),
    range = compute(normalize, "range"),
    smooth = compute(normalize, "stabilize");
  const sampler = device.createSampler({ minFilter: "linear", magFilter: "linear" });
  function bind(p: GPUComputePipeline | GPURenderPipeline, resources: Record<number, GPUBindingResource>) {
    return device.createBindGroup({
      layout: p.getBindGroupLayout(0),
      entries: Object.entries(resources).map(([b, resource]) => ({ binding: Number(b), resource })),
    });
  }
  const common = { 1: { buffer: output.gpuBuffer }, 3: { buffer: bounds }, 4: { buffer: config } };
  const rangeGroup = bind(range, common),
    smoothGroup = bind(smooth, { ...common, 0: { buffer: input.gpuBuffer }, 2: { buffer: points } });
  const module = device.createShaderModule({ code: render });
  function pipeline(cloud: boolean) {
    const p = device.createRenderPipeline({
      layout: "auto",
      vertex: { module, entryPoint: cloud ? "cloud" : "panel" },
      fragment: { module, entryPoint: cloud ? "paint" : "preview", targets: [{ format }] },
      primitive: { topology: cloud ? "triangle-strip" : "triangle-list" },
      depthStencil: cloud
        ? { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" }
        : undefined,
    });
    return { p, g: bind(p, { 0: { buffer: points }, 1: { buffer: settings } }) };
  }
  const panel = pipeline(false),
    cloud = pipeline(true);
  let tex: GPUTexture | undefined, group: GPUBindGroup, depth: GPUTexture | undefined;
  function feed(source: HTMLImageElement | HTMLVideoElement, mirror: boolean, history: number) {
    const W = source instanceof HTMLVideoElement ? source.videoWidth : source.naturalWidth;
    const H = source instanceof HTMLVideoElement ? source.videoHeight : source.naturalHeight;
    if (!W || !H || Math.max(W, H) > device.limits.maxTextureDimension2D)
      throw Error("Image dimensions exceed WebGPU limits.");
    if (!tex || tex.width !== W || tex.height !== H) {
      tex?.destroy();
      tex = device.createTexture({
        size: [W, H],
        format: "rgba8unorm",
        usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT,
      });
      group = bind(grab, {
        0: tex.createView(),
        1: sampler,
        2: { buffer: input.gpuBuffer },
        3: { buffer: config },
      });
    }
    device.queue.copyExternalImageToTexture({ source }, { texture: tex }, [W, H]);
    device.queue.writeBuffer(config, 0, new Float32Array([w, h, +mirror, history]));
    const enc = device.createCommandEncoder(),
      pass = enc.beginComputePass();
    pass.setPipeline(grab);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
    pass.end();
    device.queue.submit([enc.finish()]);
  }
  const camera = { yaw: -0.19, pitch: 0.04, zoom: 0.77, gain: 1, gray: false, tint: false, radius: 0.8 };
  function draw(update: boolean, panels = true) {
    const enc = device.createCommandEncoder();
    if (update) {
      const p = enc.beginComputePass();
      p.setPipeline(range);
      p.setBindGroup(0, rangeGroup);
      p.dispatchWorkgroups(1);
      p.setPipeline(smooth);
      p.setBindGroup(0, smoothGroup);
      p.dispatchWorkgroups(Math.ceil((w * h) / 256));
      p.end();
    }
    const aspect = canvases[2]!.clientWidth / Math.max(1, canvases[2]!.clientHeight);
    device.queue.writeBuffer(
      settings,
      0,
      new Float32Array([
        w,
        h,
        camera.yaw,
        camera.pitch,
        camera.zoom,
        camera.gain,
        +camera.gray,
        +camera.tint,
        aspect,
        camera.radius,
      ]),
    );
    contexts.forEach((ctx, i) => {
      if (i !== 2 && !panels) return;
      const canvas = canvases[i]!;
      const isCloud = i === 2;
      const W = isCloud ? Math.max(1, Math.round(canvas.clientWidth * Math.min(devicePixelRatio, 2))) : w;
      const H = isCloud ? Math.max(1, Math.round(canvas.clientHeight * Math.min(devicePixelRatio, 2))) : h;
      if (canvas.width !== W || canvas.height !== H) {
        canvas.width = W;
        canvas.height = H;
      }
      if (isCloud && (!depth || depth.width !== W || depth.height !== H)) {
        depth?.destroy();
        depth = device.createTexture({
          size: [W, H],
          format: "depth24plus",
          usage: GPUTextureUsage.RENDER_ATTACHMENT,
        });
      }
      const pass = enc.beginRenderPass({
        colorAttachments: [
          {
            view: ctx.getCurrentTexture().createView(),
            loadOp: "clear",
            clearValue: [0, 0, 0, 0],
            storeOp: "store",
          },
        ],
        depthStencilAttachment: isCloud
          ? { view: depth!.createView(), depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "discard" }
          : undefined,
      });
      const { p, g } = isCloud ? cloud : panel;
      pass.setPipeline(p);
      pass.setBindGroup(0, g);
      if (isCloud) pass.draw(4, w * h);
      else pass.draw(3, 1, 0, i);
      pass.end();
    });
    device.queue.submit([enc.finish()]);
  }
  // Explicit export only. No readback on the frame path.
  async function exportPLY() {
    const read = device.createBuffer({
      size: points.size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    try {
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(points, 0, read, 0, points.size);
      device.queue.submit([enc.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const p = new Float32Array(read.getMappedRange());
      const data = new DataView(new ArrayBuffer(w * h * 15));
      for (let i = 0; i < w * h; i++) {
        const z = far / (1 + disparity * p[4 * i + 3]!);
        data.setFloat32(i * 15, (((i % w) + 0.5 - w / 2) / h) * z, true);
        data.setFloat32(i * 15 + 4, (0.5 - (Math.floor(i / w) + 0.5) / h) * z, true);
        data.setFloat32(i * 15 + 8, (pivot - z) * camera.gain, true);
        for (let c = 0; c < 3; c++) data.setUint8(i * 15 + 12 + c, Math.round(255 * p[4 * i + c]!));
      }
      const header = [
        "ply",
        "format binary_little_endian 1.0",
        "comment relative units",
        "element vertex " + w * h,
        "property float x",
        "property float y",
        "property float z",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
        "end_header",
        "",
      ].join("\n");
      return new Blob([header, data.buffer], { type: "application/octet-stream" });
    } finally {
      read.destroy();
    }
  }
  return {
    camera,
    feed,
    draw,
    exportPLY,
    dispose() {
      for (const b of [points, bounds, config, settings]) b.destroy();
      tex?.destroy();
      depth?.destroy();
      contexts.forEach((ctx) => ctx.unconfigure());
    },
  };
}
