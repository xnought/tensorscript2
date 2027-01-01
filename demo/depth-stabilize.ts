// Normalize relative inverse depth entirely on the GPU. The range pass runs
// once per frame, before stabilize replaces the previous RGB + depth points.
const normalize = `
struct History {
  // Min, max, mean and standard deviation in model units.
  stats: vec4f,
  // Depth offset, scale, pixel history weight and motion sensitivity.
  display: vec4f,
}
@group(0) @binding(0) var<storage,read> rgb:array<f32>;
@group(0) @binding(1) var<storage,read> depth:array<f32>;
@group(0) @binding(2) var<storage,read_write> points:array<vec4f>;
@group(0) @binding(3) var<storage,read_write> history:History;
@group(0) @binding(4) var<uniform> config:vec4f;
var<workgroup> ranges:array<vec4f,256>;
var<workgroup> motion:array<vec4f,256>;

fn colorAt(i:u32)->vec3f {
  return vec3f(rgb[3u*i],rgb[3u*i+1u],rgb[3u*i+2u])*vec3f(0.229,0.224,0.225)+vec3f(0.485,0.456,0.406);
}

@compute @workgroup_size(256)
fn range(@builtin(local_invocation_index) j:u32){
  let n=u32(config.x*config.y);
  var p=vec4f(1e9,1e9,0,0);
  for(var i=j;i<n;i+=256u){
    let z=depth[i];
    p=vec4f(min(p.xy,vec2f(z,-z)),p.zw+vec2f(z,z*z));
  }
  // Sample RGB changes across the frame. A change in exposure tends to
  // move most colors in the same direction, unlike a pan or a scene cut.
  var change=vec4f(0);
  for(var k=j;k<2048u;k+=256u){
    let i=k*n/2048u;
    let delta=colorAt(i)-points[i].rgb;
    change+=vec4f(delta,dot(delta,delta));
  }
  ranges[j]=p;
  motion[j]=change;
  workgroupBarrier();
  for(var s=128u;s>0u;s>>=1u){
    if(j<s){
      let a=ranges[j];
      let b=ranges[j+s];
      ranges[j]=vec4f(min(a.xy,b.xy),a.zw+b.zw);
      motion[j]+=motion[j+s];
    }
    workgroupBarrier();
  }
  if(j==0u){
    let m=motion[0]/2048.0;
    // Let the exposure settle over several frames. Large cuts still reset immediately.
    let coherence=dot(m.rgb,m.rgb)/max(0.0036,m.w);
    let exposure=max(smoothstep(0.45,0.75,coherence),0.85*(1.0-history.display.w))
                 *config.w*(1.0-smoothstep(0.3,0.45,sqrt(m.w)));
    let moving=smoothstep(0.03,0.12,sqrt(m.w))*(1.0-exposure);
    let retain=config.w*(1.0-moving);
    let moments=ranges[0].zw/f32(n);
    let mean=moments.x;
    let sigma=sqrt(max(1e-8,moments.y-mean*mean));
    let current=vec4f(ranges[0].x,-ranges[0].y,mean,sigma);
    // Align the prediction to a moving reference before fading individual
    // pixels. First frames, stills and cuts use ordinary min-max normalization.
    let stats=mix(current,history.stats,0.96*retain);
    let span=max(0.0001,stats.y-stats.x);
    let scale=clamp(stats.w/sigma,0.5,2.0);
    history.stats=stats;
    history.display=vec4f(mean+(stats.x-stats.z)/scale,scale/span,0.93*retain,1.0-exposure);
  }
}

@compute @workgroup_size(256)
fn stabilize(@builtin(global_invocation_id) id:vec3u){
  let i=id.x;
  if(i>=u32(config.x*config.y)){return;}
  let color=colorAt(i);
  let old=points[i];
  let t=history.display;
  let z=clamp((depth[i]-t.x)*t.y,0.0,1.0);
  // Small depth changes need RGB evidence. A large occlusion can cross a
  // nearly identical background, so allow a fast response even at low contrast.
  let gap=abs(z-old.w);
  let threshold=mix(0.09,0.033,smoothstep(0.04,0.20,gap));
  let moving=max(smoothstep(0.022,threshold,length(color-old.rgb)),smoothstep(0.25,0.45,gap))*t.w;
  points[i]=vec4f(color,mix(z,old.w,t.z*(1.0-moving)));
}`;

// The history is two vec4s per view. The existing point cloud doubles as
// per-pixel history, so this needs no extra full-resolution buffers.
export function createStabilizer(
  device: GPUDevice,
  input: GPUBuffer,
  prediction: GPUBuffer,
  points: GPUBuffer,
  config: GPUBuffer,
) {
  const history = device.createBuffer({ size: 32, usage: GPUBufferUsage.STORAGE });
  const module = device.createShaderModule({ code: normalize });
  const entries = [input, prediction, points, history, config].map((buffer, binding) => ({
    binding, resource: { buffer },
  }));
  function stage(entryPoint: string, groups: number) {
    const pipeline = device.createComputePipeline({ layout: "auto", compute: { module, entryPoint } });
    const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
    return (pass: GPUComputePassEncoder) => {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(groups);
    };
  }
  const range = stage("range", 1);
  const stabilize = stage("stabilize", Math.ceil(points.size / (16 * 256)));
  return {
    run(pass: GPUComputePassEncoder) {
      range(pass);
      stabilize(pass);
    },
    dispose: () => history.destroy(),
  };
}
