<p align="center">
  <img src="demo/public/logo.svg" alt="TensorScript v2" width="72" />
</p>

<h1 align="center">TensorScript v2</h1>

<p align="center">
  A lazy, fusing WebGPU tensor compiler, autograd engine, quantized MoE runtime, and live SD-Turbo diffusion engine in pure TypeScript — zero ML framework dependencies.<br/>
  <b><a href="https://xnought.github.io/tensorscript2/">3D Gaussian Splatting</a></b> ·
  <b><a href="https://xnought.github.io/tensorscript2/chat.html?model=granite">MoE Chat (Granite-3.1-1B)</a></b> ·
  <b><a href="https://xnought.github.io/tensorscript2/chat.html?model=olmoe">MoE Chat (OLMoE-1B-7B)</a></b> ·
  <b><a href="https://xnought.github.io/tensorscript2/diffusion.html">Live Diffusion (SD-Turbo)</a></b>
</p>

---

### Live WebGPU Demos

<table>
  <tr>
    <td width="50%" align="center">
      <b><a href="https://xnought.github.io/tensorscript2/">3D Gaussian Splatting (Tanks &amp; Temples)</a></b><br/>
      <sub>32,768 splats · 111 steps/s · 5.3 ms/step · 23.1 dB PSNR in 13s</sub><br/><br/>
      <a href="https://xnought.github.io/tensorscript2/"><img src="assets/3dgs-demo.gif" alt="3D Gaussian Splatting live training in WebGPU" width="100%" /></a>
    </td>
    <td width="50%" align="center">
      <b><a href="https://xnought.github.io/tensorscript2/chat.html?model=olmoe">Sparse MoE Chat</a> (<a href="https://xnought.github.io/tensorscript2/chat.html?model=olmoe">OLMoE-1B-7B</a> &amp; <a href="https://xnought.github.io/tensorscript2/chat.html?model=granite">Granite-3.1</a>)</b><br/>
      <sub>64×Top-8 MoE (173 tok/s) &amp; 32×Top-8 MoE (318 tok/s) · live expert routing</sub><br/><br/>
      <a href="https://xnought.github.io/tensorscript2/chat.html?model=olmoe"><img src="assets/moe-chat-demo.gif" alt="MoE Chat live WebGPU inference with expert routing" width="100%" /></a>
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <b><a href="https://xnought.github.io/tensorscript2/diffusion.html">Live Diffusion &amp; Internals (SD-Turbo 512×512)</a></b><br/>
      <sub>574 ms/img (1-step) · 57 ms TAESD · live zₜ noise→image trajectory · 20-head UNet cross-attention token heatmaps</sub><br/><br/>
      <a href="https://xnought.github.io/tensorscript2/diffusion.html"><img src="assets/diffusion-demo.gif" alt="SD-Turbo live WebGPU text-to-image diffusion with denoising trajectory and cross-attention heatmaps" width="88%" /></a>
    </td>
  </tr>
</table>

---

### What It Is

TensorScript v2 is an experiment in how far [TensorScript v1](https://github.com/xnought/tensorscript) can be pushed in the AI agents era — drawing directly on [tinygrad](https://github.com/tinygrad/tinygrad) (`UOp` IR, lazy fusion, `DEBUG` telemetry) and [JAX](https://github.com/jax-ml/jax) (functional `grad`, `jit`). It compiles lazy tensor graphs into fused, `vec4<f32>`-vectorized WGSL compute shaders with reverse-mode autograd, hardware `timestamp-query` profiling, and a zero-dependency streaming GGUF `Q4_0` MoE runtime — running identically in **Chrome/Safari WebGPU** and **Node.js (Dawn)**.

### References & Credits

- **Compiler & Autograd**: [TensorScript v1](https://github.com/xnought/tensorscript) · [tinygrad](https://github.com/tinygrad/tinygrad) · [JAX](https://github.com/jax-ml/jax)
- **3D Gaussian Splatting**: [3D Gaussian Splatting (Kerbl et al., 2023)](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) · [Tanks and Temples (`train` dataset)](https://www.tanksandtemples.org/)
- **MoE Models & Quantization**: [IBM Granite-3.1-1B-A400M-Instruct](https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-instruct) ([bartowski GGUF](https://huggingface.co/bartowski/granite-3.1-1b-a400m-instruct-GGUF)) · [AllenAI OLMoE-1B-7B-0125-Instruct](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct-GGUF) · [GGUF / llama.cpp](https://github.com/ggml-org/llama.cpp)
- **Live Diffusion**: [Stability AI SD-Turbo](https://huggingface.co/stabilityai/sd-turbo) · [TAESD (madebyollin)](https://huggingface.co/madebyollin/taesd)

---

### End-to-End WebGPU Speeds

Measured on Apple Silicon (live Chromium WebGPU, hardware `timestamp-query`):

| Workload | Config | Speed | GPU Time | VRAM |
|---|---|---:|---:|---:|
| **3D Gaussian Splatting** (`train`) | 32,768 splats · 32 views · 512×284 | **111.0 steps/s** | **5.3 ms / step** | ~120 MB |
| **Granite-3.1-1B-A400M** (MoE `Q4_0`) | 24L · 32 experts Top-8 (400M active) | **318.4 tok/s** | **2.66 ms / tok** | 0.75 GiB |
| **OLMoE-1B-7B-0125** (MoE `Q4_0`) | 16L · 64 experts Top-8 (1.3B active) | **172.6 tok/s** | **5.22 ms / tok** | 3.70 GiB |
| **SD-Turbo Diffusion** (`512×512`) | OpenCLIP ViT-H + 865M UNet FP16 + TAESD | **574 ms / img** (1-step) | **466 ms UNet** | 2.34 GiB |
| **Tiled `vec4` Matmul** (`1024 × 1024`) | `64×128×16` · `8×8` register upcast | **2.98 TF/s** | **0.72 ms** | — |
| **Fused Elementwise JIT** (`Q2`) | 4M elements · 4 fused ops | **320 GB/s** | — | — |

---

### TensorScript v1 vs v2

Head-to-head median GPU completion time on the exact same `GPUDevice` ([TensorScript v1](https://github.com/xnought/tensorscript) vs v2):

| Operation | TensorScript v1 | TensorScript v2 | Speedup |
|---|---:|---:|---:|
| **Elementwise Chain** (`1M`, 4 fused ops) | 0.94 ms | **0.44 ms** | **2.1×** |
| **Matmul** (`512 × 512`) | 2.77 ms | **0.77 ms** | **3.6×** |
| **Matmul** (`1024 × 1024`) | 6.63 ms | **1.09 ms** | **6.1×** |
| **Row Sum Reduction** (`1024 × 1024`) | 0.30 ms | **0.17 ms** | **1.8×** |
| **Softmax** (`1024 × 512`) | 0.86 ms | **0.16 ms** | **5.5×** |
| **2-Layer MLP Forward** (`256×512→512→256`) | 0.93 ms | **0.38 ms** | **2.4×** |

---

### Quickstart

```bash
pnpm install
pnpm dev
```

- **3D Gaussian Splatting**: `http://localhost:5173/`
- **MoE Chat (Granite-3.1-1B-A400M)**: `http://localhost:5173/chat.html?model=granite`
- **MoE Chat (OLMoE-1B-7B-0125)**: `http://localhost:5173/chat.html?model=olmoe`
- **Live Diffusion + Internals (SD-Turbo 512×512)**: `http://localhost:5173/diffusion.html`

```bash
pnpm test       # 29/29 unit & gradcheck tests (0 GPU buffer leaks)
pnpm typecheck  # strict TypeScript check
pnpm bench      # WebGPU micro & macro benchmark suite
```
