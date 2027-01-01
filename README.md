<p align="center">
  <img src="demo/public/logo.svg" alt="TensorScript v2" width="72" />
</p>

<h1 align="center">TensorScript v2</h1>

<p align="center"><strong>Faster than TensorScript v1 and TensorFlow.js</strong></p>

<p align="center">
  A lazy, fusing WebGPU tensor compiler, autograd engine, quantized MoE runtime, real-time depth estimator, and all-atom protein folding engine in pure TypeScript — zero runtime ML framework dependencies.<br/>
  <b><a href="https://xnought.github.io/tensorscript2/">3D Gaussian Splatting</a></b> ·
  <b><a href="https://xnought.github.io/tensorscript2/chat.html?model=granite">MoE Chat (Granite-3.1-1B)</a></b> ·
  <b><a href="https://xnought.github.io/tensorscript2/chat.html?model=olmoe">MoE Chat (OLMoE-1B-7B)</a></b> ·
  <b><a href="https://xnought.github.io/tensorscript2/depth.html">Webcam Depth</a></b> ·
  <b><a href="https://xnought.github.io/tensorscript2/fold.html">Protein Folding</a></b> ·
  <b><a href="https://xnought.github.io/tensorscript2/flight.html">Sky Pup RL</a></b>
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
    <td width="50%" align="center">
      <b><a href="https://xnought.github.io/tensorscript2/depth.html">Webcam Depth &amp; 3D Point Clouds (Depth Anything V2 Small)</a></b><br/>
      <sub>DINOv2 ViT-S/14 + DPT · 448×252 · <a href="benchmarks/depth.md">30 fps in M3 Max camera replay</a></sub><br/><br/>
      <a href="https://xnought.github.io/tensorscript2/depth.html"><img src="assets/depth-interface.gif" alt="TensorScript estimates relative depth from a train photo and rotates the resulting 3D point cloud" width="100%" /></a>
    </td>
    <td width="50%" align="center">
      <b><a href="https://xnought.github.io/tensorscript2/fold.html">Protein Folding &amp; Internals (SimpleFold-100M + ESM2-3B)</a></b><br/>
      <sub>26–151 ms per fold · 0.3–0.8 Å Cα RMSD vs crystal structures</sub><br/><br/>
      <a href="https://xnought.github.io/tensorscript2/fold.html"><img src="assets/fold-interface.gif" alt="Lysozyme folding in the WebGPU demo with live metrics, attention and distance maps" width="100%" /></a>
    </td>
  </tr>
</table>

[**Sky Pup · WebGPU reinforcement learning**](https://xnought.github.io/tensorscript2/flight.html) trains a small action transformer from scratch. Watch 64 groups of 16 pups train in parallel, inspect individual rewards, or [watch the verified agent fly solo](https://xnought.github.io/tensorscript2/flight.html?watch=best). [Compare DAPO and GRPO](benchmarks/flight.md).

[Profiles, quality checks, and reproduction commands for the other demos](benchmarks/live.md)

---

### What It Is

TensorScript v2 is an experiment in how far [TensorScript v1](https://github.com/xnought/tensorscript) can be pushed in the AI agents era — drawing directly on [tinygrad](https://github.com/tinygrad/tinygrad) (`UOp` IR, lazy fusion, `DEBUG` telemetry) and [JAX](https://github.com/jax-ml/jax) (functional `grad`, `jit`). It compiles lazy tensor graphs into fused, `vec4<f32>`-vectorized WGSL compute shaders with reverse-mode autograd, hardware `timestamp-query` profiling, and a zero-dependency streaming GGUF `Q4_0` MoE runtime — running identically in **Chrome/Safari WebGPU** and **Node.js (Dawn)**.

### Compiler optimization

The [depth model](src/depth/engine.ts) runs as plain TensorScript or with [specialized compiler paths](src/compiler/vision.ts). The [optimization glossary](.agents/skills/optimize-tensorscript/SKILL.md) covers autotuning and benchmark targets. The [profiler glossary](.agents/skills/profile-tensorscript/SKILL.md) links measured GPU time to generated WGSL and buffer reuse.

### References & Credits

- **Compiler & Autograd**: [TensorScript v1](https://github.com/xnought/tensorscript) · [tinygrad](https://github.com/tinygrad/tinygrad) · [JAX](https://github.com/jax-ml/jax)
- **Kernel optimization** — [tinygrad’s slopkernels](https://github.com/tinygrad/tinygrad/tree/6f861b6c84e4efbda7c87d00dd20330bb847c1a5/slopkernels) inspired our approach to keeping a runnable tensor reference alongside optimized kernels and testing both on challenging inputs.
- **3D Gaussian Splatting**: [3D Gaussian Splatting (Kerbl et al., 2023)](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) · [Tanks and Temples (`train` dataset)](https://www.tanksandtemples.org/)
- **MoE Models & Quantization**: [IBM Granite-3.1-1B-A400M-Instruct](https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-instruct) ([bartowski GGUF](https://huggingface.co/bartowski/granite-3.1-1b-a400m-instruct-GGUF)) · [AllenAI OLMoE-1B-7B-0125-Instruct](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct-GGUF) · [GGUF / llama.cpp](https://github.com/ggml-org/llama.cpp)
- **Live Diffusion**: [Stability AI SD-Turbo](https://huggingface.co/stabilityai/sd-turbo) · [TAESD (madebyollin)](https://huggingface.co/madebyollin/taesd)
- **Protein Folding**: [SimpleFold (Wang et al., 2025)](https://arxiv.org/abs/2509.18480) ([apple/ml-simplefold](https://github.com/apple/ml-simplefold), weights under the Apple Machine Learning Research Model License: research use only) · [ESM-2 (Lin et al., 2023)](https://github.com/facebookresearch/esm) · [Boltz](https://github.com/jwohlwend/boltz) featurizer / CCD conformers · experimental structures from the [RCSB PDB](https://www.rcsb.org/)

---

### End-to-End WebGPU Speeds

Measured on Apple Silicon (live Chromium WebGPU, hardware `timestamp-query`):

| Workload | Config | Speed | GPU Time | VRAM |
|---|---|---:|---:|---:|
| **3D Gaussian Splatting** (`train`) | 32,768 splats · 32 views · 512×284 | **111.0 steps/s** | **5.3 ms / step** | ~120 MB |
| **Granite-3.1-1B-A400M** (MoE `Q4_0`) | 24L · 32 experts Top-8 (400M active) | **318.4 tok/s** | **2.66 ms / tok** | 0.75 GiB |
| **OLMoE-1B-7B-0125** (MoE `Q4_0`) | 16L · 64 experts Top-8 (1.3B active) | **172.6 tok/s** | **5.22 ms / tok** | 3.70 GiB |
| **SD-Turbo Diffusion** (`512×512`) | OpenCLIP ViT-H + 865M UNet FP16 + TAESD | **574 ms / img** (1-step) | **466 ms UNet** | 2.34 GiB |
| **SimpleFold-100M** (ubiquitin, 76 res / 601 atoms) | 8-step capped-gain sampler · FP16 | **58 ms / fold** | **7.3 ms / step** | 0.18 GiB |
| **SimpleFold-100M** (adenylate kinase, 214 res / 1,656 atoms) | 8-step capped-gain sampler · FP16 | **151 ms / fold** | **18.9 ms / step** | 0.18 GiB |
| **ESM2-3B** (protein language model, 36L · dim 2560) | 78 tokens · FP16 · Node (Dawn) | **168 ms / sequence** | **2.6 TF/s** | 5.28 GiB |
| **Tiled `vec4` Matmul** (`1024 × 1024`) | `64×128×16` · `8×8` register upcast | **2.98 TF/s** | **0.72 ms** | — |
| **Fused Elementwise JIT** (`Q2`) | 4M elements · 4 fused ops | **320 GB/s** | — | — |

---

### Protein Folding (SimpleFold + ESM2)

[The live Fold demo](https://xnought.github.io/tensorscript2/fold.html) folds a protein sequence into all-atom 3D coordinates entirely on the local GPU: [ESM2-3B](https://github.com/facebookresearch/esm) embeds the sequence, then [SimpleFold-100M](https://github.com/apple/ml-simplefold) (a flow-matching transformer with no MSA, pair representation, or triangle attention) integrates Gaussian noise into a structure. The page shows the noise → fold trajectory in 3D with **attention arcs** (the trunk's strongest long-range attention pairs drawn between the residues they connect: most are already the final contacts while the coordinates are still noise), residue–residue attention next to the Cα distance map, per-residue deviation from the experimental structure, and the compiled kernels.

**Verified against the reference implementation** ([`tests/fold_reference.test.ts`](tests/fold_reference.test.ts)): every intermediate activation of a forward pass matches PyTorch to ~1e-5 relative RMS, a 200-step trajectory with identical noise lands 0.000 Å from PyTorch's, and the WebGPU ESM2-3B matches `fair-esm` hidden states.

**Accuracy against experimental structures** (WebGPU end to end, 3 seeds, [`benchmarks/fold_quality.ts`](benchmarks/fold_quality.ts)). These are well-known proteins that are almost certainly in the training set, so read this as a correctness check of the port, not a benchmark of the model:

| Protein (PDB) | Residues | TM-score | Cα RMSD | 8-step fold* |
|---|---:|---:|---:|---:|
| Trp-cage (1L2Y) | 20 | 0.66 | 0.39 Å | 26 ms |
| Protein G B1 (1PGA) | 56 | 0.979 | 0.36 Å | 46 ms |
| Ubiquitin (1UBQ) | 76 | 0.962 | 0.77 Å | 58 ms |
| Lysozyme (1AKI) | 129 | 0.992 | 0.37 Å | 91 ms |
| Myoglobin (1MBN) | 153 | 0.985 | 0.64 Å | 115 ms |
| Adenylate kinase, closed (1AKE) | 214 | 0.984 | 0.73 Å | 151 ms |

\* 8 × the measured warm ms/step in Chromium (per-step submit and readback included).

What made it fast (each measured before and after, see [`benchmarks/fold_profile.ts`](benchmarks/fold_profile.ts)):

- **Capped-gain sampler**: the reference Euler–Maruyama sampler needs ~100+ log-spaced steps because its first step has `w·dt > 2` and overshoots; capping `w·dt ≤ 1` gives the same accuracy in **8 steps instead of 500**.
- **Split-K GEMM**: the residue trunk's GEMMs are short and deep (76 × 2048 × 768 launches 12 workgroups), so the GPU idled while each workgroup walked K. Slicing K across the dispatch z-axis took those from ~600 to ~1,600–2,900 GFLOP/s (**12.3 → 7.8 ms/step** on ubiquitin; ESM2 on short sequences 2× faster).
- **Weights stored in consumption order**: the GEMM used to gather each 128-column × 16-k weight tile from 128 separate rows into workgroup memory. Weights are now pre-arranged so every thread reads its 8 columns for one k as a single 16-byte vector straight from the buffer: sequential, coalesced, no shared-memory weight tile. Bit-identical results, 1.05–1.3× per step in Node (Trp-cage 3.9 → 3.0 ms, adenylate kinase 20.1 → 17.1 ms), and 1.1–1.5× for ESM2 embedding; the GEMMs now run at ~90% of this kernel's ~3.1 TFLOP/s peak.
- **Runtime row counts**: sequence length is read from a buffer instead of being baked into WGSL, so editing a sequence recompiles nothing (**815 → 75 ms** for a length change in Chromium).
- **Hoisted conditioning**: every block's adaLN modulation is precomputed for the whole schedule and indexed by a GPU step counter; per-sequence feature and ESM projections are computed once.

Nothing is converted or re-hosted: the page streams the checkpoints exactly as published (`simplefold_100M.ckpt`, 387 MB, and fair-esm's `esm2_t36_3B_UR50D.pt`, 5.7 GB) with HTTP range requests, using a small reader for PyTorch's zip + pickle format ([`src/runtime/torchCheckpoint.ts`](src/runtime/torchCheckpoint.ts)). Apple's and Meta's own CDNs do not allow cross-origin requests, so the browser fetches the same files from a [Hugging Face mirror](https://huggingface.co/OneScience-Group/SimpleFold/tree/main/weight); a local copy in `.cache/models/simplefold/` is used instead when present, and `?weights=<base url>` points it anywhere else. SimpleFold's weights are under a research-use licence.

```bash
pnpm dev                             # http://localhost:5173/fold.html
```

The PyTorch oracle behind the parity tests is set up from the header of [`scripts/simplefold_reference.py`](scripts/simplefold_reference.py).

Both models load on boot, so every sequence (presets included) is embedded and folded live; `?esm=0` skips the 5.3 GiB language model and folds the presets from precomputed embeddings. Not included: the pLDDT confidence head (it needs the 1.6B model) and multi-chain inputs.

---

### WebGPU benchmarks

**[TensorFlow.js](https://github.com/tensorflow/tfjs) vs. the best TensorScript v2 program found for each workload.** An LLM optimized the programs offline, testing BEAM autotuning on the target GPU. We then ran a fresh comparison with one fixed TensorScript configuration per row.

On the M3 Max, v2 was faster in [all six earlier v1 comparisons](https://github.com/xnought/tensorscript2/blob/4f5901a8c1c795f6533dfc7aa5bee68b31a981db/benchmarks/compare/m3-max.json) and nine of ten TF.js comparisons, including all four transformer blocks. The MLP was within 1%.

Warm latency in **milliseconds**, shown as median ± median absolute deviation across 120 runs on an Apple M3 Max in Chromium 159. Lower is faster. Speedup divides the TF.js median by the v2 median. **Click a TensorScript time to inspect its compiled WGSL and GPU profile.**

#### Operations and MLP

| Workload | [TF.js](https://github.com/tensorflow/tfjs) (ms) | Best TensorScript v2 (ms) | Speedup |
|---|---:|---:|---:|
| Elementwise chain · 1M, 4 ops | 0.515 ± 0.055 | **[0.380 ± 0.045](https://xnought.github.io/tensorscript2/kernels.html?workload=chain)** | 1.36× |
| Matmul · 512² | 0.425 ± 0.025 | **[0.375 ± 0.023](https://xnought.github.io/tensorscript2/kernels.html?workload=mm512)** | 1.13× |
| Matmul · 1024² | 1.070 ± 0.053 | **[0.905 ± 0.035](https://xnought.github.io/tensorscript2/kernels.html?workload=mm1024)** | 1.18× |
| Row sum · 1024×1024 | 0.295 ± 0.015 | **[0.270 ± 0.015](https://xnought.github.io/tensorscript2/kernels.html?workload=sum)** | 1.09× |
| Softmax · 1024×512 | 0.300 ± 0.020 | **[0.275 ± 0.025](https://xnought.github.io/tensorscript2/kernels.html?workload=softmax)** | 1.09× |
| ReLU MLP · 256×512→512→256 | **0.460 ± 0.045** | [0.463 ± 0.048](https://xnought.github.io/tensorscript2/kernels.html?workload=mlp) | 0.99× |

#### Transformer blocks

| Workload | [TF.js](https://github.com/tensorflow/tfjs) (ms) | Best TensorScript v2 (ms) | Speedup |
|---|---:|---:|---:|
| Residual + LayerNorm · 1024×512 | 0.588 ± 0.053 | **[0.330 ± 0.025](https://xnought.github.io/tensorscript2/kernels.html?workload=residualNorm)** | 1.78× |
| Attention · 8 heads × 256 tokens × 64 | 0.585 ± 0.055 | **[0.373 ± 0.023](https://xnought.github.io/tensorscript2/kernels.html?workload=attention)** | 1.57× |
| Pre-norm FFN + residual · 512→2048→512 | 1.000 ± 0.080 | **[0.765 ± 0.050](https://xnought.github.io/tensorscript2/kernels.html?workload=ffn)** | 1.31× |
| Full encoder block · 256 tokens, width 512 | 1.328 ± 0.078 | **[1.240 ± 0.063](https://xnought.github.io/tensorscript2/kernels.html?workload=encoder)** | 1.07× |

Both sides used identical FP32 inputs on the same WebGPU device, with 120 samples per cell and full output checks against a float64 reference. TF.js 4.22 runs eagerly and v2 replays a compiled program. Timings include submission through GPU completion and exclude setup, tuning and readback.

[Method and reproduction](benchmarks/compare/README.md) · [Agent settings](benchmarks/compare/agent.ts) · [Raw samples and GPU profiles](benchmarks/compare/m3-max.json)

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
- **Protein Folding + Internals (SimpleFold-100M)**: `http://localhost:5173/fold.html`
- **[Live webcam depth and 3D point clouds](https://xnought.github.io/tensorscript2/depth.html)** with Depth Anything V2 Small (DINOv2 ViT-S/14 + DPT) at `http://localhost:5173/depth.html` · [Benchmarks](benchmarks/depth.md)

```bash
pnpm test       # unit, gradcheck & reference-parity tests (0 GPU buffer leaks)
pnpm typecheck  # strict TypeScript check
pnpm bench      # WebGPU micro & macro benchmark suite
```
