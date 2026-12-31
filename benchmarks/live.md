# Live demo profiles

Chromium 159, WebGPU on Apple M3 Max, 1520×1000 viewport. These measurements compare the [previous code](https://github.com/xnought/tensorscript2/tree/4b07783) with this optimization pass. Chromium loaded the same checkpoints from the local Vite server. Model downloads are excluded. The live UI and its regular profiling cadence stayed enabled. GPU stage timings help explain the wall times and can include timestamp instrumentation overhead.

| Workload | Before | After | Quality check |
|---|---:|---:|---|
| Gaussian splatting, 602 training steps with rendering | 103.5 steps/s | 133.6 steps/s | 19.9 dB at step 701 in both captures |
| Granite, 92 prompt tokens + 64 generated | 539 ms | 441 ms | Identical replies |
| OLMoE, 66 prompt tokens + 64 generated | 661 ms | 551 ms | Identical replies |
| Quality depth, 210 camera frames | 25.1 ms/frame | 23.8 ms/frame | 297 buffers, 29.55 → 30.00 completed fps |
| Fold, default preset, 50 steps | 415 ms | 414 ms | Same final metrics and 51 frames |

These are measurements of a single machine. The Fold difference is within noise. Camera performance is capped by 30 fps input. Timing differences between independent sessions also reflect system load.

## Gaussian splatting

The default train scene uses 32 photos and 32,768 Gaussians. Measure elapsed browser time between rendered steps 99 and 701 with orbit off, including the training and render loop. Median sampled GPU times for project, forward rasterization, backward rasterization and Adam were 0.15 / 1.41 / 4.50 / 0.60 ms before and 0.15 / 1.44 / 2.51 / 0.62 ms after.

The [backward rasterizer](../src/compiler/splatRaster.ts) spent most of its time reducing nine gradient channels across each tile. Subgroup sums let one lane commit nonzero partials without the shared-memory tree. Devices without subgroups retain that tree. A second subgroup run measured 136.6 steps/s and 19.8 dB. Parallel floating-point accumulation can change training trajectories. Both paths passed the [finite-difference checks](../tests/splat_raster.test.ts) for MSE and smooth L1 + MSE. The browser held 65 active buffers.

BEAM only tunes the JIT projection and update portions of this workload. Enabling it during initialization measured 103.0 steps/s before and 137.7 after. The small difference relative to the other subgroup runs did not justify the added startup time.

## MoE chat

Clear the conversation before each request. Use one warmup, then six measured requests with a 64-token cap. The prompt was identical for both tokenizers.

> Explain how a rainbow forms to someone who has never studied science. Describe the role of sunlight, water droplets, and the observer. Include a simple experiment to try at home and use a numbered list of at least ten steps.

| Model | Median prefill | Median decode | Median sampled MoE stage per decoded token |
|---|---:|---:|---:|
| Granite | 281 → 182 ms | 250 → 252 tokens/s | 1.60 → 1.67 ms |
| OLMoE | 315.5 → 221 ms | 188 → 193 tokens/s | 2.50 → 2.52 ms |

The change targets prompt processing. Each earlier prompt token only needs to populate the KV cache. [Prefill](../src/llm/engine.ts) now stops at the last layer's cache write, with no logits or CPU token readback until the final prompt token. Decode uses the existing quantized kernels. The [GGUF tests](../tests/llm_prefill.test.ts) compare exact next-token IDs with sequential evaluation, including a 12-token continuation and an input crossing the 32-token queue boundary. These tests require the two GGUF files under `.cache/models/`. The model URLs and filenames are in [chat.ts](../demo/chat.ts).

## Webcam depth

The [depth benchmark](depth.md#reproduce) checks all predicted pixels on the train image against PyTorch, with a separate GPU timestamp profile. Median Quality inference decreased from 22.48 to 21.56 ms. The twelve attention dispatches took 4.09 → 3.42 ms combined. The [subgroup kernel](../src/diffusion/kernels.ts) now handles four keys per softmax update on long unmasked sequences. The [tail test](../tests/diffusion.test.ts) exercises 513 keys. Relative L2 error stayed below 0.014%. Camera replay p95 was 26.9 → 24.5 ms.

BEAM measured 21.99 ms in the original model benchmark but raised preparation time from 434 to 1,019 ms. Its camera replay measured 29.03 fps. Alternative projection tiles and split counts measured 27–34 ms in exploratory runs. The demo keeps its existing default settings.

## Fold and shader inspectors

The full loader streamed both models locally. Five warm repeats of the default ubiquitin preset after the initial run gave median GPU step times of 6.54 → 6.43 ms and matrix multiply times of 5.54 → 5.46 ms. Fold uses its existing specialized dispatch plan. The changes affect playback and the inspector. The opening animation and manual replays reached frame 50 once and held the result, including after switching presets. The optional PyTorch Fold reference dump was absent, so these checks cover the demo and repeatability, not independent model parity.

Run the checks from the repo root with Playwright Chromium installed and the relevant model caches present. Use the [depth fixtures](depth.md#reproduce) for camera replay.

```sh
pnpm test
pnpm verify:browser --check-wgsl --viewport 1520x1000
pnpm verify:browser --page 'chat.html?model=granite' --check-wgsl --timeout 90000
pnpm verify:browser --page 'chat.html?model=olmoe' --check-wgsl --timeout 90000
pnpm verify:browser --page 'depth.html?local=1' --camera-file .cache/train.y4m --wait-metrics '"source":"camera"' --wait-ms 750 --measure-frames 210 --timeout 60000 --viewport 1520x1000
pnpm verify:browser --page fold.html --check-playback --check-wgsl --viewport 1520x1000 --timeout 90000
```

The WGSL check reads computed token colors and switches the selected kernel. The retained Diffusion page also passed an inspector check. Its generation speed was outside the live gallery comparison.
