# Live monocular depth

Run `pnpm dev` and open [depth.html](http://localhost:5173/depth.html) in a WebGPU browser. The demo downloads [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) (Apache 2.0, 99.2 MB) and requests camera access automatically on localhost or HTTPS. If access is denied or unavailable, the sample remains visible. Use **Start Camera** to retry, or open an image or video. Add `?camera=0` to skip the automatic request. The app processes frames locally. Freeze pauses predictions while the camera stays on. Stop Camera releases the track and returns to the sample.

**How the model works.** The [Depth Anything V2 Small checkpoint](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/blob/main/config.json) contains a DINOv2 ViT-S/14 encoder and a DPT decoder. The encoder turns 14×14 pixel patches into features. The decoder combines features from blocks 3, 6, 9 and 12 at multiple scales to predict relative inverse depth for each pixel. Both run locally from the same checkpoint.

**Inferno** maps near surfaces to yellow and far surfaces to dark purple. Grayscale uses white for near. The RGB preview, depth and cloud use the same centered crop. Drag the cloud to orbit it, scroll to zoom, and adjust relief to exaggerate depth. PLY exports colored points in relative units. The virtual camera uses an approximate field of view. Single-frame depth cannot recover occluded surfaces, so gaps appear when orbiting. This is unsuitable for physical distance measurements.

## Measurements

Apple M3 Max, Chromium 159 on Metal. Chromium's simulated camera replayed the train sequence at 1280×720 and 30 fps. Browser processing time starts at frame submission in JavaScript and ends after GPU completion including the previews, temporal filter and cloud. Capture and display latency are excluded. FPS counts completed predictions.

| Mode | Network input | Frames | FPS | Median ms | p95 ms | Model buffers |
|---|---:|---:|---:|---:|---:|---:|
| Fast | 224×126 | 150 | 30.00 | 13.1 | 15.0 | 75.6 MiB |
| Balanced | 336×196 | 660 | 29.95 | 16.8 | 29.5 | 113.3 MiB |
| Quality | 448×252 | 150 | 30.03 | 24.1 | 25.0 | 160.7 MiB |

The longer Balanced run included a period of higher latency. Treat the tail results as individual observations. The model retained 348 active buffers throughout each run. A separate local WebM replay at 336×196 averaged 29.4 fps across 160 frames. Actual webcams, browsers and power modes vary.

### Optimization history

Warm Node/Dawn inference, 6 warmups and 30 measured iterations. Median completion time in milliseconds, excluding preprocessing and rendering.

| Change | Fast | Balanced | Quality |
|---|---:|---:|---:|
| Tiled FP16 weights, FP32 accumulation | 22.42 | 24.15 | 29.18 |
| Split-K for underoccupied linear projections | 12.53 | 16.71 | 24.29 |
| Also split the two deepest 384-channel decoder convolutions | 10.61 | 14.13 | 22.41 |

The two convolutions have 3,456 inputs per dot product but few output pixels. Materializing their small patch matrices enables the same split-K kernels as the transformer. The rest keep implicit convolution. Compare against PyTorch before changing packing, positional interpolation or precision. On the train fixture, final relative L2 errors were below 0.03% at all three sizes. These compare implementations, not physical depth accuracy.

The first camera scheduler skipped any callback arriving while busy. At Quality this yielded about 20 fps despite a median below 25 ms. Remembering one pending frame and sampling the latest video texture immediately on completion restored about 30 fps without an accumulating queue. For higher-rate sources, profile the transformer's attention and projections first. For memory-constrained devices, investigate reuse of decoder temporaries across nonoverlapping lifetimes.

## Reproduce

Use the same pinned weights as the UI. The Python environment is only needed to generate parity fixtures and the benchmark input.

```sh
mkdir -p .cache/models/depth
base=https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/resolve/5426e4f0f36572d16453bbda7a8389317b1bef99
for file in config.json model.safetensors; do
  curl -fsSL "$base/$file" -o ".cache/models/depth/$file"
done
uv venv --python 3.12 .cache/ref
uv pip install --python .cache/ref/bin/python torch torchvision transformers==4.57.3 safetensors numpy pillow
.cache/ref/bin/python scripts/depth_reference.py
pnpm vitest run tests/depth.test.ts
pnpm tsx benchmarks/depth.ts
```

The test checks patch embeddings, all 12 transformer blocks, four fusion levels and the final depth map. Without fixtures, the reference tests skip. The GPU timer samples each kernel separately and may undercount short operations. Use unprofiled completion times for totals.

With Chromium installed via `pnpm exec playwright install chromium`, run a camera replay without physical camera access. Change the mode to `fast` or `quality` to compare. For a quick smoke test replace `--camera-file .cache/train.y4m` with `--fake-camera`. The `?local=1` flag reads the checkpoint from the Vite development server.

```sh
ffmpeg -framerate 30 -i demo/public/datasets/train/img_%02d.jpg -vf scale=1280:720 -pix_fmt yuv420p -y .cache/train.y4m
pnpm tsx scripts/browser-verify.ts --page 'depth.html?local=1&camera=0' --viewport 1280x960 \
  --select '#mode=balanced' --camera-file .cache/train.y4m --click '#camera' \
  --wait-metrics '"source":"camera"' --wait-ms 750 --measure-frames 660 --timeout 60000

ffmpeg -framerate 30 -i demo/public/datasets/train/img_%02d.jpg -c:v libvpx-vp9 -crf 22 -b:v 0 -y .cache/train.webm
pnpm tsx scripts/browser-verify.ts --page 'depth.html?local=1&camera=0' --viewport 1280x960 \
  --select '#mode=balanced' --upload '#file:enabled=.cache/train.webm' --wait-metrics '"source":"video"' \
  --wait-ms 750 --measure-frames 160 --timeout 60000
```
