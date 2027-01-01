# Sky Pup training

[Play in WebGPU](https://xnought.github.io/tensorscript2/flight.html) · [Simulation](../src/flight/game.ts) · [Policy and loss](../src/flight/model.ts) · [Benchmark](flight.ts)

The policy is a small **action transformer trained from scratch**. Its four input tokens encode relative height, vertical speed, time to the next gate and an action query. Its two outputs are FLAP and GLIDE. The action query is constant, so the model learns attention scores directly for each of four heads. A residual feed-forward block and binary output head complete the model. There are no pretrained weights or text-generation components.

## Compare training methods

Run from the repository root on WebGPU. Add `--tiny` for 19,712 parameters or `--hard` for a 76-pixel gap.

```sh
pnpm exec tsx benchmarks/flight.ts
pnpm exec tsx benchmarks/flight.ts --hard
pnpm exec tsx benchmarks/flight.ts --tiny
```

One seeded run on an Apple M3 Max, Node.js and Dawn. Both policies start from the same 5,268,160 parameters (seed 42), use the same initial eight course seeds per batch and run for 100 batches on **Standard** (84 pixels, five gates). The browser defaults to Progressive. Set Course to Standard to compare with this run.

| Metric | GRPO | DAPO |
| --- | ---: | ---: |
| Groups with varied rewards, up to 800 | 584 | 780 |
| Total groups sampled | 800 | 1,198 |
| Batches with no optimizer step | 5 | 0 |
| First batch clearing all 100 gates on all 16 evaluation courses | 45 | 39 |
| Median warm training time per nonempty batch | 26.2 ms | 26.5 ms |
| Total training time for 100 batches | 2.56 s | 2.68 s |
| Peak active GPU buffers | 139.9 MiB | 139.9 MiB |

DAPO collected more useful groups at the expense of extra simulation. This comparison changes sampling, clipping and loss weighting together. The contribution of each change is unknown. Results depend on the device and seed. Hard remained challenging, with mean scores of 18.8 for GRPO and 19.5 for DAPO at batch 100 in a separate run.

Each timed batch includes simulation, gradient computation, two Adam steps and an updated policy readback. All-tied batches skip optimization. The median excludes the first five batches. Totals include those batches and the single profiled gradient pass in batch five. Initialization, initial prediction, evaluation, UI and playback are excluded. The harness runs GRPO first and reuses the device and pipeline cache. Peak bytes count active TensorScript buffers, excluding pooled storage and driver allocations. The benchmark checks for zero active buffers after disposal.

## Group rewards

Each course starts 16 independent flights from the same state. A safe tick earns 0.01, clearing a gate adds 1 and crashing costs 1. Completing the final gate ends the sample successfully. A flight's advantage is its reward minus the group mean, divided by the population standard deviation. A pup can earn a negative reward and still beat its group.

- **GRPO** averages over actions within each flight, then over all 128 flights. The importance ratio clips at 0.8 and 1.2.
- **[DAPO](https://arxiv.org/html/2503.14476v1)** averages over actions in the retained groups and clips at 0.8 and 1.28. It resamples tied groups with the same frozen policy until eight groups have reward variation or 32 have been tried. Partial batches train on the available groups. A successful flight has no length penalty.
- Both methods use a frozen sampling policy for two gradient steps, no critic and no KL penalty. The Adam learning rate is 0.000045 for the large model and 0.002 for the small one.

The chart always reports the first eight groups before filtering. All 8 shows the useful groups first. The group menu also lists rejected ties. The last 100 batches can be replayed from their policy tables, seeds and course settings. Playback speed and training throughput are independent.

Progressive starts at five gates and 84 pixels. Three consecutive qualifying checks on separate placement courses move the difficulty up one level. The mean gate threshold starts at 30 and decreases by eight per level to a minimum of 10. Each level narrows gaps by four pixels down to 48 and adds three gates up to 20. Training continues until paused. Evaluation uses greedy actions on 16 separate fixed courses, capped at 100 gates. Racing continues until the human crashes, narrowing the gap every five gates to a minimum of 48 pixels.

## GPU profile

TensorScript scores all 1,512 discrete observations in one forward pass. CPU simulations share this table. The loss combines repeated states by action and advantage sign so the clipped objective remains exact. The trainer packs nonzero states into 768 rows and falls back to the full table when necessary. JIT reuses storage after the last consumer, and this demo opts into 256-byte allocation buckets for large buffers.

The initial dense GRPO path used about 41 ms per warm batch and 275 MiB of peak active buffers. BEAM reduced warm time to about 37 ms but took about 10 seconds to start. Packing, lifetime reuse and compact allocation brought warm time to about 26 ms with default compilation. The largest costs are the two wide feed-forward matrix products and their gradients. Open **Compiled kernels / WGSL** for the generated shaders and GPU timestamps when supported. All policy, gradient and optimizer kernels come from TensorScript.
