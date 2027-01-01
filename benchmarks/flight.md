# Sky Pup training

[Play in WebGPU](https://xnought.github.io/tensorscript2/flight.html) · [Simulation](../src/flight/game.ts) · [Policy and loss](../src/flight/model.ts) · [Benchmark](flight.ts)

The policy is a small **action transformer trained from scratch**. Its four input tokens encode relative height, vertical speed, time to the next gate and an action query. Its two outputs are FLAP and GLIDE. The action query is constant, so the model learns attention scores directly for each of four heads. A residual feed-forward block and binary output head complete the model. There are no pretrained weights or text-generation components.

## Watch the best policy

Select **Watch Best** in [Sky Pup](https://xnought.github.io/tensorscript2/flight.html) to see the strongest verified agent saved in this browser. Before verification, the button follows the policy with the highest average Standard placement score so far. Training continues during playback. The checkpoint stores the 1,512 action probabilities needed for greedy play. Reloading rechecks those probabilities. Training weights and Adam state stay in memory only.

[The verifier](../src/flight/champion.ts) starts at the initial height and velocity. For each reachable pair at a gate boundary it tries all 141 legal next gate centers with the same physics and greedy action rule as the demo. A collision rejects the policy. Each new exit pair goes back into the queue. When the queue empties, every possible next gate leads to another safe state. This covers arbitrary sequences at the tested gap and wider, because the agent never reads gap width. The guarantee is specific to this simulator and its fixed gate spacing. It excludes narrower gaps, stochastic training flights and the increasingly difficult race.

On an M3 Max in Chromium, the default 5.27M policy first passed at batch 35. It also passed at 82 pixels, covering 26,085 distinct transitions. The saved policy completed a separate 10,000-gate run. Standard uses 84 pixels. The training and evaluation gap shown on the dashboard may already be narrower. Results can vary with device arithmetic.

## Parallel browser training

Four Web Workers sample 16 groups each against the same frozen policy. Each group contains 16 flights, giving 1,024 initial flights per update. DAPO can try up to 64 groups per worker to replace ties. The combined loss weights each worker by its retained action count for DAPO and equally for GRPO. Workers send signed loss accumulators and course seeds. Each tile reconstructs its exact group, plays it at high speed, then switches to the latest batch. Tiles can show different batches. Training never waits for playback.

MAX runs as fast as simulation and WebGPU allow. Flights per second counts every attempt, including replacement groups. Batches per second counts sampling rounds, including all-tied rounds that skip Adam. Click a tile to inspect the actual policy and course from that batch. The opening zooms in on one untrained group that fails the first gate. These batch-zero flights never enter the optimizer. Training begins as the view pulls back to all 64 groups. Reduced motion skips the opening. PTS shows gates cleared so far by the leading pup in that replay. R shows the final mean reward for the group.

## Compare training methods

Run from the repository root on WebGPU. Add `--tiny` for 19,712 parameters or `--hard` for a 76-pixel gap.

```sh
pnpm exec tsx benchmarks/flight.ts
pnpm exec tsx benchmarks/flight.ts --hard
pnpm exec tsx benchmarks/flight.ts --tiny
```

One seeded run on an Apple M3 Max, Node.js and Dawn. Both policies start from the same 5,268,160 parameters (seed 42), use the same initial eight course seeds per batch and run for 100 batches on **Standard** (84 pixels, five gates). This fixed eight-group CLI benchmark preserves the original workload for compiler comparisons. The live browser uses 64 groups and defaults to Progressive.

| Metric | GRPO | DAPO |
| --- | ---: | ---: |
| Groups with varied rewards, up to 800 | 584 | 780 |
| Total groups sampled | 800 | 1,198 |
| Batches with no optimizer step | 5 | 0 |
| First batch clearing all 100 gates on all 16 evaluation courses | 45 | 39 |
| Median warm training time per nonempty batch | 18.6 ms | 19.1 ms |
| Total training time for 100 batches | 1.98 s | 2.08 s |
| Peak active GPU buffers | 138.4 MiB | 138.4 MiB |

DAPO collected more useful groups at the expense of extra simulation. This comparison changes sampling, clipping and loss weighting together. The contribution of each change is unknown. Results depend on the device and seed.

Each timed batch includes simulation, gradient computation, two Adam steps and an updated policy readback. All-tied batches skip optimization. The median excludes the first five batches. Totals include those batches and the single profiled gradient pass in batch five. Initialization, initial prediction, evaluation, UI and playback are excluded. The harness runs GRPO first and reuses the device and pipeline cache. Peak bytes count active TensorScript buffers, excluding pooled storage and driver allocations. The benchmark checks for zero active buffers after disposal.

## Group rewards

In the eight-group benchmark, each course starts 16 independent flights from the same state. A safe tick earns 0.01, clearing a gate adds 1 and crashing costs 1. Completing the final gate ends the sample successfully. A flight's advantage is its reward minus the group mean, divided by the population standard deviation. A pup can earn a negative reward and still beat its group.

- **GRPO** averages over actions within each flight, then over all 128 flights. The importance ratio clips at 0.8 and 1.2.
- **[DAPO](https://arxiv.org/html/2503.14476v1)** averages over actions in the retained groups and clips at 0.8 and 1.28. It resamples tied groups with the same frozen policy until eight groups have reward variation or 32 have been tried. Partial batches train on the available groups. A successful flight has no length penalty.
- Both methods use a frozen sampling policy for two gradient steps, no critic and no KL penalty. The Adam learning rate is 0.000045 for the large model and 0.002 for the small one.

The browser chart reports the initial 64 groups before filtering. All 64 shows useful groups first. The group menu also lists rejected ties. The last 100 batches can be replayed from their policy tables, seeds and course settings. Playback speed and training throughput are independent.

Progressive starts at five gates and 84 pixels. Three consecutive qualifying checks on separate placement courses move the difficulty up one level. The mean gate threshold starts at 30 and decreases by eight per level to a minimum of 10. Each level narrows gaps by four pixels down to 48 and adds three gates up to 20. Progressive waits at 76 pixels until Standard is verified, then keeps advancing automatically. Evaluation uses greedy actions on 16 separate fixed courses, capped at 100 gates. Racing continues until the human crashes, narrowing the gap every five gates to a minimum of 48 pixels.

## GPU profile

TensorScript scores all 1,512 discrete observations in one forward pass. CPU simulations share this table. The loss combines repeated states by action and advantage sign so the clipped objective remains exact. The trainer packs nonzero states into 768 or 1,024 rows and falls back to the full table when necessary. JIT reuses storage after the last consumer, and this demo opts into 256-byte allocation buckets for large buffers.

The initial dense GRPO path used about 41 ms per warm batch and 275 MiB of peak active buffers. BEAM reduced warm time to about 37 ms but took about 10 seconds to start. Packing, lifetime reuse and compact allocation brought warm time to about 26 ms with default compilation. The final optimization projects the output head through the second matrix once per policy pass. This avoids projecting each hidden row back to model width before taking the dot product. The eight-group GRPO median fell to 18.6 ms. Tests check the probabilities and gradients of all five weights against the original expression. Open **Compiled kernels / WGSL** for the generated shaders and GPU timestamps when supported. All policy, gradient and optimizer kernels come from TensorScript.
