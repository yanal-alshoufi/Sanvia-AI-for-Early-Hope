# Stage 2B | Runtime and capacity planning

## Storage

A single pre-augmentation grayscale tensor occupies 384 × 384 × 4 bytes, or 0.5625 MiB. Count approved paths after eligibility and split checks. No test cache, global image scan or Drive image staging is needed in a training invocation.

| Component | ConvNeXt-Tiny plan | Basis |
|---|---:|---|
| Development cache | 8.665 GiB | 15,774 reviewed images |
| External cache | ≤4.788 GiB | Conservative bound using all 8,715 source inventory records. Only eligible train and validation images are cached |
| One source state | ≈330 MiB | FP32 parameters plus two moments and a head allowance |
| One target state | ≈437 MiB | Classifier, AdamW moments and embedded best classifier |
| Four-arm reserve | ≈20.82 GiB | Retained stage ends, rotating states, exports, temporary writes, 12% margin and 2 GiB headroom |
| Four-arm local plan | ≤34.28 GiB under these assumptions | Both caches plus reserve. Leave additional room for package installation and system use |
| One-arm reserve | ≈8.61 GiB | Conservative allowance using sequential retention |
| Approved private mirror | Plan the reserve separately | No image cache. Check quota and account for existing saved runs |

These are planning estimates. A frozen phase has fewer moments. History, projection, buffers and serialization overhead vary. STORAGE recomputes image counts, architecture sizes and free bytes. An insufficient cache allowance selects direct verified streaming. Insufficient state space stops before a fit. Drive quota readings can lag. Rotation limits **retained** bytes. Synchronous verified copies can still transfer tens of GiB over the course of a run. The duration is recorded per commit. Check actual receipts and measure private backup cost in the pilot.

## Measurement procedure

1. Run CHECK and AUDIT separately from the timed trial. Start BENCHMARK on each available accelerator. Record the GPU model, build, concurrent workload and current units per hour. Hold the private release and batch fixed.
2. Measure cold preparation separately. Source worker seconds distinguish reading plus hashing, decoding, and resizing plus local writes. They overlap. The target reports build time and matched input-probe times. Both caches use positional reads from contiguous temporary files, FP32 tensor digests and sampled parity checks. Source transforms use original draw seeds. Training augmentation is applied after the read. Reusing the same cache across methods amortizes initialization. Closing the invocation releases temporary storage.
3. Source loader candidates are 0, 2, 4, 6 and 8 workers subject to available CPUs, RAM and shared memory across three simultaneous source streams. Test pinning on CUDA, persistent workers, prefetch 1 and 2 where supported and nonblocking transfers. Verify sampled values, masks, identity order, labels and RNG before selecting by forward-plus-loader throughput. Hashing overhead is excluded from timed intervals. Target training retains the historical serial RNG path. Different worker assignments could change its noise sequence.
4. The compute probe uses random weights, synthetic paired input, two microbatches of eight and an isolated scalar loss. A warm-up update precedes two measured steps. Synchronized transfer, forward, backward, clipping/optimizer and validation timings isolate components. They need not add up to the throughput of an overlapped real fit. The full target epoch estimate assumes an unfrozen encoder and typical full batches. It excludes input waits, evaluation scoring, saving and early stopping. The pilot records real source times only after approval.
5. The v2 primary policy uses FP16 AMP, with TF32 disabled. FP32 remains available in an independent comparison group. BENCHMARK can test FP16 with gradient scaling, BF16 and TF32 on supported hardware, channels-last conversion, fused AdamW and optional compilation. Compare probe logits, failures and cost separately. Default torchvision attention and kernel dispatch are retained. Kernel availability is not evidence that Swin used a particular fused kernel. A change of arithmetic for a future experiment needs a new matched reference group and fresh approval. Performance probes cannot change the configured precision or enable compilation for a fit.
6. Inspect actual load, update, validation, checkpoint and backup durations. B3 reuses both existing views, with zero extra image forwards. Its recorded auxiliary seconds cover projection, masking, objective and feature-gradient probing. Compare complete A2 and B3 wall times too. A cheap diagnostic is no substitute for measured total cost.

## Hardware choice

| Runtime | Use and decision rule |
|---|---|
| CPU | Evidence checks, storage planning and analysis when package builds match. Useful for local cache probes |
| T4 | Measure whether the fixed batch fits and whether input wait dominates before upgrading |
| L4 | Compare measured seconds and purchased units for the same pilot on a fresh runtime |
| A100 | Use if lower time or better headroom justifies the observed price. Keep effective batch 16 |

For elapsed seconds t and current rate r, cost is rt/3600. Compare only matching runs. Include the setup and write overhead if billed. An A100 cannot remove Drive latency. The development environment has no GPU. A user-supplied Colab diagnostic on a Tesla T4 with Torch 2.14.1+cu130 measured 11.01 FP32 versus 70.37 FP16 training projections/s. The maximum absolute logit difference was 0.005469. Those numbers come from two measured updates on random input. They describe compute throughput and numerical differences only. Their ratio cannot predict full training speed or validation quality.

At 1.32 units/hour the T4 probe projects 179.61 s of training and 13.22 s of validation compute per fully unfrozen epoch. Five 24-epoch target fits including a fresh A0 would take about 6.43 hours or 8.48 units under that simplifying assumption. Exclude source fits, loading, testing, backup and preparation from this estimate. In that session the two caches took 39.76 minutes combined. A0 builds only the target cache. Separate commands recreate temporary caches. Recheck free space as each additional retained fit consumes storage.

## Local evidence

A CPU-only synthetic cache probe generated 48 random 1024 × 512 unsigned 16-bit grayscale PNGs, then applied the registered source preprocessing to 384 pixels. Building the three-thread store took 2.503 s. For three local passes the median was 0.850 s for verification, decoding and preprocessing, versus 0.050 s for verified buffer reads. All three passes matched exactly. Other tests shared the host. This is a component measurement on random pixels with local files. It cannot predict a Colab speedup.

The random-weight ConvNeXt-Tiny FP32 probe also ran on the shared CPU with one Torch thread, 384 × 384 input and age enabled. After a warm-up it measured two updates with 64 image projections in total. Training throughput was 0.561 projections/s or 1.052 updates/min. Across those two steps forward computation took 46.27 s, backward 67.12 s and clipping plus optimizer 0.69 s. Two extra inference batches took 12.05 s. Peak process RAM was about 6,417 MiB. These timings exclude real loading and clinical losses. Use the Colab probe to measure each GPU independently.
