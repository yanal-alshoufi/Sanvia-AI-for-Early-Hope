# Compute and storage protocol

## Start with a measurement

Use CPU for CHECK and a T4 for a first 384 P0 BENCHMARK if available. This is a starting recommendation. No Stage 3 Colab GPU rate or throughput was measured during development. Run the same benchmark on A100 if the projected duration or memory warrants it. Compare equal effective batch, preprocessing, architecture, precision policy and phase. Default auto chooses BF16 where supported, FP16 with dynamic scaling otherwise, FP32 on CPU. Swin runs its encoder in FP32 for shifted-window stability. Set an explicit precision to isolate hardware effects. The notebook reports the faster measurement when rates are missing and the lower forecast units when all rates are supplied.

A full fit probes its deepest intended unfreezing phase with disposable training windows. The benchmark restores initial weights and random state before fitting. Up to two warm-up windows precede roughly 30 physical training batches and a separate validation sample. It times input wait, synchronized forward/backward/clipping/optimizer work, and validation inference with the loader. Peak memory is allocated PyTorch memory. Runtime, device, available memory, free local disk, estimated cache size and changes to batch settings are recorded in benchmarks. Phase transitions and optimizer rates also appear in history.csv. Preflight is an estimate. Cold workers, actual phase lengths, early stopping, metric calculations, output writes and Drive transfer affect the bill.

For measured training and validation rates $r_t,r_v$ in breasts per second, epoch seconds are $6316/r_t+1571/r_v$. Multiply by 14 for a full budget or 5 for a head. Add measured initial staging, model preparation and probing once for a cold invocation. For a list of different experiments sum their own estimates, excluding reused work. ESTIMATED_RUNS is only a multiplier for otherwise comparable fits. Units equal hours times the user-entered hourly rate. The notebook retains the prior T4 rate of 1.32 units per hour. Check the billed rate or set GPU_HOURLY_UNITS to None to omit the estimate. The live dashboard reports time inside the epoch loop. Check Colab billing separately.

On CUDA out-of-memory during preflight, reduce physical batch to a smaller divisor of 16, retry and raise accumulation to keep 16 breasts per update. Inspect physical_attempts and feature_batch_attempts. Enter the accepted size explicitly for matched fits. Training cannot change the batch mid-run. A failure loading an encoder itself requires hardware with enough memory. Preserve a common batch size across contrasts.

## What is cached

The first pass reads authorized PNG bytes once per new representation, verifies SHA-256 before decode, and stages grayscale data on the local SSD. At 384 the FP32 global cache is about 8.67 GiB for 15,774 images. A native uint16 912 × 1520 cache adds up to about 40.7 GiB. uint8 uses half the latter size. Patches access only native slices through NumPy memory mapping. A 17 × 768 FP32 token cache adds about 0.77 GiB per encoder. Budget separately for each distinct preprocessing configuration, models and recovery files. Use fresh local storage if necessary. Native copies are retained for local runs and previews. Global-only runs discard native arrays after deterministic conversion.

The cache key includes the reviewed manifest, split, source checksum, sample or image identity, schema, code and deterministic transforms. Feature keys also bind the exact tensor checksum, normalization recipe, precision and order. Reuse requires a file checksum match. ENABLE_FEATURE_CACHE=False forces re-extraction into runtime scratch for the current screen. No cache stores fixed random augmentation for fine-tuning. CC and MLO are flattened for a shared encoder call. Valid patches are batched into one more call. Pinned transfers, worker persistence, prefetch and channels-last are configurable. The default omits torch.compile because no matched speed advantage was established. Disk-backed crops require a device-to-host synchronization for predicted centers.

| Arm | Library identifier | Weights | Representation |
|---|---|---|---:|
| F0 | torchvision convnext_tiny | ConvNeXt_Tiny_Weights.IMAGENET1K_V1 | 768 |
| F1 | timm convnextv2_tiny.fcmae_ft_in1k | FCMAE and ImageNet-1K fine tuning | 768 |
| F2 | torchvision swin_v2_t | Swin_V2_T_Weights.IMAGENET1K_V1 | 768 |
| F3 | torchvision swin_v2_s | Swin_V2_S_Weights.IMAGENET1K_V1 | 768 |
| F4 | timm convnextv2_base.fcmae_ft_in1k | FCMAE and ImageNet-1K fine tuning | 1024 |

The same three ImageNet channel statistics are checked at construction. The experiment keeps the reviewed letterbox and 384 input instead of each source recipe's natural-image crop. FCMAE objectives, schedules, capacity and source transforms confound pure architecture attribution. The exact weight URL or Hub ID, parameter counts, map widths, preprocessing recipe and encoder tensor checksum are saved. Failed downloads stop the run. No authentication token belongs in a notebook cell.

## Corrective measurements

Actual trainable counts from CPU architecture construction without pretrained downloads follow. The normalization counts refer to the encoder alone. The parameter counts include heads.

| Epochs | Blocks | Trainable norms | Transition modules | P0 parameters | P2 parameters |
|---|---:|---:|---|---:|---:|
| 1–2 | 0 | 0 | None | 793,049 | 1,639,642 |
| 3–5 | 3 | 5 | body.6 | 16,265,177 | 17,111,770 |
| 6–14 | 12 | 15 | body.4 and body.6 | 27,378,137 | 28,224,730 |

P0-R1 shares the first two rows with P0. Its final phase trains all 28,613,177 parameters from the input stem through the two heads. Colab explicitly selects FP16 and a physical batch of 16 for this T4 experiment. Measure R1 separately because unfreezing the early layers changes memory use and runtime.

A local CPU microbenchmark used eight synthetic 912 × 1520 uint8 memory maps, 24 × 24 scores, seed 42, 256-pixel patches and 25 timed calls per method following an equivalence check. Median milliseconds for the original and batched sort and coordinate projection were 5.21 and 5.14 for K=1, 18.39 and 16.31 for K=3. Crops, order, owner indices and regions agreed exactly for this fixture. Shared CPU load, warm pages and constant pixels limit interpretation. No GPU throughput or cost inference follows.

Use the same settings and cache state on T4 and A100 in separate named protocols. Record the actual units per hour. Compare synchronized estimates separately from completed wall time. The latter includes staging, feature preparation, probe, training, validation, epoch checkpoints and backup publication through report generation. Final aggregate mirroring, billing rounding and lost partial epochs are outside this measurement. Use uninterrupted matched runs for cost selection. The notebook requires comparable completed measurements before suggesting hardware.
