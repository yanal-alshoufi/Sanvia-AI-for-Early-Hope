# Stage 2 performance and recovery

## Current evidence

The Colab CHECK run on revision `a014da0` matched the archived CUDA package builds and all three validation references. The CPU check verified 19 audit files, 13 annotation and correspondence files and three discovery lists. These counts describe reviewed files and file names. Image bytes require verification on the training runtime. The private Colab evidence and scope decisions stay outside Git.

The previous pilot had two different backbone slots and a different execution identity. Its ResNet50 run is useful as feasibility evidence only. The new source-only pilot must cover all six arms with the same current code and audit. A previous one-investigator exception applies to the specified mapping only. No holds or tasks change.

## Cost controls

- The original source loop saved the optimizer after each update. With 8 warmup and 64 unfrozen updates per source, each FULL arm now makes 27 optimizer saves over 216 updates. Across six arms this is 162 writes instead of 1,296. The 87.5% reduction applies to write count. Wall-time improvement requires GPU pilot measurements. Validation, phase changes and stage ends always commit. Pilot retains every update.
- The source journal alternates two atomic files. Only the pointer identifies the active slot. It authenticates the selected model and the resume state before loading. If interrupted between commits, at most seven completed unsaved updates plus the interrupted update require replay. Failure during the eighth write can require eight updates. The target commits each epoch, including the best weights, shuffle state and optimizer. Loss of the local volume has separate consequences below.
- The notebook caches deterministic source preprocessing on local disk. Random augmentation still occurs per draw. The target uses verified development PNGs only. Its optional float cache, ordered CPU prefetch and asynchronous device transfers require runtime parity and throughput checks. Batch size 8 with accumulation 2 remains fixed. Keep source and target FP32, unchanged TF32 policy and no compilation. The earlier A100 compute-only probes for the three backbones measured ratios of about 1.015 to 1.030, below the existing 1.05 threshold. Leave the optional compute path off by default. Keep the original loss, evaluation and final replay.
- Each source stage prints progress, observed-rate ETA, GPU allocation peak, validation and save time. The aggregate source report separates training, validation and checkpoint time. It excludes source setup and final packaging. Target measurements separate training, validation plus scoring and checkpoint time by epoch. Early stopping and variable validation costs make stage ETAs approximate. No FULL time estimate follows from synthetic disk timings.
- MLflow stays on local scratch. Large rotating states and intermediate best candidates are excluded from its artifact copies. DVC and image previews remain disabled by default.

## Capacity planning

The local CPU check measured the following file sizes with random FP32 parameters and synthetic moment tensors. They are planning inputs, rounded in MiB. Real checkpoints include additional metadata.

| Architecture | Encoder | Classifier | Simulated source resume state |
|---|---:|---:|---:|
| ConvNeXt-Tiny | 106.2 | 109.2 | 318.8 |
| Swin-V2-T | 105.7 | 108.7 | 316.5 |
| ResNet50 | 90.0 | 98.0 | 270.0 |

Use `scripts/stage2_storage.py` on a mounted CPU runtime or the private one-cell version. It reads only metadata and writes a temporary synthetic stream locally. The reviewed file-size index gives a 7.71 GiB upper bound for PNG staging. Only development files are staged. Both float caches together would occupy about 12.15 GiB. The planning reserve of 44 GiB covers intermediate states, best candidates, exports, MLflow, ZIP creation, temporary files and headroom. This gives 63.86 GiB planned for FULL and a separate 16 GiB allowance for PILOT. Check each GPU runtime separately. Reserve 4 GiB on the receiving computer for the ZIP and extracted models.

## Optional private continuity

The default is local-only. An optional private copy of six source encoders and six complete target classifiers is about 1.21 GiB for weights, with a plan of 1.58 GiB including compact reports and headroom. Use only an approved private destination. Keep PILOT local to preserve the FULL budget. Do not rely on free space from another session.

When explicitly approved for FULL, set `PRIVATE_BACKUP` before constructing the benchmark and confirm in the notebook. The store is under `clean_verified/full/<run key>` in the private output root. The copy includes validation rows, metadata, histories, aggregate metrics, timings and weights. Each phase publishes only after completion. SHA-256 checks precede the final receipt. Recovery requires the same revision, run fingerprint, paths, package builds and accelerator identity. Conflicting results block restoration. Completed phases can be restored to an empty local directory, while an interrupted phase on a lost runtime must be restarted. No optimizer state or medical images are copied to this store. Without this option, a lost runtime can cost the entire local run. Keep the final verified browser download regardless of the backup choice.

## Source review

The new notebook reads the prior pilot record through its separate private digest, checks the pinned files, effective tasks, source settings, split and target identity, and reuses the immutable evidence directory. The normal live inventory checks still run. A fresh audit ID binds this replay to the current source code and policy. CHECK does not read the source inventory. AUDIT grants no training permission. For PILOT and FULL, use separate approved scopes. A changed mapping, task, fingerprint or source version requires review before proceeding.
