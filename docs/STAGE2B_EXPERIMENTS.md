# Stage 2B | Protocol ledger

## Repository audit before implementation

| Reference | Verified revision | Interpretation |
|---|---|---|
| stage2-clean-three-backbones | 86a1f3fde03313d2000d494467d1db0fc83fd59b | Isolated parent |
| Original notebook training pin | 9b3ed870bd40109d511114408da33814bc5600bf | Same Python training tree as the parent. The later commit changed README, two documents, notebook and notebook tests |
| stage1-clean-expanded | 42eb33ba1ac3232b091e652175a308f1f8ddaf53 | Five commits after the pinned clean study, adding readiness and verified local reuse, local recovery, box caching, ordered prefetch and FP32 probes |
| Matched Stage 1 reference | bd307cc3d78e457409f27f4d735b87ba70022529 | Read-only archive protocol. The original shortlist covered ConvNeXt-Tiny and Swin-V2-T. ResNet50 and the seed-42 focus were post-results choices |

The new branch did not exist at inspection. No project AGENTS.md was present. The Stage 1 data reader fits class weights, intensity and age only on training data. The historical six-backbone archive authenticates the reviewed split. The clean extension adds ConvNeXt and Swin, fixes all resolutions at 384 and uses FP32 and serial target augmentation. The original Stage 2 validates three reference rows, trains six supervised arms, exports encoder-only source weights, replays the best complete classifier and applies validation guards. Source training used stage-end transfer, not retrospective target selection. Preserve the clean target optimizer, mask reduction and tie handling.

Main risks were insufficient source coverage, task mismatch, destructive updates, last-source bias, unmeasured validation selection uncertainty, small-file reads, loss of local rolling state, and the absence of archived best weights when only reports were retained. The earlier source counter could count a scaler skip if AMP were enabled. The v2 loop counts committed updates and replays overflowed windows under FP16 AMP. No repair is applied to historical results. New code lives under `sanvia.stage2b` and reuses the existing phenotype, evidence, loader, optimization and evaluation helpers. The old FULL guard stays at 216.

## Fixed screening design

| ID | Initialization | Order and adaptation | Target |
|---|---|---|---|
| A0 | Original ImageNet | Direct reference, no source fit | Fresh FP16 target |
| A1 | Original ImageNet | Sequential-600, all blocks after each warm-up | Fresh |
| A2 | Original ImageNet | MultiDataset-600, joint full control | Fresh |
| B2 | Original ImageNet | MultiDataset-SelectiveFT-600 | Fresh |
| B3 | Original ImageNet | MultiDataset-MultiViewContrastive-600 | Fresh |

There is no B1. The single selected strategy can later be applied to Swin-V2-T and ResNet50, each against its own A0. Separate authorization is mandatory. A failed confirmation remains a negative result. Pilot uses one frozen and two adaptation updates per source, nine total, with a compressed B2 transition after six and no target. Pilot cannot qualify.

| Source | Frozen | Adaptation | Updates | Presentations | A1 global update range |
|---|---:|---:|---:|---:|---|
| CBIS-DDSM | 8 | 288 | 296 | 4,736 | 1–296 |
| CMMD | 8 | 216 | 224 | 3,584 | 297–520 |
| INbreast | 8 | 72 | 80 | 1,280 | 521–600 |
| Total | 24 | 576 | 600 | 9,600 | 1–600 |

A presentation is a supervised sample with one or two available projections. Each update has one source. Joint runs share the exact seed-42 shuffled pools, balanced during updates 1–24, then proportional to adaptation quotas. Each source reshuffles on exhaustion with a pass-specific generator. Draw seeds and offsets are independent of arm order. A1 preserves each source's internal sequence. Record unique reach, repeats, passes, labels, image counts, gradients, losses, validation and active parameters.

| Setting | Source | VinDr |
|---|---|---|
| Input and precision | 384 × 384, FP16 AMP | Same, CC then MLO |
| Physical × accumulation | 8 × 2 | 8 × 2, final partial window retained |
| AdamW decay and clip norm | 0.0001 and 1 | Same |
| Frozen head LR | 0.001 initial | 0.001 fixed |
| Adaptation head LR | 0.0001 | 0.0001 |
| Encoder LR | 0.00001 | 0.00002 |
| Schedule | Cosine in each optimizer cycle, floor ratio 0.01 | One epoch linear warm-up at start of phase two, cosine, floor 0.01 |
| Stop | Fixed 600 | 4 frozen + at most 20 fine-tuning, patience 6, min delta 0 |

## Measured architectural counts

CPU enumeration used torch 2.8.0+cpu and torchvision 0.23.0+cpu, without downloading pretrained weights. Dropped classifiers are excluded. The notebook recomputes these from modules and lists the exact names privately. Values represent parameter scalars, not layer counts.

| B2 encoder | Structure | 1–24 | 25–216 · blocks / tensors / parameters | 217–600 · blocks / tensors / parameters | Full encoder |
|---|---|---:|---|---|---:|
| ConvNeXt-Tiny | 3/3/9/3 | 0 | 3 / 29 / 14,290,944 | 6 / 60 / 19,077,888 | 27,820,128 |
| Swin-V2-T | 2/2/6/2 | 0 | 2 / 34 / 14,204,976 | 5 / 85 / 20,732,628 | 27,582,570 |
| ResNet50 | 3/4/6/3 | 0 | 3 / 30 / 14,964,736 | 6 / 57 / 18,316,288 | 23,508,032 |

ConvNeXt and Swin open features[7] and the terminal normalization, then add features[6] and the last three blocks of features[5]. The first twelve ConvNeXt blocks stay frozen. ResNet opens layer4 then adds the final three bottlenecks of layer3. The stride-changing bottleneck already belongs to layer4. Frozen BatchNorm statistics stay fixed.

| Target with age | Epochs | Encoder tensors | Full + partial blocks | Encoder trainable | Whole model trainable |
|---|---|---:|---|---:|---:|
| ConvNeXt-Tiny | 1–4 | 0 | 0 + 0 | 0 | 793,049 |
| | 5 | 60 | 6 + 0 | 19,077,888 | 19,870,937 |
| | 6 | 120 | 12 + 1 | 26,732,736 | 27,525,785 |
| | 7–24 | 180 | 18 + 0 | 27,820,128 | 28,613,177 |
| Swin-V2-T | 1–4 | 0 | 0 + 0 | 0 | 793,049 |
| | 5 | 69 | 4 + 0 | 18,950,472 | 19,743,521 |
| | 6 | 138 | 8 + 1 | 26,522,424 | 27,315,473 |
| | 7–24 | 207 | 12 + 0 | 27,582,570 | 28,375,619 |
| ResNet50 | 1–4 | 0 | 0 + 0 | 0 | 2,103,769 |
| | 5 | 53 | 5 + 1 | 17,463,808 | 19,567,577 |
| | 6 | 106 | 11 + 1 | 22,623,744 | 24,727,513 |
| | 7–24 | 159 | 16 + 0 | 23,508,032 | 25,611,801 |

The target counts use the last round(N × fraction) registered encoder tensors, where N counts tensors. Architecture-specific B2 policies apply only to sources.

## Analysis plan

Compare every fresh arm against A0. Also report A1−A2, B2−A2, B3−A2 and B2−B3. Only the imported FP32 group permits budget contrasts using fresh minus historical. Negative values always favor the second named arm. See [methodology](STAGE2B_METHODOLOGY.md) for definitions. No real outcome is recorded in this repository.
