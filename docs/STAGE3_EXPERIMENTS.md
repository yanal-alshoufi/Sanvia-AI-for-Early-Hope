# Stage 3 · Experiment registry

The executable registry is in [config.py](../src/sanvia/stage3/config.py). Set configuration in the single [Colab notebook](../notebooks/Sanvia_Stage3_Architecture.ipynb). The default is CHECK. One change at a time is preferred. All rows use paired CC/MLO, age with missingness, the reviewed development set, fixed evaluation masks and ImageNet initialization.

## Design

All rows below start at 384 × 384 and seed 42. **Full** means at most 14 epochs with the same optimizer, effective batch and augmentation. P0-R1 and P0-R2 unfreeze the whole backbone in the last phase. **Head** means five epochs with evaluation-mode frozen encoders and deterministic representations only. **M** means BI-RADS Macro F1 plus density, class recalls, grouped suspicion metrics and cost. **Loc** adds pointing, top-k recall, coverage and IoU when alignment is approved. **G** denotes the promotion policy below.

| ID | Hypothesis and change | Reference | Held fixed | Encoder | Budget | Measures and gate | Priority |
|---|---|---|---|---|---|---|---|
| P0 | New schedule provides a matched baseline | Historical A0 descriptive only | Original fusion and preprocessing | F0 | Full | M, anchor | 1 |
| P0-R1 | Unfreeze the full encoder at epoch 6 | P0 | Input, loss, seed, batch, LR schedule and selection | F0 | Full | M, G within revision | 1a |
| P0-R2 | Final combined schedule, encoder LR 2e-5 and slower cosine decay for both groups | P0-R1 | Unfreezing, input, loss, batch, seed, head base LR and selection | F0 | Full | M, G within revision | 1b |
| P1 | Less background preserves information | P0 | Everything except crop | F0 | Full | M, G | 2 |
| P2 | Native patches and localization help small findings | Accepted P0 or P1 | Base preprocessing and class loss | F0 shared | Full | M + Loc, G | 3 after alignment |
| F0 | ImageNet reference of frozen screen | None | Matched head | ConvNeXt-Tiny | Head | M, anchor | 4 |
| F1 | FCMAE features improve transfer | F0 | Same head and inputs | ConvNeXt V2-Tiny | Head | M, G | 4 |
| F2 | Shifted-window features help | F0 | Same head and inputs | Swin V2-T | Head | M, G | 4 |
| F3 | More Transformer capacity helps | F0 and F2 | Same head and inputs | Swin V2-S | Head | M, G | 4 |
| F4 | A larger CNN earns extra cost | F0 and F1 | Same head and inputs | ConvNeXt V2-Base | Head | M, G | Conditional |
| S0 and one S1–S4 | Resolve a close or minority-promising F screen | S0 | Same augmentations and 2 frozen + 3 last-stage epochs | Corresponding F index | 5 epochs | M, G | Explicit optional follow-up |
| H0 / L0 | Selected CNN alone | Its F row | Same cached inputs | Selected CNN | Reuse | M, anchor | 5 |
| H1 | Selected Transformer alone | Its F row | Same cached inputs | Selected Swin | Reuse | M, anchor | 5 |
| H2 | Complementary feature spaces | H0 and H1 | Same views, age and budget | Selected pair | Head | M, G against singles | 5 |
| H3 | Bidirectional spatial interaction helps | H2 | Same encoder pair | Selected pair | Head | M, G | Conditional |
| X1 | Isolate cross-view attention without hybrid | H0 | Same CNN and class objective | Selected CNN | Head | M, G | Optional |
| L1 | Ordinal distances reduce large errors | L0 | Same classifier and data | Selected CNN | Head | M + ordinal MAE, G | 5 |
| L2 | Effective-number focal BI-RADS loss, γ = 2, β = 0.999 | L0 | Same density task, CNN and features | Selected CNN | Head | M, G | Optional |
| P2_K3 | Three proposals per view | P2 | Everything except K | F0 shared | Full | M + Loc | After P2 |
| P3 | Isolate explicit box supervision | P2 | Same architecture and patch policy | F0 shared | Full | M + Loc, paired P2−P3 | Conditional |
| P4 | Transfer one promising screened design | Best matched full comparator | Same schedule and global inputs | Promoted arm | Full | M, G | Conditional |
| CONFIRM | Quantify variation by seed | Matched P0 | Candidate identity and schedule | Locked pair of runs | 4 full | M, paired intervals and seed SD | Last |

P2−P0/P1 estimates the joint intervention. P2−P3 estimates the supervised spatial term. P3−P0/P1 includes attention and native patches. A local hybrid P4 changes both routing and representation relative to cached global fusion. Attribute only the package effect. A separate matched local single-encoder control would cost one more corresponding benchmark estimate. It is outside the automatic protocol. A cheap single encoder wins near ties. A close model with promising minority recall can be retained for review. Use SCREEN with a recorded rationale for S0 and at most one S1–S4 challenger. Eligibility requires frozen BI-RADS within 0.01 of F0 or better, or higher recall 3, recall 4 or sensitivity. This extra five-epoch comparison never starts automatically. Once used, the challenger must pass against S0 to advance as a standalone P4.

## Gates and analysis

Require +0.01 absolute BI-RADS Macro F1, nondecreasing recalls 3–5 and grouped sensitivity, no increase in false negatives or severe ordinal errors, and declines no greater than 0.02 in specificity or density F1. The initial configurable cost ceiling is 3× the matched run time. This engineering choice is editable in [base.yaml](../configs/stage3/base.yaml). The cost report includes actual extraction or cache reuse. Compare like cache conditions. A sensitivity gain of 0.05 with no BI-RADS loss can trigger documented REVIEW. All failed gates remain visible. A failed integrity, non-finite update, collapsed attention or invalid completion blocks qualification. Corrected AMP overflow retries are logged.

COMPARE rejects unmatched settings, summarizes seeds, and calculates paired intervals when both private prediction files exist. The seed-42 recommendation is exploratory and favors the faster eligible model within one absolute F1 point of the best. It cannot select a clinical model. Recheck same-seed P0 contrasts across all three seeds before a final research choice. Each confirmation pair uses the same selected candidate and a matched P0. With no promotion, finish after the necessary core and ablation runs. Missing or invalid results count as unfinished.

## Research objectives only

| Measure | Initial | Ambitious |
|---|---:|---:|
| BI-RADS accuracy | 76% | 82% |
| BI-RADS Macro F1 | 58% | 65% |
| Macro ROC-AUC | 85% | 90% |
| BI-RADS 3 recall | 40% | 55% |
| BI-RADS 4 recall | 45% | 65% |
| Density Macro F1 | 70% | 75% |

These values never change membership, labels, threshold definitions, checkpoint selection or stopping rules. Report regressions and uncertainty alongside any gains.

## P0-R1 comparison

P0-R1 starts from the same ImageNet initialization as P0. Its frozen and last-stage phases cover epochs 1–2 and 3–5. From epoch 6 it enables gradients for the stem, all 18 blocks, downsampling layers and final normalization. P0 retains 12 active blocks. Both runs use the same optimizer throughout. The probe uses the epoch-6 configuration.

For matched comparisons, use 384 pixels, physical and effective batch 16, FP16, seed 42, and the same code revision for both arms. A new revision has a distinct protocol. When a same-protocol P0 is absent, a single compatible P0 aggregate from the previous notebook pin can provide descriptive differences. This requires matching data and split, initialization, GPU, precision, library versions, selection and configuration apart from experiment identifiers. The archive reader checks the completion receipt and aggregate checksums. It does not read weights or individual predictions. The archived result stays outside promotion, confirmation and paired inference.

## P0-R2 final run

Select only P0-R2. The model starts from ImageNet, with seed 42, FP16, 384 pixels and physical/effective batch 16. The P0-R1 unfreezing phases remain intact. The base encoder LR is 2e-5 and the head base LR is 3e-4. Both groups use a one-epoch warm-up and a cosine horizon of 20 epochs. The fit is still capped at 14 epochs, with the existing early stopping policy. At the end of all 14 epochs the multiplier is approximately 0.23426. The budget and the horizon are separate fields in the run identity.

The contrast estimates the combined effect of base encoder rate and slower decay. A single matching P0-R1 aggregate from pin 273dd37 can provide a descriptive difference without any weights, paired predictions or retraining. Within a single code revision, P0-R2 comparisons and optional confirmation use P0-R1 as the control. Both the rate and horizon are checked. Historical evidence cannot authorize confirmation.
