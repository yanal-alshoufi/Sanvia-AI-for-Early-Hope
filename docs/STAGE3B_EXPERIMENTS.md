# Stage 3B experiment register

Run a single named action. `PLAN` lists dependencies, blocked arms, failed or interrupted runs, reusable receipts, next step and measured quotes. Null means unmeasured. `COMPARE` reports contrasts, including regressions. All arms below are proposals.

|Phase|Arm|Question and control|
|---|---|---|
|A–B|CPU then BENCHMARK|Are preprocessing, reviewed labels, batches, recovery, memory and cost acceptable?|
|C|G0|Unweighted three-class CE, natural shuffle, no repeat|
|C|G1 vs G0|Does scheduling minorities across optimizer windows help?|
|C|G2 vs G1|Is square-root weighting helpful at fixed exposure?|
|C|G3 vs G1|Does class-balanced focal loss help?|
|C conditional|G4 vs G1|Training-time Balanced Softmax|
|C conditional|G5 vs G1|Bounded repeat exposure after inadequate minority recall and unsuccessful G2/G3|
|D|T0, T1, T2, T3, T4|Matched five-way, reused direct G arm, hierarchy, auxiliary and ordinal variants. Compare each active change with T1.|
|D optional|LR1|Historical schedule package against selected global strategy|
|E|S0, S1|Reuse selected classifier then add predicted local patches|
|E|S2 vs S1|Only verified spatial supervision changes|
|E conditional|S3 vs S2, S4 vs S2|Three patches or a separately justified different size after S2 passes|
|F|F0–F4|Frozen 5-epoch AUG0 screen. ConvNeXt-Tiny V1, V2-Tiny FCMAE, Swin V2-T, V2-S and optional ConvNeXt V2-Base. Compare with F0.|
|F|H2, X1|Gated fusion against each qualified single encoder, or cross-view attention against the same CNN.|
|F|H3|Full hybrid global–local package against S1 after H2 beats both singles. Multiple components change.|
|G–H|CONFIRM then EXPORT|Lock one matched pair. Run 123 and 2026 individually, then reload an available selected model.|

**Controls.** Keep study split, reconciliation, paired order, preprocessing, augmentation, seed, precision, physical/effective batch, optimizer and training budget fixed except for the named change. Use seed 42 to screen. Preserve the simplest reference when no arm passes. Do not compare frozen screens directly with full fits. Keep ablations in distinct protocol namespaces and document the single change. A change of protocol also separates comparison ledgers.

**Default optimization.** ImageNet ConvNeXt-Tiny, 384×384, AdamW, head 3×10⁻⁴, encoder 10⁻⁵, decay 10⁻⁴, clip 1. One epoch linear warm-up then cosine decay through epoch 14. Freeze the encoder epochs 1–2, release last three blocks epochs 3–5, then last twelve with transitions and norms. Patience four starts after the final transition. Report actual stage, block, normalization, parameter counts and rates per epoch. Physical 16 if supported. Accumulate 16/B microbatches of size B with a partial final window. Workers 2, prefetch 2. AMP auto selects native BF16 or FP16 with scaling. Swin uses FP32 internals. LR1 resets after four frozen epochs, then progressively releases by parameter tensors during a 20-epoch fine-tuning phase. See [audit](STAGE3B_METHODOLOGY.md).

**Research promotion.** Lock before results. Require ≥.01 absolute grouped Macro F1 gain, no loss of suspicious sensitivity, no increase of severe under-triage, and decreases ≤.02 each in follow-up recall, specificity and density Macro F1. The selected cost guard is ≤3× measured wall time. Finite training and intact compatible evidence are required. A material trade-off can yield REVIEW, never an automatic promotion. Other failures remain HOLD. The exploratory recommendation also checks the natural reference. No automatic significance declaration.

**Resource planning.** Estimated grayscale payload is 15,774 × 230 × 384 × 4 bytes = 5.19 GiB plus metadata. The conservative SSD check reserves up to 8.67 GiB for padded bounds. Native patches need about 20.36 GiB extra for full uint8 views. Frozen FP32 tokens add 15,774 × 17 × feature width × 4 bytes per encoder. Allow space for checkpoints and temporary files. Use the measured stage/restore, initialization, extraction, benchmark, training and validation rates and checkpoint write sample. Estimate units as seconds × user-entered hourly rate / 3600. Private synchronization is measured during training and can increase total cost. Compare T4 and A100 quotes under matched settings. No price or GPU result is assumed.
