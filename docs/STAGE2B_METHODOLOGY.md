# Stage 2B | Controlled intermediate mammography training

## Question and estimand

For one fixed training seed and reviewed development split, how much does changing the initial visual encoder change the validation performance of the same paired-view classifier? A positive density gain can conceal a BI-RADS loss. Report both task deltas, ordinal agreement, individual support and high-suspicion errors alongside the primary metric. An increase in budget could improve coverage or amplify negative transfer. Retain a null finding.

The previous clean Stage 2 allocated 216 updates as 104, 80 and 32 including eight frozen updates per dataset. Sequential and joint optimization differ in order, resets and opportunities to forget. A historical comparison to 600 is exploratory. LR trajectories, validation cadence, compute and software may differ. It cannot establish a causal budget effect in isolation.

## Evidence and sample units

The clean Stage 1 selection and the source acceptance record are authenticated jointly. Replay historical provenance, existing study assignments, reviewed V2 similarity and duplicate decisions, masked disagreements and training-derived fit. A reviewed match with distinct identifiers stays as adjudicated. The historical reader authenticates mixed-partition manifest checksums and split metadata for exclusion. Neither image discovery nor labels from the official VinDr test enter fitting, caching, inference or selection. Retained training and validation pairs alone form the cache allowlist. A changed hash or unreviewed source version blocks use. AUDIT verifies the full historical **source** inventory including excluded source files. A training invocation verifies approved input bytes at build or on access.

| Data | Unit and eligibility | Supervision |
|---|---|---|
| VinDr-Mammo | Complete CC then MLO, same breast and study. Expected development counts 3,159 studies / 6,316 breasts for training and 786 / 1,571 for validation | BI-RADS 1–5 and A–D density, zero-based in that order. Mask each missing target independently |
| CBIS-DDSM | Reviewed linked full mammograms only. Exclude derivatives, official test members, holds and patient overlap | Image pathology with unanimous aggregation, density 1–4 excluding 0, known positive mass and calcification flags only |
| CMMD | Approved correspondence and study evidence, preserving the one-investigator exception and quarantines | Breast pathology for explicitly labeled sides. An unknown side supplies no benign label. TOMPEI heads remain off |
| INbreast | Reviewed PNG crosswalk and workbook, preserving the documented side resolution. Missing study IDs preclude inferred pairs | Image BI-RADS 0, 1, 2, 3, 4, 4a, 4b, 4c, 5, 6 and density 1–4 |

The source task registry remains [tasks.yaml](../configs/stage2/tasks.yaml). A patient cannot cross the audited partitions within a source. Independent de-identification precludes proving patient disjointness between releases. The source inventory counts 3,103, 5,202 and 410 files include ineligible files. Effective sample counts must match the sealed private audit. Print counts and weights per task. Absent pathology classes block execution. A sparse mapped category can have zero training weight. Inspect effective coverage, missing-label reasons and the corresponding reviewed labels before attributing a cause. In particular, unknown CBIS finding flags carry no negative supervision. The earlier INbreast validation absence of 4b says nothing about its training support. No new labels or splits are generated.

## Representation and objectives

For valid source projections, the shared encoder maps image x to feature f(x). An image task applies its own linear head to each feature. A breast task applies its head to the mean of the valid features. Zero padding cannot enter the encoder. A1 initializes all heads once in the same order as A2, leaving inactive heads untouched until used. Only the current head receives a gradient. Previous heads remain available for validation.

Let n_c be the number of training labels for present class c, N their total and K the number of present classes. Set a_c = N/(K n_c) and w_c = a_c / mean(a) over present classes. For absent classes w_c = 0. For target or source task t let y_i be the encoded class, m_i the valid-label indicator and p_i the softmax vector. The weighted loss is

`CE_t = −Σ_i m_i w_(y_i) log p_i[y_i] / Σ_i m_i w_(y_i)`.

In CBIS finding supervision m_ij marks an observed label for image i and finding j. With sigmoid probability q_ij and binary label y_ij the loss is

`BCE = −Σ_ij m_ij [y_ij log q_ij + (1−y_ij) log(1−q_ij)] / Σ_ij m_ij`.

Only known positives have an active mask. Positive recall can be monitored. Specificity cannot be estimated from that signal. Source supervised loss averages active task losses using the registry weights, all one here. Denominators span both accumulation microbatches. An absent task contributes nothing. Empty supervision, invalid logits or nonfinite gradients stop the update. The target keeps its historical sum CE_birads + CE_density with each reduction within a physical batch, then divides by two for accumulation, including the original last-window behavior.

### Symmetric auxiliary loss

B3 reuses features from the supervised CMMD forward pass after unfreezing. Require one verified CC and one MLO from the same eligible patient, exam, breast, side and training split with distinct raw and decoded hashes. The projection g is Linear(d,512), GELU, Linear(512,128) and L2 normalization, with d the encoder width. For anchor i let u_i and v_i be the projected CC and MLO vectors, τ = 0.1 and C_i the allowed opposite-view candidates including its positive. Define

`L(u,v) = mean_i [−u_iᵀv_i/τ + log Σ_(j in C_i) exp(u_iᵀv_j/τ)]`.

Compute with masked cross-entropy. Exclude negatives sharing patient, study, breast, image, raw or decoded digest, duplicate group or difference hash. Current opposite-view features are differentiable. A FIFO retains the last 256 detached pairs, updated only after a committed step. No auxiliary forward through the encoder is needed. Accumulation does not expand an anchor's negative pool. Zero-negative anchors are counted and excluded. The queue can bootstrap from them. A run without independent pairs or effective auxiliary gradients is blocked.

`L_aux = 0.5 [L(u,v) + L(v,u)]`. Each eligible microbatch contributes `0.1 L_aux / 2` in addition to its supervised contribution. All other updates use supervision alone. The logged feature-gradient norm sums the weighted auxiliary norms at the paired feature input, distinct from a full parameter-gradient decomposition. Projection, masking, queue work and an extra gradient probe take time. Only the final visual encoder transfers.

## Numerical policy and comparison groups

The primary v2 protocol uses PyTorch FP16 automatic mixed precision on CUDA for the source encoder, supervised heads and VinDr classifier. The same policy covers validation and best-model replay. Images are cached before augmentation in FP32. Master parameters, AdamW state, sensitive loss reductions, softmax probabilities and B3 projection and similarity calculations retain FP32. Swin-V2-T uses an FP32 region for shifted-window cosine attention because normalizing padded zero keys can overflow or underflow under FP16. Both its direct reference and its adapted model use that exception, including validation. The design assumes no numerical equivalence to the historical FP32 fit. The precision choice followed a throughput probe, before evaluating clinical outcomes.

A0 is direct ImageNet transfer trained anew with the same target protocol as A1, A2, B2 and B3. The pilot has no target and cannot qualify. Confirmation on either secondary backbone requires its own matching FP16 reference. The older FP32 path and paired historical budget analysis remain isolated. Without a matched FP16 216-update study, FP16 outcomes cannot isolate a budget effect relative to the old results.

For each accumulation window the dynamic loss scale initially equals 1,024. All microbatches use the same current scale. After accumulation, unscale once and clip the global norm at 1.0. For a detected gradient overflow, reduce the scale, restore Torch random streams and mutable BatchNorm statistics, and retry the same augmented tensors. Discard provisional predictions, loss totals and queue entries. Allow up to 12 retries. Persistent overflow or nonfinite logits or losses stop execution. A successful optimizer step advances the schedule and source queue once. Save the scale and its growth tracker in every AMP checkpoint. Report overflow retries separately from successful updates.

## Controlled optimization

See [experiment tables](STAGE2B_EXPERIMENTS.md) for settings and measured block counts. Frozen modules stay in evaluation mode in source training. AdamW skips tensors whose gradients are absent. A1 resets the optimizer at each dataset and unfreezing transition. A2, B2 and B3 reset once after the shared frozen phase. Cosine scaling uses `0.01 + 0.99(1 + cos(πs/T))/2` for completed cycle steps s and length T. B2 registers the whole backbone and retains existing moments when opening the deeper tail. The additional tensors receive their first AdamW state on their first gradient. Source transfer always uses update 600. Earlier validation scores form a forgetting matrix, with rows for stage endpoints and columns for tasks seen so far. Diagnostic best states cannot influence target initialization.

The target concatenates two shared features in CC/MLO order, then uses the historical 512-unit fusion block, dropout 0.3, a training-fitted age plus missing indicator path with 16-unit hidden and embedding widths, and two heads with dropout 0.2. Restore the approved intensity range, age fit, letterbox, channel replication, ImageNet normalization and independent per-view conservative augmentation. No crop or horizontal flip. Preserve the exact trainable tensor ordering and frozen BatchNorm behavior. Validation uses the first maximum of the mean task Macro F1 across both phases. Early stopping monitors phase two only. Replay the complete best classifier and compute a separate gap using unaugmented evaluation-mode predictions on training breasts. Historical prediction-only A0 has no comparable evaluation-mode gap.

## Inference and decision

| Measure | Estimator |
|---|---|
| Primary | Overall = (BI-RADS Macro F1 + density Macro F1) / 2 |
| Classification | Accuracy, balanced accuracy, macro precision and recall, macro and support-weighted F1, classwise precision, recall, F1 and support, raw and row-normalized matrices |
| Ordinal and probability | Quadratic weighted kappa using the fixed class order, OvR AUC and average precision, macro averages over defined classes, mean negative log probability floored at 1e−15, multiclass Brier sum of squared errors and 15 equal-width top-confidence ECE bins |
| Grouped suspicion | Argmax in 4–5 versus 1–3 for sensitivity, specificity, precision, NPV and F1. Continuous sum of probabilities for 4 and 5 for ROC and PR. No threshold tuning |
| Missingness | Existing support-positive macro convention for model scoring. Undefined values serialize as null. Bootstrap F1 draws missing any expected class are excluded, with valid counts per estimand |

Align unique sample IDs and check exact study, masks and truth. Resample whole verified patients where available, otherwise studies, including both breasts. Use 2,000 paired draws with replacement, seed 42, and nominal percentile limits at 2.5% and 97.5%. Report changes in Overall, both Macro F1s, BI-RADS QWK, recalls 4 and 5 and grouped sensitivity. Independently swap predictions within clusters under paired exchangeability for a two-sided Monte Carlo test of Overall. Use 2,000 swaps and a plus-one correction. Holm control at 0.05 covers four prespecified screening contrasts against A0. Each secondary backbone is a separate single matched confirmation. Method and historical contrasts are exploratory.

A candidate needs gain ≥0.005, both task losses in Macro F1 ≤0.01, both QWK and train-defined least-frequent-class recall losses ≤0.05, no decline in recall 4 or grouped sensitivity, both historical and evaluation-mode gaps ≤0.30, BI-RADS Macro F1 ≥85% of the compatible best, strictly positive lower Overall limit and Holm p <0.05. Require intact artifacts, completed budget, valid epoch history and lineage. Rank eligible methods by Overall, BI-RADS Macro F1, BI-RADS QWK, grouped sensitivity, then lower measured training and validation seconds. An incomplete matrix cannot authorize confirmation. If all fail, retain ImageNet. Show exploratory ranking separately.

Repeated seed 42 runs offer no independent seed evidence. The intervals condition on fitted models. Validation selection, correlated breasts, heterogeneous annotations, acquisition differences, the alignment exception, incomplete historical weights and unmeasured clinical shift limit interpretation. No external validation, malignancy diagnosis or deployment readiness follows.

## Related work and boundaries

[Surgical fine-tuning](https://arxiv.org/abs/2210.11466) motivates testing restricted parameter groups. [Contrastive generalization in mammography](https://doi.org/10.1016/j.compbiomed.2024.109455) motivates cross-view learning. The schedules and masked queue above are SANVIA-specific. [Explicit inductive bias](https://proceedings.mlr.press/v80/li18a.html) and [adversarial adaptation](https://doi.org/10.1016/j.media.2021.102147) provide context for future work. L2-SP, replay, source removal, alternate normalization, adversarial objectives, other temperatures, budgets and seeds have no active screening arm. A future protocol must version its configuration, schedule, eligibility and inference family.
