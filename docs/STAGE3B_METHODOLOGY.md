# SANVIA · Stage 3B research protocol

**Primary question.** Can direct prediction of three assessment groups preserve follow-up and suspicious recall under the reviewed class imbalance? Use one breast (ordered CC, MLO, available standardized age and a missing flag) per record. Keep both breasts of a study in the same partition and resample studies for inference. No diagnostic claims or pathology endpoints.

## Evidence and sequence

1. Verify the pinned code, runtime, historical receipts, reviewed V2 snapshot, study assignments and duplicate decisions. Keep patient isolation where identifiers exist. Check development IDs against the assignment map before using annotations. Treat the official test as a locked inventory. Its images and targets have no role.
2. Preserve the source labels and masks, derive the two BI-RADS encodings, then fit age, the intensity rule and task weights on training only. Validate counts against the frozen manifest.
3. Verify and cache deterministic grayscale views. Inspect training previews and geometry, audit projection independently, check paired augmentation and simulate sampling. Complete the CPU recovery drill.
4. Benchmark only the intended arm. Select the natural reference and evaluate G1–G3 before spending time on classification, native patches or hybrid networks. Each action is explicit. See [registry](STAGE3B_EXPERIMENTS.md).
5. Evaluate validation predictions, lock one pair, confirm, then reload and export. A future separately authorized task would govern any final test evaluation.

## Historical investigation

Verified validation metrics use the checkpoint selected at the time. All BI-RADS columns below use **five** categories. Stage 1 means across seeds were 0.51639 and 0.66975. Swin V2-T's corresponding means were 0.49534 and 0.67748.

| Run | BI-RADS Macro F1 | Density Macro F1 | Selection detail |
|---|---:|---:|---|
|Stage 1 ConvNeXt-Tiny 42|.53911|.66200|overall, epoch 13|
|A0|.51390|.66603|overall, epoch 14|
|A1|.50106|.66856|adaptation|
|A2|.46185|.70147|adaptation|
|B2|.52089|.69051|adaptation|
|B3|.49476|.69937|adaptation|
|C0|.53766|.64195|768 px, epoch 18, report only|
|P0|.37006|.55650|BI-RADS, epoch 12|
|P0-R1|.39942|.62628|BI-RADS, epoch 13|
|P0-R2|.44314|.56109|BI-RADS, epoch 9|

The paired B2 minus A0 difference was +0.00699 with 95% interval [−0.03028, +0.04680]. No source adaptation winner was established. C0 took 34,044 seconds versus 6,548 for A0. The resolution, batch and epoch counts differ.

### What changed

The historical optimization included four frozen epochs around 0.001, then a separate optimizer with head rate 0.0001 and encoder rate 0.00002, a 20-epoch fine-tuning budget, progressive release by parameter tensors to the full encoder and patience six. A0 used physical 8 with two accumulated microbatches. A weighted mean per microbatch, averaged across microbatches, changes the influence of rare cases relative to one denominator for the full effective batch. This difference persists even at effective 16.

P0 used one AdamW schedule, 0.0003 and 0.00001, two frozen epochs, then 3 and 12 of 18 blocks, 14 epochs, patience four and full-window loss reduction. R1 released all 18 blocks from epoch six. R2 retained full release, raised the encoder rate to 0.00002 and lengthened the cosine horizon to 20. It stopped after 13 epochs. The best epoch captured only 6/71 category 3 cases. Its falling train loss and rising validation loss after the minimum are consistent with overfitting. Neither more epochs nor more released blocks are established remedies.

The reviewed pairing, validity masks, global dimensions, dtype-range scaling and ImageNet channel statistics can be checked independently. Prior models used newly initialized task heads. A seed alone cannot certify identical head parameters across changed constructor order, AMP kernels and GPU types. A0's BI-RADS peak near 0.5204 at epoch 13 also differs from its selected overall checkpoint. The reduction, optimizer restart, learning rates, augmentation draws, release schedule and selection rule all warrant control. **Causality remains unresolved.** The audit did not establish label corruption or an architectural ceiling. LR1 tests the historical schedule as a package. A causal LR-only claim requires varying one rate with all other settings fixed.

## Evaluation plan

Use argmax on the same grouped endpoint. For class c, F1_c = 2 TP_c / (2 TP_c + FP_c + FN_c), with true positives, false positives and false negatives from the fixed-label confusion matrix. Macro F1 is the arithmetic mean across the three classes. A constant routine prediction has 1429/1571 = 90.96% accuracy and zero recall in both minority groups.

Report raw and row-normalized confusion, accuracy, balanced accuracy, macro precision/recall, weighted F1, per-class precision/recall/F1, one-vs-rest ROC AUC, AP, ROC/PR coordinates, ordinal MAE and quadratic weighted kappa. For probabilities p and one-hot truth y, Brier is mean sum over classes of (p_c − y_c)². ECE sums absolute confidence–accuracy gaps weighted by frequency over 15 equal confidence bins. Report suspicious and non-routine binary metrics including sensitivity, specificity, NPV, FP and FN. Track 4/5→1/2, 4/5→3, 3→1/2 and separate group capture for true 4 and 5. Report the independent density task and optional five-way task. Overall is descriptive only.

For each matched pair align IDs, labels, masks and study membership. With replacement, draw the same 786 validation studies with multiplicity for both arms 2,000 times. Report percentile 2.5 and 97.5 limits and valid replicates. Study-level paired swaps estimate two-sided p with a plus-one correction. Holm corrects the two prespecified confirmatory seed contrasts. Report individual seeds and descriptive mean and sample SD across 42, 123 and 2026. The exploratory seed is excluded from the Holm family. Reusing validation across seeds leaves selection bias. Independent assessment remains outstanding.
