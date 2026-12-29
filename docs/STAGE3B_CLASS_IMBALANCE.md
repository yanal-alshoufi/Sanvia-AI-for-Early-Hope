# Train-only imbalance protocol

The reviewed V2 manifest was replayed without any new partitioning. Last column in each vector is masked.

|Split|Studies|Breasts|Views|BI-RADS 1–5 and masked|Grouped 0–2 and masked|Density A–D and masked|
|---|---:|---:|---:|---|---|---|
|Train|3159|6316|12632|4258,1469,298,229,54,8|5727,298,283,8|30,591,4828,862,5|
|Validation|786|1571|3142|1061,368,71,58,13,0|1429,71,71,0|10,144,1202,214,1|

### Joint training support

|BI-RADS|A|B|C|D|Density masked|
|---|---:|---:|---:|---:|---:|
|1|23|434|3188|612|1|
|2|3|108|1149|206|3|
|3|2|13|261|22|0|
|4|2|19|188|20|0|
|5|0|17|34|2|1|
|Masked|0|0|8|0|0|
|Group 0|26|542|4337|818|4|
|Group 1|2|13|261|22|0|
|Group 2|2|36|222|22|1|
|Group masked|0|0|8|0|0|

### Objectives

For valid training support n_c, total N and raw weight a_c, use w_c = N a_c / Σ_j n_j a_j. Missing labels contribute zero. Normalize each task by the sum of applicable weights across the whole optimizer window, including the final partial update. An empty task produces zero gradient. Recompute from the training manifest.

- G0 uses uniform weights and natural permutation. G1 changes only order. Grouped valid training prevalence is 90.79%, 4.72%, 4.49%.
- G2 sets a_c = 1/√n_c and yields (0.759408, 3.329129, 3.416218).
- G3 uses effective number E_c = (1−β^n_c)/(1−β), a_c = 1/E_c, β = 0.999 and γ = 2. Weights are (0.786232, 3.039760, 3.178102). Per valid case use −w_y(1−p_y)^γ log p_y with true-class probability p_y from unweighted logits. FP32 log-softmax and expm1 avoid double weighting and cancellation. This contrast changes both modulation and weights.
- G4 uses Balanced Softmax. Add log(n_c/N) to training logits in CE and evaluate raw logits. A common log N cancels. This changes the implicit prior and may affect calibration.
- G5 repeats at most floor(0.25 n_c) cases per minority class, at most one extra draw per study per epoch. A distinct draw seed changes augmentation. Record unique samples, repeat histogram, class and density exposure, update count and time. Only consider after documented inadequate recall.
- Density initially uses 0.5 times square-root weighted CE with weights (8.957580, 2.018169, 0.706102, 1.671082). Use one shared sampler. Later isolate density weight or loss (none, sqrt, effective) in a new protocol.

### Sampling simulation on reviewed training metadata

First shuffle minority queues and update slots using seed and epoch. Fill cyclically, favoring slots without another breast of the same study or the same minority class. Fill remaining slots with routine and masked records and exchange ordinary cases to prevent collisions. Split into physical microbatches only afterwards.

Across 42 epoch/seed pairs (14 × three seeds) and two policies, G1 had 395 updates per epoch, 12 cases last, 298 updates with follow-up, 283 with suspicious, zero without either, zero study collisions and no repeats or omissions. G0 had 64–103 updates without either minority, 69 on the first epoch of seed 42. That first epoch had six within-batch study collisions. Exposure across a complete epoch was unchanged. This establishes scheduling behavior only. The influence on validation F1 remains unknown.
