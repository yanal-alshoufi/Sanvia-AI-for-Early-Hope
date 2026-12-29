# Paired models

```mermaid
flowchart LR
  CC[CC] --> E[Shared encoder]
  MLO[MLO] --> E
  E --> Pool[Per-view pooled features]
  E --> A[Optional predicted attention]
  A --> C[Soft spatial context]
  A --> P[Inverse map and native patches]
  PNG[Native PNG] --> P
  P --> L[Local encoder and mean pool]
  C --> F[Ordered CC and MLO fusion]
  L --> F
  Pool --> F
  F --> Z[512 + 16 features]
  Age[Age and missing flag] --> Z
  Z --> B[BI-RADS heads]
  Z --> D[Density head]
  Boxes[Verified train boxes] -.-> Loss[Masked localization loss]
  A -.-> Loss
```

Baseline ConvNeXt-Tiny uses ImageNet-1K V1. Fusion outputs 512 units with dropout .3 and age supplies 16. Heads use dropout .2. There is no ground-truth input in forward. An absent age uses [0,1]. All models retain density A–D.

|Task|Decision and objective|
|---|---|
|T0|Five logits and CE under the selected imbalance rule. Group probability sums determine the primary score.|
|T1|Three logits with the selected G objective.|
|T2|Two sigmoid logits q=P(non-routine) and r=P(suspicious given non-routine). Probabilities (1−q, q(1−r), qr) sum to one. Fit q on all valid records and r only on valid non-routine records, with separate denominators.|
|T3|Independent heads with loss L₃ + .3 L₅ + .5 L_density. The five-way auxiliary has its own square-root weights. Log head disagreement after grouping and track both validation curves. Disagreement is a behavioral diagnostic, not a gradient cosine measurement.|
|T4|Add .1 times mean squared cumulative probability error across K−1 cut points. For ordered label y and probabilities p, each term is (Σ_{i≤k}p_i − 1[y≤k])² for k from 0 to K−2. Two cut points for grouped categories and four in the five-class unit test. No proportional-odds assumption is needed.|

S1–S4 add a mid-level heatmap. A soft spatial pooling path carries gradients while discrete center selection uses detached predictions. Map centers to native PNG, reject padding, suppress overlapping tiles at IoU .3 and average projected patch descriptors. Context and patch each add 256 features per view. The native crop is 256×256, K=1 unless specified. Swin uses FP32 attention for stability. The advanced cross-view module attends to a 4×4 token grid from the other projection using four heads. Global H2 projects and gates CNN and Swin features. H3 uses Swin globally and CNN on predicted patches. Screening cannot establish the benefit of full fine-tuning.
