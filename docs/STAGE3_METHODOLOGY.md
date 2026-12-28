# SANVIA Stage 3 · Breast-level validation protocol

## Research question and historical evidence

Does preserving more lesion detail improve five-way BI-RADS Macro F1 at an acceptable cost in density classification and radiological suspicion assessment? The unit is one breast at one examination. BI-RADS 4–5 denotes high radiological suspicion. This study has no pathology endpoint or clinical certification.

The values below are **historical validation results**. The Stage 1 completion receipt and seed-42 ConvNeXt-Tiny metrics file agree. The corresponding BI-RADS Macro F1 was 0.539111, density 0.662003, mean 0.600557, accuracy 0.719287 and macro AUC 0.821364 at epoch 13. Recalls for 3, 4 and 5 were 0.2535, 0.2241 and 0.7692. The three-seed summary files agree with the supplied Macro F1 means of 0.5164/0.6697 for ConvNeXt-Tiny and 0.4953/0.6775 for Swin-V2-T. The user-reported mean accuracies 0.7155 and 0.7046 were not independently recomputed. No historical patient predictions were used to train Stage 3.

The private Stage 2B primary reconstructed FP16 comparison and A0 record were read and hashed. Historical values are imported from those records on each CHECK. No Stage 3 result is initialized from this table.

| Arm | BI-RADS | Density | Mean |
|---|---:|---:|---:|
| A0 ImageNet | .5139 | .6660 | .5900 |
| A1 sequential | .5011 | .6686 | .5848 |
| A2 multi-source | .4619 | .7015 | .5817 |
| B2 selective | .5209 | .6905 | .6057 |
| B3 contrastive | .4948 | .6994 | .5971 |

The formal decision was **NO_ADAPTATION_WINNER**. The B2−A0 study-bootstrap BI-RADS difference was +0.00699 with 95% interval [−0.03028, +0.04680]. Density gains can coexist with worse BI-RADS. Neither negative transfer as a mechanism nor statistical superiority follows from these observations. Close this comparison and start from ImageNet. There is no source preparation or adaptation in this protocol.

### C0 read-only verification

The three SHA-256 envelopes, run identity, best epoch, per-epoch history and final summary agreed. C0 completed 24 epochs on Tesla T4, best epoch 18. No matching weight file was found in its result folder. Evidence is report-level, without a new validation pass. The importer reads C0 only and cannot restart or launch a C-series run.

| Measure | A0 384 | C0 768 | C0 minus A0 |
|---|---:|---:|---:|
| BI-RADS Macro F1 | .513901 | .537656 | +.023755 |
| Density Macro F1 | .666026 | .641954 | −.024071 |
| Mean | .589963 | .589805 | −.000158 |
| Recall 3 | .1972 | .0986 | −.0986 |
| Recall 4 | .1552 | .1897 | +.0345 |
| Recall 5 | .9231 | .8462 | −.0769 |
| Group sensitivity | .3803 | .3944 | +.0141 |
| Peak allocated MiB across epochs | 3449 | 6371 | +2921 |
| Sum of target epoch seconds | 6548 | 34044 | +27495 |
| Epochs run | 20 | 24 | +4 |
| Physical breasts per batch | 8 | 4 | −4 |

Both use effective batch 16. Pixel count grew 4× and observed total time grew 5.20×. Differences in stopping, physical batches and the absence of authenticated A0 GPU information prevent attributing all elapsed time to resolution. The combined score barely moved. The density loss exceeds the proposed 0.02 allowance. Keep 384 as the starting point.

## Cohort and preprocessing

The clean Stage 1 protocol digest pins the effective V2 review. Stage 3 verifies the original scan files and label decision ledger, recomputes duplicate reconciliation and train-only fits, compares them to that protocol and checks study disjointness and image identities before staging. The sealed assignments identify 3,159 training and 786 validation studies (6,316 and 1,571 breasts, 12,632 and 3,142 views). Only assignment metadata is needed for the 1,000 locked studies / 2,000 breasts / 4,000 views. All loader paths are derived from retained training-partition rows. SHA-256 is verified at first staging. No new split is created. Patient disjointness is checked when patient identifiers exist. These reviewed rows identify studies, so independent linkage of different exams of one patient is unavailable.

Images stay grayscale at native uint8 or uint16 depth through decoding. The saved training intensity rule precedes antialiased bilinear letterboxing and ImageNet normalization. Grayscale channels are replicated on demand. Age uses the saved median, mean and standard deviation and a missingness indicator. P0 uses the historic two-view concatenation, 512-unit fusion with dropout 0.3, 16-dimensional age representation and separate heads with dropout 0.2.

P1 estimates foreground on a 256-square proxy using 1.2% of the 99.5th percentile, then takes the largest 8-connected component. Area outside 6–98%, a competing component above 4% of the largest, or inadequate extent leads to the full image. A 5% margin plus a proxy pixel guards against rounding. This heuristic can leave the whole frame unchanged or miss subtle peripheral tissue. Inspect examples and retained areas before drawing conclusions. Orientation, per-image windowing and CLAHE default off. They are separate exploratory changes. Reference training augmentation is sampled independently per projection unless the reviewed configuration specifies shared parameters.

### Box geometry and eligibility

The actual breast and finding CSV headers use study_id, series_id, image_id, laterality, view_position, height, width and split. Finding rows additionally contain finding_categories, finding_birads and xmin/ymin/xmax/ymax. Only approved development identifiers are joined. Labels come solely from V2. Missing findings carry no spatial penalty. Duplicate coordinates count once. Invalid rows are excluded from spatial targets and counted. In the reviewed metadata, 1,631 boxes passed coordinate bounds, 30 failed, 1,316 images had usable coordinates and 218 contained multiple lesions. This says nothing about the accuracy of their projected locations. Training contained 499 localized CC and 568 MLO views, validation 113 CC and 136 MLO. Only 11 training views with breast category 2 had localized findings.

For homogeneous pixel-edge coordinates, the mapping is

$$p_g = A L F C D p_d,\qquad p_{png}=(A L F C)^{-1}p_g.$$

Here D is the DICOM-to-PNG transform, C translates the crop origin, F optionally reflects the right breast, L scales by the actual rounded dimensions and adds letterbox offsets, and A is the sampled training affine about the image center. The vectors are positions in the source annotation, global image and original PNG. All four corners are transformed and enclosed with an axis-aligned rectangle. Translation uses torchvision's rounded pixels. Numeric checks validate inverse points. An inverse axis-aligned rectangle after a rotation can be larger than the input rectangle. Bounding boxes never determine the crop or center selection.

All reviewed PNGs have dimensions 912 × 1520. Source sizes vary. The example overlays show that scaling alone cannot establish provenance. Treat stretch, centered contain, centered cover and side reflection as review hypotheses. If the original conversion cropped by image, use authenticated development-specific matrices. Stop supervised experiments if the transform is unknown. Numerical invertibility cannot prove anatomical alignment. Any lost or clipped lesion masks its entire view for the affected update. The pipeline logs lost and clipped counts separately. The retained native PNG is the highest available detail. No interpolation reconstructs the original DICOM.

## Architecture

```mermaid
flowchart LR
  CC[CC global] --> E[Shared encoder]
  ML[MLO global] --> E
  E --> G[Per-view global pooling]
  E --> X[Optional 4 × 4 cross-view tokens]
  E --> M[Stride 16 spatial features]
  M --> A[Attention logits]
  A --> S[Soft spatial pooling]
  M --> S
  A --> K[Predicted centers and inverse geometry]
  K --> P[Native PNG patches]
  P --> L[Shared CNN or local encoder]
  G --> J[Ordered paired fusion]
  S --> J
  L --> J
  X --> J
  Age[Age and missingness] --> J
  J --> B[Five BI-RADS logits]
  J --> T[Four density logits]
  A --> R[Masked auxiliary loss]
  Labels[Valid box union] --> R
```

The shared encoder batches both views of each breast. A 1×1 projection, GroupNorm, GELU and 1×1 head predict one spatial logit per stride-16 cell. With logit $a_i$ and feature $f_i$ at cell $i$, context is $\sum_i \operatorname{softmax}(a)_i f_i$. Thus classification trains the map even when the detached top-k operation has no derivative. Scores are mapped back to native pixel centers. Centers outside PNG bounds, blank patches and redundant boxes are skipped. The default extracts one 256-square crop per view. NMS uses patch IoU 0.3. Valid patch representations are averaged. Failure yields a zero local vector. A dispersion penalty and validation spread check discourage flat heatmaps but cannot establish meaningful localization.

Swin V2 global plus ConvNeXt local is the advanced hybrid option. Global-only screening uses normalized, learned projections and a per-feature sigmoid gate. Cross-view attention compresses the spatial map to 16 tokens per image, with position embeddings, projection to 256 dimensions, four heads, one residual interaction, dropout 0.2 and layer normalization. Each CC query attends only to its own MLO keys and values, and vice versa. Cached tokens are taken before cross-view interaction.

## Objective and evaluation

Let task $t$ denote BI-RADS or density, $y_i$ its zero-based target, $p_{ik}$ its softmax probability for class $k$, $m_i$ a valid-label mask and $w_k$ the train-only inverse frequency normalized to mean one over present classes. For a complete accumulation window,

$$L_t=-\frac{\sum_i m_i w_{y_i}\log p_{i,y_i}}{\sum_i m_i w_{y_i}}.$$

Empty denominators contribute zero. Summing microbatch numerators with the full window denominator avoids giving sparse batches disproportionate influence. The ordinal term is

$$L_{ord}=\frac{1}{4N}\sum_{i:m_i=1}\sum_{j=0}^3\left(\sum_{k=0}^j p_{ik}-\mathbf{1}[y_i\le j]\right)^2,$$

where $N$ counts valid BI-RADS labels. Five ordered probabilities remain available. For a supervised view, rasterize the union of valid boxes at logit resolution. Average softplus of negative logits inside and positive logits outside separately, then average these two terms. $L_{loc}$ averages across annotated views. Background within such views is a weak contrast assumption and may contain unlabeled findings.

$$L=L_B+L_D+0.2 I_{sup}L_{loc}+0.1 I_{ord}L_{ord}.$$

The indicators select box supervision and ordinal learning. P2 enables localization only. L1 adds the ordinal term to its matched classifier. For L2 substitute class-balanced focal loss for weighted BI-RADS cross entropy. Multiply negative log probability by (1 − p)² and the training-only effective-number weight (1 − β)/(1 − βⁿ), β = 0.999. Normalize by the sum of eligible weights. All coefficients are starting hypotheses. No oversampling is combined with class weighting.

The primary metric is mean per-class F1 over supported BI-RADS classes. Accuracy, balanced accuracy, precision, recall, weighted F1, one-vs-rest ROC areas and average precision, quadratic kappa, class-index MAE, multiclass Brier sum and 15-bin confidence ECE supplement confusion counts. Missing support yields undefined metrics. The grouped argmax and the 0.5 threshold on P(4)+P(5) have separate operating points. Both use the same continuous score for ROC and PR areas. Optional five-fold GroupKFold chooses a probability threshold maximizing F1 on the other validation studies. Report this cross-fitted operating point separately. Checkpoint selection on these studies still limits independence.

Pointing accuracy counts annotated images whose first accepted center lands inside a box. Top-k recall counts lesions containing any accepted center. Patch coverage counts lesion centers within the union of patches. Mean best patch IoU reflects crop size as well as localization. These metrics exclude unannotated images.

Paired resampling aligns sample and study identifiers, masks and truths. Draw 2,000 replacement samples of whole studies for percentile intervals, dropping unsupported-class replicates and reporting their valid count. The two-sided cluster swap test and Holm correction use BI-RADS Macro F1, with separate exploratory and confirmation families. Class 3–5 recalls have paired intervals. A bootstrap interval measures validation sampling variation conditional on fitted weights. Seed means and sample standard deviations measure training variation. Exploratory selection can be optimistic. Final independent testing remains locked.

## Primary sources

- [Nguyen et al., VinDr-Mammo dataset and annotation documentation](https://physionet.org/content/vindr-mammo/1.0.0/)
- [Liu et al., A ConvNet for the 2020s](https://arxiv.org/abs/2201.03545)
- [Woo et al., ConvNeXt V2](https://arxiv.org/abs/2301.00808)
- [Liu et al., Swin Transformer V2](https://arxiv.org/abs/2111.09883)
- [Shen et al., An interpretable classifier for high-resolution breast cancer screening images utilizing weakly supervised localization](https://arxiv.org/abs/2002.07613)
- [Hou et al., Squared Earth Mover’s Distance-based Loss](https://arxiv.org/abs/1611.05916)

These sources motivate design choices. Published scores from different label groupings, reference standards, units, splits or metric definitions cannot be taken as matched comparisons.
