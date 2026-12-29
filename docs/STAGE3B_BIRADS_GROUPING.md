# BI-RADS grouping and retrospective validation

The rationale combines management-oriented groups from [Dang et al.](STAGE3B_REFERENCES.md) with retention of the difficult third category. Category 3 remains distinct from both reassuring findings and findings warranting further investigation. The target is a radiological assessment. Pathology confirmation is unavailable here.

|Source category|birads_5class|birads_3class|Group|
|---|---|---|---|
|1, 2|0, 1|0|Routine / Negative–Benign|
|3|2|1|Probably Benign / Short-Interval Follow-up|
|4, 5|3, 4|2|Suspicious / Highly Suspicious|
|Missing, invalid or masked|−1|−1|Excluded from this task|

Retain `birads_original`, the validity masks and the four density labels. One missing outcome does not remove the other. Method A maps the maximum probability category through g = (0,0,1,2,2). With a five-way count matrix C and one-hot mapping matrix M, grouped counts equal Mᵀ C M. Method B takes argmax of (p₁+p₂, p₃, p₄+p₅), where pᵢ is the original class probability. A confusion matrix cannot reconstruct B.

## Newly calculated retrospective results

|Historical validation checkpoint|A Macro F1|B Macro F1|
|---|---:|---:|
|Stage 1 ConvNeXt-Tiny 42|.53949|.53164|
|A0|.53757|unavailable in aggregate|
|A1|.50136|unavailable|
|A2|.49307|unavailable|
|B2|.53836|unavailable|
|B3|.51659|unavailable|
|P0|.43191|unavailable|
|P0-R1|.44630|unavailable|
|P0-R2|.45703|unavailable|

Stage 1 predictions matched the receipt SHA, accepted study/sample assignments, class labels, masks and argmax. Grouped rows (routine, follow-up, suspicious) for A are [1344,78,7], [48,18,5], [31,14,26]. For B they are [1374,48,7], [54,12,5], [32,13,26]. Summing probabilities reduced follow-up hits from 18 to 12 at this checkpoint. These are retrospective mappings of a five-class classifier. No direct three-class fit has been observed. T0 predefines B for selection and records A. Only matched runs support controlled comparisons.
