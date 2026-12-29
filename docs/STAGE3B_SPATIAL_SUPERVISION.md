# Spatial supervision and quarantine

The independent audit notebook, Mammo-CLIP conversion code and reference CSV show why direct DICOM scaling is unreliable after image-specific cropping. Join only reviewed development views. Match study, series, side, view and dimensions. Infer a shared per-image crop from reference transformations and reject inconsistent crops or disagreement. A candidate is a proposal. Training eligibility requires independent conversion records with trusted checksum or reproducible original development DICOM evidence, compatible PNG geometry and explicit review. Do not use a validation outcome to select the crop.

|Replay of development metadata|Boxes|
|---|---:|
|Candidate only|1442|
|Inconsistent crop|72|
|Review whole image|62|
|Outside or invalid PNG|55|
|Invalid source|30|

The 1168 training candidates occupy 955 images. The 274 validation candidates occupy 232 images. Median center shift is 309.18 PNG pixels. Only 111/1442 direct-resize centers land inside the proposed boxes. **Zero images independently verified in this replay.** Keep all candidates quarantined. No automatic approval follows from the figures or a successful CPU check.

Recover by reviewing a trusted per-image conversion ledger or exact source conversion, checking crop conflicts at image level and reprojecting all findings together. Resolve source coordinates and edge truncation with provenance. Preserve classification samples with unresolved boxes. Re-run `SPATIAL_AUDIT`, inspect verified training overlays privately, and explicitly supply the review digest. S2 requires at least one eligible training view. A new crop, source or evidence digest requires a new check. Spatial evidence stays outside global experiment identities.

For supervised images only, average positive softplus(−h) in target cells and softplus(h) outside, each with half weight, where h is a predicted heatmap logit. Normalize over verified views and scale by .2. No valid images gives zero spatial loss. Validation boxes are for localization scoring only. Use pointing hits, center coverage, Top-K recall and best patch IoU with denominators. Classification and patch selection always use predicted attention.

Future work could evaluate a YOLO detector on independently verified development annotations with image-level isolation and lesion-wise recall at fixed false positives per image. Compare saliency, attention and occlusion with reader annotations and perturbation controls. Heatmaps are hypotheses about evidence. Any later report generation needs provenance, uncertainty and human review.
