# Masked spatial supervision

P0 uses the supplied PNG and P1 adds a conservative crop as an ablation. Compare removed area, foreground retention, fallback counts and box retention by side, view and split before adopting P1. Foreground is an intensity proxy. The crop uses only image pixels. See [annotation validation](STAGE3_ANNOTATION_VALIDATION.md) for sample evidence and access controls.

## Activation

1. Run CHECK then SPATIAL_AUDIT on a private CPU runtime with P2. Record the evidence and inspect the six panels, including rejected images. Preserve the audit report in private Stage 3 results.
2. Leave APPROVE_SPATIAL_ALIGNMENT false unless provenance, coverage, exclusions, original overlays and model masks have been reviewed. Only after review, set the flag and copy the exact review_id to ALIGNMENT_TOKEN. Changed source, ledger, protocol, matrix, staged checksum or preprocessing requires fresh verification. No automatic approval exists.
3. Benchmark P2 only after this review. Run P2 and the matched P3 and P2_K3 arms individually with explicit training authorization. Keep P0 available independently of alignment.

## Semantics

Original coordinates map once through the verified source crop into PNG space. Preprocessing applies only the optional additional P1 crop, orientation and rounded letterbox. Training adds its sampled affine. The mask encloses all four transformed corners at stride 16. Deterministic clipping excludes that view. Augmentation loss or clipping also removes the whole view from that update. Other views and both independently valid classification tasks remain eligible.

For eligible training views, average the mean positive and negative softplus terms on the union mask, then divide the summed contributions by the eligible view count across the full accumulation window. A zero count produces zero localization gradient. Outside-box contrast is a weak annotation assumption. Missing lesions are possible even after review. Training history reports actual supervised view and lesion counts plus augmentation losses and clipping. Validation never contributes a localization gradient or training denominator.

Only predictions choose regions. Validation reports the first accepted attention point inside any lesion, lesions hit by any of K points, lesion centers covered by patches and mean best patch IoU. Image coverage counts views with at least one covered lesion. Report both levels and category and size strata. Size uses fractions of PNG area below 1%, 1% to below 5%, and at least 5%. Multi-category labels retain the source combination. Empty denominators are undefined.

EXPORT displays predicted attention, selected native proposals and, for CNN global branches, Grad-CAM for the predicted BI-RADS logit. Verified reference rectangles appear only as evaluation overlays. Proposal IoU depends on patch size. Neither an attention peak nor a gradient map establishes object detection. YOLO remains a separate future stage.
