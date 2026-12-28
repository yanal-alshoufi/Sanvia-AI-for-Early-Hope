# VinDr annotation validation · v1

## Inputs and boundaries

Use an authorized private VinDr workspace. Keep the original tables and reviewed V2 bundle read-only. Follow [VinDr access conditions](https://physionet.org/content/vindr-mammo/1.0.0/). The [reference conversion](https://github.com/batmanlab/Mammo-CLIP/blob/0d68563352c06784400080e140ae3d447e779283/src/preprocessing/preprocess_image_to_png_vindr.py) removes five pixels per side, handles MONOCHROME1, scales to 8-bit, extracts the longest non-constant column and row regions and uses area interpolation to 912 × 1520. The crop varies by image.

The [reference CSV](https://github.com/batmanlab/Mammo-CLIP/blob/0d68563352c06784400080e140ae3d447e779283/src/codebase/data_csv/vindr_detection_v1_folds.csv) has SHA-256 `4ee88b1a61c19bc12d12cf259a6b79a478d84f933aba0cb6824d0939fef45f29`. Set LOCAL_CSV to an exact private copy for offline use. The network request is fixed and carries no local identifiers. File-level hashes cover the entire input. Only retained V2 development records enter the join. No official test labels enter the analysis.

Study, series, normalized image ID, laterality, view, source width and height must agree. All four original edges must agree within 0.01 pixels. One source lesion must have a unique match. Width and height ratios determine each hypothesized crop extent. Offsets come from the low edges. Require near-integer parameters within 0.01 pixels, a valid five-pixel margin, reprojection error below 0.01 PNG pixels and agreement across all lesions in the view. Quarantine ambiguous, incomplete or conflicting views.

## Reproduced metadata audit

The reviewed 6,316 train and 1,571 validation breasts contain 15,774 views. The original notebook's numerical audit reproduced the following counts. Independent verification requires a second source of geometry.

| Queue | Records | Independently verified | Remaining | Evidence |
|---|---:|---:|---:|---|
| Candidate only | 1,442 | 0 | 1,442 | Numerically consistent in 1,187 images. No conversion evidence available |
| Inconsistent crop | 72 | 0 | 72 | 45 lack a common crop, 14 disagree on reprojection, 13 belong to views failing bounds |
| Review whole image | 62 | 0 | 62 | 30 share out-of-crop views, 17 share invalid source views, 15 share inconsistent projections |
| Outside or invalid PNG | 55 | 0 | 55 | 39 lack a shared crop, 12 belong to views failing bounds, 4 share inconsistent projections |
| Invalid source | 30 | 0 | 30 | Invalid original edges cannot establish a lesion extent |

The reasons describe the first blocking condition per view. No questionable box was clipped or substituted. No DICOM or trusted conversion ledger was available for this replay. All 219 questionable records remain quarantined. The median direct-resize center displacement was 309.18 PNG pixels and just 111 of 1,442 direct centers fell inside their corresponding candidate boxes.

| Side and view | Train boxes / images | Validation boxes / images | Sampled train views | P1 fallbacks | Candidate boxes retained |
|---|---:|---:|---:|---:|---:|
| Left CC | 282 / 232 | 57 / 51 | 7 | 3 | 7 / 7 |
| Left MLO | 325 / 269 | 71 / 62 | 9 | 3 | 14 / 14 |
| Right CC | 256 / 210 | 61 / 51 | 7 | 5 | 10 / 10 |
| Right MLO | 305 / 244 | 85 / 68 | 9 | 5 | 8 / 8 |

All 32 sampled training PNGs passed SHA-256 and shape checks. Six-panel comparisons were rendered locally. The seed-42 sample covered 10 single-lesion and 22 multiple-lesion views, all five queues, both sides and projections, varied finding combinations, size groups and peripheral findings. On that stratified sample, P1 removed 0% of pixels, retained 100% of threshold foreground and lost or clipped zero candidate boxes in every group. The other 16 views also retained full bounds after margin expansion. These are descriptive sample measurements. Full development crop metrics and human alignment review remain outstanding.

## Reproduction and recovery

Use BOX_PROJECTION = "mammo_clip_verified". CHECK regenerates the private content-addressed manifest in the runtime under SANVIA_Stage3_Work/private/vindr-mammo-clip-v1. Inspect the original row, reference, corrected edges, bounds, errors, matrices and rejection or evidence for each lesion and image. The manifest binds reviewed expected hashes. SPATIAL_AUDIT checks actual PNG bytes and dimensions when staging. The model mapping and inverse are kept separately in private geometry.json.

- For authorized DICOM replay, point DICOM_ROOT at the private directory containing study folders and image files ending in .dicom. A local pydicom decoder may be needed. Require identical reconstructed pixels. Tied longest runs cannot be represented by a single crop and are rejected.
- Alternatively supply CONVERSION_RECORDS and its independently established CONVERSION_SHA256. The JSON maps development image IDs to objects with source_wh [width,height], bounds [left,top,right,bottom] in original pixel edges, png_sha256 and a nonempty provenance citation. Verify the ledger's origin before trusting its digest. Never derive it from these candidates. A mismatched replay cannot authorize the image.
- A validated external crop can reproject a valid source lesion even if the published resized coordinates fail. Keep the original category and residual. Every lesion must fit without clipping. Invalid source rows need authoritative source corrections and a new review.
- Use SPATIAL_AUDIT on CPU with P2 and the chosen preprocessing. Review the private panels and versioned report. The QA mask and illustrative patch can include unverified hypotheses. They never flow into training. Review IDs identify reports only. Explicit approval and independently verified training views are both required.
