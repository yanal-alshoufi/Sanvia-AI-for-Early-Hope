# Current Stage 2 entry point

Use the [clean three-backbone protocol](clean_transfer.md) on this branch. The two-backbone design, fresh baseline training and initialization-only export below document the historical experiment. Keep the existing source and V2 audit procedures for reference.

---

# Supervised cross-dataset transfer for SANVIA

Stage 2 asks whether supervision from external mammography collections improves two backbones on the held-out VinDr **validation** studies. Each selected backbone gets three target initializations for each seed. All three arms use one derived clean VinDr split and its train-only fits with the Stage 1 architecture and training settings.

| Arm | Initialization used for target training |
|---|---|
| Matched baseline | The exact torchvision ImageNet weight enum recorded in Stage 1 |
| Sequential | The selected checkpoint after CBIS-DDSM, CMMD, then INbreast by default |
| Multi-dataset | The selected joint checkpoint from homogeneous, quota-balanced source batches |

Starting external training from ImageNet isolates external supervision. Starting from a VinDr-fine-tuned checkpoint would introduce target supervision before the intervention. Stage 1 checkpoints and validation summaries document the historical selection. Stage 1 logs its weight enum even for a run with pretraining disabled, and its prediction CSV omits probabilities. Stage 2 reproduces a fresh baseline at each evaluated seed. The clean assignments and new training-only fits stay fixed across target training seeds.

## Installation and first run

Run these commands from a checkout of the feature branch, using Python 3.10 or newer and compatible PyTorch/torchvision wheels. CPU verification used Python 3.12 and PyTorch 2.8.0 CPU.

```bash
git clone --branch stage2-domain-adaptation https://github.com/yanal-alshoufi/Sanvia-AI-for-Early-Hope.git
cd Sanvia-AI-for-Early-Hope
python -m venv .venv
source .venv/bin/activate
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[stage2,dev]'
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 sanvia-stage2 smoke-test --output /tmp/sanvia-stage2
```

For GPU execution, install the PyTorch and torchvision build appropriate for your CUDA runtime. The smoke command generates small synthetic DICOM and PNG collections in its output directory. Its designated fixture backbones, random initialization, small resolution and recorded scores are for software verification only. The notebook and CLI share the same research runner.

## Colab audit before training

Open [the Stage 2 notebook](../notebooks/Sanvia_Stage2_Domain_Adaptation.ipynb) from `stage2-domain-adaptation` in a CPU runtime. Run sections 1–4. Leave `MODE="AUDIT"`, `START_TRAINING=False`, `ACCEPTED_TARGET=None` and `ACCEPTED_AUDIT=None`. Stop for [clean target review](#clean-target-review) before running sections 5–8. The normal Drive mount follows the existing shortcut. Keep reports, image correspondence, aliases and notebook outputs private. No second account mount or dataset download is needed.

Section 1 uses a clean feature checkout, fast-forwards it if possible and never resets edits. If another branch has uncommitted work, keep it intact and set `SANVIA_STAGE2_REPO` to a separate clean checkout. Confirm the printed revision. Section 2 installs the editable package, including readers for XLS and XLSX plus test-only xlwt for preflight. Section 3 exposes the paths and an optional private YAML override. The default code checkout is temporary. The datasets and persistent outputs below are relative to `/content/drive/MyDrive`.

| Input | Location |
|---|---|
| Checkout | `/content/SANVIA_Stage2_Clean` |
| Stage 1 reports, manifests, splits, preprocessing and checkpoints | `VnDir_Mammo/sanvia_outputs` |
| VinDr images | `VnDir_Mammo/images/images_png` |
| Shared source shortcut | `Sanvia_Domain_Adabtion_Datasets` |
| Private outputs | `SANVIA_Stage2_Outputs` |

With the current branch checked out, the equivalent Colab cells are

```python
from google.colab import drive
drive.mount("/content/drive")
%cd /content/SANVIA_Stage2_Clean
!git branch --show-current
!git rev-parse HEAD
%pip install -q -e ".[stage2,dev]"
```

```python
import subprocess, sys
cli = [sys.executable, "-m", "sanvia.stage2.cli"]
subprocess.run([*cli, "review-target", "--device", "cpu"], check=True)
# For an existing scan supply --config with target_scan_id to review-target above.
# After the checks below put the effective target_id in private YAML under accepted_target.
subprocess.run([*cli, "audit", "--device", "cpu", "--config", "/content/reviewed.private.yaml"], check=True)
```

A nonzero exit is expected if CMMD has no independently verified image-to-side file. Inspect the printed private audit directory even after failure. The notebook catches this error to display the reports. Allow time for all linked full source images and eligible target PNGs to be read. Keep Drive mounted and use a single writer.

### Original target evidence

The reader verifies `reports/{resolved_config.yaml,selection_decision.json,reproducibility_report.json}`, `manifests/{png_image_manifest.csv,dataset_manifest.json}`, all three study CSVs, `split_summary.json`, `age_report.json`, `final_sample_manifest.csv`, `preprocessing/fitted_preprocessing.json` and each selected run's resolved configuration, summary, predictions and trusted best checkpoint. Preserve the original paths inside saved artifacts. Use the separate image root for relocation.

[stage1_reference.yaml](../configs/stage2/stage1_reference.yaml) contains acceptance assertions supplied for the historical snapshot. Actual metrics, run IDs and input sizes come from the validated artifacts. The reader checks both task scores and their mean to six decimal places. It recomputes the study split identity and counts the original files. Expect split `split-d2d42a3c7075`, seed 42, 3,200 / 800 / 1,000 studies and 6,399 / 1,599 / 2,000 samples in train / validation / official test order. Official test IDs and existing hashes are for integrity only. No official test images are read or loaded. Do not edit the reference to clear a disagreement. Restore the matching snapshot. Use only trusted historical checkpoints. [VinDr-Mammo access](https://physionet.org/content/vindr-mammo/1.0.0/)

### Clean target review

The historical run contains cross-partition byte matches. Its validation estimates may reflect leakage. EfficientNetV2-S and ResNet50 remain the historically selected pair for this experiment. Their ranking **has not been independently revalidated across all six backbones on the clean split**. Selection on earlier validation data can still introduce bias. Report historical metrics separately. Estimate adaptation gains only from fresh paired clean ImageNet runs for the same backbone and seed.

Section 4 derives a private candidate under `<output>/target_integrity/vindr-clean-v2/<scan_id>/`. The strict direct reader rejects a cross-split fingerprint. The remediation path authenticates the original studies, sample rows, PNG index and selection. It groups every referenced SHA-256 across all three partitions before excluding anything. Every implicated train or validation study loses both breasts and all its eligible projections, even if only one view matched. This removes the risk that related views survive the exclusion. No reassignment, replenishment, relabeling or resplitting occurs. The official study assignments and sample records remain intact. Historical statistics and checkpoint identities are verified against the original development records only.

#### How the second pass works

A file SHA-256 identifies the bytes. A shape-aware SHA-256 of the decoded float32 grayscale image also detects lossless re-encoding. Either kind of exact match across development partitions excludes **all implicated studies**. Image and study identifiers cannot rule out leakage. The same image and study ID pair appearing twice in the eligible development data blocks publication. Within a partition the scanner preserves matching projections as evidence for the [label review](#within-partition-label-review). A distinct identifier alone cannot establish that two observations are independent.

A 64-bit difference hash (dHash) records the signs of horizontal changes on a 9 × 8 thumbnail. Similar breast outlines and backgrounds can produce the same bits. For every train/validation pair in a shared bucket, the scanner verifies the file bytes, resizes the grayscale images to 256 × 256 with bilinear interpolation, and calculates the absolute Pearson correlation of the flattened arrays, rounded to eight decimal places. This check is insensitive to a global change of intensity scale or offset. It uses no labels, predictions or performance results. Only one bucket's descriptors need to remain in memory. No thumbnails or image copies are written.

A score of at least 0.98 or an undefined score quarantines both studies as a precaution. A third study sharing a bucket is excluded only if it independently meets an exclusion rule. A lower score records a screened similarity. The cutoff is an engineering heuristic without independent sensitivity or specificity estimates on VinDr. It can overexclude images sharing background and miss translated or cropped copies. Inspect borderline scores and unusual exclusions before accepting. Resolve any questionable match before accepting the target. The scanner repeats the split checks and requires a recorded clearance for every remaining cross-partition dHash pair. Read or verification failures block the review.

#### Within-partition label review

**Reuse the existing V2 folder.** On a fresh CPU runtime use the same paths and `MODE="AUDIT"`. Leave `ACCEPTED_TARGET=None`, `ACCEPTED_AUDIT=None`, `FRESH_TARGET_SCAN=False` and `START_TRAINING=False`. Section 3 uses a single completed V2 scan as input, including one from `09fd035`. When more than one exists, set `TARGET_SCAN_ID` to the intended 64-character folder name. The CLI takes `target_scan_id` in the private YAML supplied to `review-target`. A scan ID authorizes no downstream action on changed data.

The original V2 files and their checksums remain the image evidence. For within-split exact duplicates, section 4 adds one compact `label_review.json` to that folder. It records the sample-level changes, the effective split and dataset fingerprints, counts, preprocessing fits and the effective target ID. No second image tree, full sample CSV or version folder is needed. The effective manifest is the verified scan CSV with these deterministic decisions applied. Use the benchmark loader for the resulting rows. Importing the scan CSV alone would include superseded labels.

- Pair studies only within a partition by file or decoded pixel SHA-256, matching laterality and projection. Require identical side coverage and either all views or three out of four views shared. Inspect the remaining exposure in a three-view match. This rule limits duplicate weighting and can discard one distinct exposure. It cannot establish patient identity. A single shared projection, incompatible sides or views, non-pair groups, overlapping pairs and conflicting known ages block use.
- Choose one study per pair before considering labels. Prefer a recorded age when age processing is enabled and verified. Break ties by lexicographic study ID. Retain both sides of the chosen study where eligible. For each breast, only use a task if both records have valid, agreeing encoded labels. Mask and clear disputed targets in memory and omit a breast with no usable task. The historical CSV is never edited. Official test rows are unchanged.
- Refit on retained training data only. Count age once per study and compute weights from each task's valid labels. Apply the masks to training, validation and paired comparisons for every arm. Report per-task denominators and class-specific reductions separately for training and validation. Agreement between duplicate records does not establish clinical ground truth.
- Reopening rehashes the development projections belonging to both members of the matched studies. It reconstructs the effective rows and checks the decision file. The source audit retains all scan fingerprints, including those of suppressed rows. The old scan ID cannot approve the adjusted dataset. An earlier source audit cannot approve the changed protocol.

**Review checklist**

1. Confirm the historical evidence in `historical_stage1.json` against the reference above. Inspect `duplicate_conflicts.json` privately. Each group records the digest, partition, study, breast, side, view, image, relative path and verification result. Check both commits and parent checksums. Only development files have observed hashes. The official test comparison is limited to stored hashes, so it cannot detect re-encoded test copies.
2. Reconcile the following independent observations. These are expectations pending verification. The analysis reported 19,996 references, zero invalid SHA-256 values, 104 groups (60 train/test, 28 train/validation, 16 validation/test), 208 unique images, 54 studies and 106 breast samples. Expect 132 affected development image verifications and 15,996 total development image verifications.

   | Partition | Directly affected images | Affected studies | Directly affected samples | Expected studies after byte exclusions |
   |---|---:|---:|---:|---:|
   | Train | 88 | 23 | 45 | 3,177 |
   | Validation | 44 | 12 | 23 | 788 |
   | Official test | 76 | 19 | 38 | 1,000 |

3. Reconcile `exclusions.json` with `assignments.json` and `final_sample_manifest.csv`. Verify all 35 expected development studies have been excluded, account for any additional exclusions in `secondary_screen` and confirm the official 2,000 samples are unchanged. Record the image-screen counts from `review.json` and final counts from the effective review displayed in section 4. Whole-study exclusions can remove additional unaffected samples. Check `dataset_manifest.json` for the derived split ID, dataset ID, manifest hash and parent lineage.
4. Require zero `verification_failures`, `repeated_identity_records`, `secondary_screen.remaining_cross_split_exact_groups` and `secondary_screen.unresolved_pairs`. In `duplicate_conflicts.json`, inspect the initial `conflicts`, pre-screen `secondary_screen.candidate_groups`, per-pair scores and exclusions under `secondary_screen.pairs`, then `decisions` and `retained_candidates`. Section 4 lists precautionary matches and the ten highest scores below the cutoff. Use the zero-based `pair_index` to find each record in `secondary_screen.pairs`. The same pair may occur under multiple hash types. `development_integrity.json` covers the projections retained by the image screen, including those later omitted in the label review. A failed attempt leaves a private `attempt-*/blocked.json` and available diagnostics. Investigate discrepancies and restore damaged inputs from a verified archive. Never edit historical data or use a blocked attempt as a review.
5. Check `label_review.json → fitted` when present, otherwise `fitted_preprocessing.json`. Only retained training observations contribute to the global intensity window when configured, age median and scaling (once per study when enabled), and masked class weights. Dtype scaling has no learned window. The clean fits apply unchanged to validation and all three arms.
6. If all checks agree, copy the full `target_id` displayed in section 4 (from `label_review.json` when present, otherwise `review.json`) into `ACCEPTED_TARGET` in section 3. Rerun sections 3–4 to verify and reuse the exact reviewed bundle. Then run sections 5–8 with training disabled. Preserve this target ID for all subsequent runs. The separate source audit ID only becomes available after successful source checks. A changed target invalidates source audit reuse. Keep inputs immutable within a session.

### Reusing a target review on Drive

- **Blocked on candidates at b7b86b7** — Open a fresh CPU runtime, keep the same Drive paths and run sections 1–4 with both IDs unset and `FRESH_TARGET_SCAN=False`. The v2 scanner can read compatible v1 partial batches after checking provenance, checksums and current file hashes. It leaves v1 files intact. Even with a full pixel cache, expect Drive reads for development SHA-256 verification, the second pass and any required window fitting. An accepted v2 review replays the recorded pair scores without decoding those images again.
- **Completed v1 review on 5a10d6c or b7b86b7** — Let section 4 finish. Preserve the full successful review directory. After private review, open the updated notebook in a fresh runtime, set the same output and input roots and paste the original `target_id` into `ACCEPTED_TARGET` before section 4. Only b7b86b7 supports partial batches. Historical reviews replay their original policy and identity. The automatic scan selection in section 3 is limited to V2.
- **First scan** — Three threads read development projections concurrently. Progress and estimated time appear every 128 files. Set `TARGET_WORKERS` (`target_workers` in YAML) between 1 and 8. Reduce it if memory or Drive throttling becomes an issue. Throughput depends on Drive, image sizes and CPU. No GPU is required.
- **Interrupted scan** — Leave both IDs unset and rerun with the same code, inputs and output. Private batches under `target_integrity/vindr-clean-v2/partial/` store checksummed metadata, including pixel fingerprints. Before reusing a completed batch the scanner checks the current bytes against the original SHA-256. It decodes unfinished projections and repeats candidate screening. A partial scan cannot authorize an audit or training.
- **Reviewed snapshot** — Set `accepted_target` in YAML or `ACCEPTED_TARGET` in section 3. The reader checks the effective review ID, all file digests, compatible scanner code, historical artifacts and original assignments. It reconstructs the exclusions and checks all duplicate groups against the reviewed evidence. It reuses the pinned intensity window, recomputes label weights and age parameters, and requires identical output fingerprints. The original scanner commit stays in the review. Current execution code and verification mode are recorded separately. Source auditing and its independent acceptance gate remain in force.
- **Live images** — Reopening checks retained paths and file sizes and rehashes all excluded development projections. Counts of verified projections in the review refer to the initial scan. A same-size replacement of a retained PNG can pass this early metadata check. Training and validation hash the bytes every time the image is read and decode that exact buffer only after a match. A changed image stops loading before use. No test image is opened. Drive metadata, original checkpoints and external source verification can still take time.
- **Full independent rescan** — In AUDIT clear `TARGET_SCAN_ID` and both acceptance IDs and set `FRESH_TARGET_SCAN=True` (`fresh_target_scan: true` in YAML). This bypasses partial results, reads development files again and verifies the new evidence. Restore False before accepting. Resolve any disagreement with the original release before proceeding. Never edit an existing review to make it pass.

### Source progress and recovery in section 5

Keep the CPU runtime and the reviewed `ACCEPTED_TARGET`. A V2 acceptance from `685094d` is compatible. The reader reconstructs the original target review, checks the files and compares the full decision record. Updated source code gets its own private audit directory. An older job has no source batch files to resume. Let it finish if it is running and inspect section 6 before starting a new session. Avoid concurrent writers.

The default `SOURCE_WORKERS = 3` in section 3 (`source_workers` in YAML) overlaps folder listing, file reads and decoding. Use 1–2 for limited RAM or Drive throttling. The allowed range is 1–8. Each worker can hold a full-resolution image and intermediate arrays. Change this value independently of `TARGET_WORKERS`. Rerun sections 3–5 after changing it. Worker count does not change source splits or the source audit ID.

During discovery the total is unknown. The log shows the number of raster files found and a count of known folders still to examine. Annotation linkage can include many rows for one image. Integrity checks count unique linked full images, including quarantined cases. Read the per-source percentage, throughput and ETA for the **current file pass**. Waiting messages indicate outstanding reads or decodes. Reports, subsequent sources, and cross-dataset checks take additional time. An image pass at 100% can still be followed by a blocked audit.

- The private `audits/<key>/<source>/partial/` directory contains checksummed JSON records for successful batches of up to 64 files. These contain pixel fingerprints and image metadata. No pixels are stored by the batch cache. Reports and optional previews stay private.
- On interruption rerun section 5 with the same inputs, or sections 1–5 in a fresh CPU session with the same output and target ID. The next run repeats discovery and linkage. Compatible batches skip pixel decoding only after verifying SHA-256 against the current source bytes and any correspondence digest. Failed batches are retried. A digest mismatch blocks the audit. Inspect the release before changing its version. To discard invalid partial evidence, archive only the affected partial directory privately outside the audit tree while no writer is active and rerun.
- Existing successful audits still verify the file list, annotation hashes and every inventoried image on reopening. Inspect section 6 even on `BLOCKED`. A partial batch or a completed file pass cannot authorize training. Leave `START_TRAINING=False` and `ACCEPTED_AUDIT=None` during review.

### Source linkage and review

Use [default.yaml](../configs/stage2/default.yaml) for exact names. Paths under `annotations` are relative to each root or the CMMD metadata root. Explicit `layout: dicom` plus original annotations retains the earlier DICOM readers. Legacy CLI overrides supplying annotations without a layout select those readers. Disable any raster-only options when using an original release. BCDR-FM and BCDR-DM remain disabled.

**CBIS-DDSM.** Inspect all four case tables (calc train/test 1,546/326 and mass train/test 1,318/378), dicom_info (10,237 × 38) and meta (6,775 × 9). The adapter resolves a case reference against distinct full-image directory and SeriesInstanceUID indexes. It requires one candidate in their union and verifies that the specific JPEG exists. Inspect `uid_relationships`, `case_uid_matches`, per-row reference, directory, series and available meta UID counts. Crop and ROI descriptions never enter the full-image index. The adapter checks available patient, partition, side and view evidence and retains lesion rows and both density spellings. Mixed pathology is masked by default. Positive-only findings have no inferred negatives. An official test patient cannot enter development. A patient in both official partitions is quarantined in full. [TCIA collection](https://www.cancerimagingarchive.net/collection/cbis-ddsm/)

For `cbis-jpeg-v1` only, a blank `dicom_info.csv` description can be resolved from exactly one `meta.csv` series. Require matching study and series UIDs, MG modality in both tables, the exact JPEG in its series directory, and matching counts in the series table, image rows and inventory. A full series must contain one image. Its filename-style PatientID must match the case patient, side and projection, and the case reference must confirm finding, partition and both UIDs. Two-file crop or ROI series stay excluded as derivatives because their series description cannot identify the individual file type. Unknown nonempty descriptions, ambiguous joins and contradictions block the audit. Review `meta_resolutions` and `linkage_events.csv` privately. Count full JPEGs separately from lesion rows and keep the source's official test cases out of development.

**CMMD.** Check the 5,202 description rows, 1,872 clinical rows, 1,775 unique patients/studies/series and NBIA histogram (949 two-image and 826 four-image patients). The description filename prefix must match ID and the remaining basename must resolve uniquely under `cmmd_png/<ID>`. The class directory, reported side, diagnosis, number of files and numerical filenames provide no image-level supervision. The clinical table is indexed by original patient and side. Verify 30 discordant bilateral patients and the three inconsistent side keys affecting six PNGs. Those side conflicts stay quarantined. TOMPEI has 2,601 breast records and 2,450 BI-RADS entries on the imaging diagnosis worksheet. Its classifications (including Normal and Invisible), density, BI-RADS, notes and exclusion information stay separate from original pathology. The diagnosis table is retained privately. Exclusions are withheld. The optional TOMPEI tasks are disabled by default.

**Optional CMMD pixel replay in section 6E.** In a private AUDIT session, finish and seal the whole original queue in 6D. Keep training off and the audit unaccepted. Put the sealed ID in `SOURCE_REVIEW_ID`, keep the accepted target, and reopen the same audit in 6B after sections 1–4 if using a new session. Set `RUN_CMMD_REPLAY=True` and keep `CMMD_LIMIT=8` initially. The deterministic sample alternates two- and four-image studies. It is a feasibility check. Review its evidence before explicitly setting the limit to `None` to process the remainder.

The helper requests the public CMMD catalogue and selected public series UIDs from the [TCIA NBIA API](https://nbia.cancerimagingarchive.net/nbia-api/services/v1/getSeries?Collection=CMMD&format=json). Follow the [collection terms and citation guidance](https://www.cancerimagingarchive.net/collection/cmmd/). It sends no PNGs, clinical tables or local study identifiers. The full run may download several GB. It reads each ZIP in memory. It compares patient, study, series and count against NBIA and the audited PNG inventory. Only studies held solely for missing laterality can enter. TCIA collision groups, clinical discrepancies, exact pairs and reviewer holds stay excluded. The DICOM must supply consistent identifiers, unique SOPs, image laterality and supported SCT view codes. Unexpected metadata or a failed download stops the pass. Investigate and resume from the last complete study. Never resolve a conflict using file order or clinical labels.

CMMD originals must be unsigned, single-frame, single-channel MONOCHROME2 with matching allocated and stored bits (8 or 16) and the expected high bit. PNG targets remain 8-bit. For 16-bit originals, localization uses float32 and reconstruction uses untruncated uint16 samples. Test only the crop maximum and, on retry, the full frame maximum as divisors. Record `source_bits=16` on these originals and report their count as `uint16_originals`. Reject unsupported formats and conflicting projection tags.

For each PNG and every DICOM in the study, check identity or propose integer crop sizes from periodic changes in the PNG's second differences. Template matching proposes offsets. The search is heuristic and may miss valid conversions. Each candidate must recreate **every decoded 8-bit pixel**. First divide the integer crop by its own maximum in float64, multiply by 255, truncate to uint8 and resize with OpenCV INTER_AREA. Only a PNG with zero hits gets a second search across every original in the same study. The second pass proposes extra sizes from individual spectral peaks and allows narrower crops. For 8-bit originals it tests global integer divisors from the crop maximum through the frame maximum, skipping scales that cannot reach the observed PNG peak even with one level of rounding. This bound only filters proposals. Acceptance still requires exact equality over the full output. Hits record the crop and divisor. Intermediate divisors also record both peaks. The counters `frame_peak_images` and `bounded_scale_images` count single hits using the higher full-frame maximum and an intermediate divisor respectively. Inspect `no_hit_images`, `ambiguous_images` and whole-study holds separately. If no original matched after the extended search, try additional width and height proposals given by rounded fractions of the PNG dimensions with denominators two through five. Such ratios can give weak spectral peaks. Test every original, preserving exact pixel equality. A tie remains unresolved. Never assign a leftover projection by elimination. Correlation, filename, image count and label agreement cannot establish a match. A study needs one exact candidate per PNG and one use per SOP. A missing or ambiguous result holds the entire study. Exact replay supports image linkage within the tested search and does not establish the original conversion history or cross-collection identity.

To resume, set `CMMD_REQUIRE_CACHED` to the number of consecutive completed studies from the beginning of the same selection. Set `CMMD_LIMIT=None` for the whole queue, or the same number as the required count to check reuse only. The public catalogue and the local PNGs are rechecked. If any original ZIP would be needed within that prefix the pass stops before fetching it. Further completed studies also reuse compatible evidence. The counter `cached_studies` includes saved holds. A successful replay alone never assigns labels.

To revisit an earlier miss from the 16-bit implementation without running the entire queue, set `CMMD_RETRY_INDICES` to the distinct one-based positions from that same sealed review, `CMMD_LIMIT=None` and `CMMD_REQUIRE_CACHED=0`. The original eligible order is reconstructed before filtering. A missing study record, changed PNG or record without a previous miss stops the targeted pass. Only zero-hit PNGs are retried. Recheck every original's digest and tags and preserve previous matches. A compatible retry supplement avoids another series download. The result counts cover the selected subset only. To verify the full cohort with no new series downloads, reset `CMMD_RETRY_INDICES=None` and require the full eligible study count as the cached prefix. This rechecks PNGs and cross-study SOP uniqueness. Independent mapping review and source audit are still required.

Private study JSON files under `source_reviews/<context>/cmmd_replay/<protocol>/` record the file and pixel hashes, DICOM file digests, SOPs, tags, crop evidence and missed or ambiguous candidates. The protocol binds the review, implementation and library versions. Repeating the same pass verifies PNG bytes and cached evidence before reusing completed studies without fetching their image ZIPs. Compatible records from commits `634c85a`, `5d327a7`, `51b2d45` and `4c73fe6` remain immutable. A separate `*.frame-peak.json` file binds retry evidence to the prior study checksum and current implementation. The first retry of a saved miss checks every re-fetched DICOM hash and tag against the saved originals. Current fresh studies reuse the in-memory series for both searches. An already completed study or a valid supplement requires no image ZIP. Resuming still rechecks the local PNGs and retrieves the public series index. Cached results alone cannot detect changes to an archive under the same UIDs. Keep evidence private. Inspect the replayed crops, source tags and unmatched studies independently before issuing any correspondence. Section 6E never exports a CSV or accepts a source audit. Use a new CMMD version and re-audit all three sources after the independent review. Keep the same accepted target and sealed decisions for unchanged image identities.

A stem such as `1-4` can suggest SeriesNumber (0020,0011) and InstanceNumber (0020,0013) within a known patient, study and series. Verify any such hypothesis against SOPInstanceUID (0008,0018) from independent image linkage. Numbers repeat across studies, and ZIP filenames may reflect export order. Never derive laterality, view or pathology from a filename. Keep the PNG SHA-256, SOP and DICOM tags together in private evidence. Resolve any numbering conflicts before relying on a naming convention.

**Colab cache verification in section 6F.** Replay folders include the exact decoder versions. A new Colab kernel can select a different protocol even when the review and every existing file are unchanged. For evidence created with OpenCV 4.14.0, NumPy 2.4.6, pydicom 3.0.2 and the replay implementation from `4812cfd`, run sections 1–4 and 6B with the sealed review ID. Leave 6E off. In 6F set the expected study and image counts from the eligible queue, then enable `VERIFY_CMMD_CACHE`. The helper installs the pinned headless OpenCV wheel and any different required NumPy or pydicom version into temporary storage in a separate Python process. It checks the imported versions and replay source digest, reopens the target and source review, and uses the same positive value for the study limit and the required cached prefix. Local PNGs and the public series catalogue are read again. No DICOM series download is allowed. A changed kernel, a blank protocol folder or a lost Drive mount is never a reason to edit a protocol file, change version strings or clear the prefix protection.

Check that the selected total equals the eligible queue size in the progress log before citing a full-cohort result. A smaller requested prefix only verifies that range. The result is evidence for clinical review. No correspondence CSV, source acceptance or training is produced.

**Clinical review in section 6G.** After verifying the entire eligible queue with 6F, keep the same kernel, target and sealed review. Enable `REVIEW_CMMD_CLINICAL`. The helper checks the clinical, NBIA and TOMPEI workbook hashes against the saved audit, reconstructs eligibility with the previous patient holds, and reads the compatible 6F JSON records and linked supplements. It checks study membership, PNG hashes recorded in the inventory, unique SOPs, original DICOM tags and complete CC/MLO pairs. It relies on 6F for pixel verification. It does not fetch or read projections.

Read the cross-tabulation by original clinical class and TOMPEI imaging class. A missing pathology row stays missing. Normal can include a benign lesion without a visible imaging location. Invisible can retain malignant pathology. The whole-study review column covers side coverage differences, explicit reversal notes, incompatible class combinations and imaging findings without corresponding pathology. The impact table counts breast keys by clinical class, including any unmatched keys. TOMPEI Exclusion is counted separately by breast and study. Check the private in-memory `cmmd_clinical["issues"]` locally, including the `review` and `tompei` columns. Keep unresolved studies on hold and preserve all earlier exclusions. Never swap sides, infer a negative diagnosis or treat aggregate agreement as clearance. This descriptive report cannot authorize a mapping or a training run.

**Private correspondence draft in section 6H.** Review the complete 6G output first. The optional `PREPARE_CMMD_DRAFT` applies a conservative study-level policy. Retain all prior holds, then hold every study flagged in 6G and every study with a TOMPEI Exclusion on either side. The latter rule is deliberately more conservative than withholding just the marked breast. A study meeting several criteria counts once. The helper checks the full evidence again without opening images, compares the clinical report and, if supplied, checks exact membership against the session's exclusion plan. The draft includes both projections of each retained breast, including those without pathology. Unlabeled breasts receive no pathology label.

Inside the private source review directory, `cmmd_drafts/<draft_id>/` contains `correspondence.draft.csv` and `review.json`. The review file binds the policy, target, source inventory, sealed decisions, prior and clinical holds, merged study record hashes, pathology membership digest and CSV checksum. The draft ID hashes that review file's parsed content with the project's canonical configuration hash. The helper reconciles the serialized CSV by SOP against the original cached DICOM metadata, NBIA identifiers and PNG inventory. The CSV has a candidate reference in place of the required production evidence field. Keep both files private. A repeated run checks existing content and stops on unexpected changes.

For independent review, resolve each candidate reference relative to the private `cmmd_replay` directory. Check the corresponding base record and any linked supplements against the merged record hash, the PNG identity and the unique DICOM match. Confirm laterality and projection from the matched SOP, complete CC/MLO membership and exclusion of all held patients. Preserve the review record and unresolved holds. The automatic checks alone cannot establish independent approval. Do not rename the candidate column or point the runner at the draft. Only a separately reviewed mapping may be supplied to a new source audit. Leave `ACCEPTED_AUDIT` empty and training off.

**Independent technical reconciliation in section 6I.** A second reader in `scripts/check_cmmd_draft.py` checks an existing draft without invoking the writer. Restore the original unmapped, unaccepted AUDIT in sections 1–4 and reopen the sealed review in 6B. Use the original 6H output for both `DRAFT_ID` and `DRAFT_CSV_SHA256`. Set `CHECK_CMMD_DRAFT=True` in 6I. This check needs the original audit, workbook files, draft and cached evidence. It does not require a new transfer from TCIA or a repeat of 6E–6H.

The reader checks the two pinned fingerprints, review lineage, inventory and workbook hashes. It derives study membership, rebuilds any linked retry records using their exact parents and compares the merged record hashes for every replayed study. It checks one match per image, SOP uniqueness, original side and view, complete CC and MLO coverage, both sets of holds, the labeled breast keys and every CSV field. A failed check leaves the files untouched. Investigate changes using the earlier artifacts, keeping the original pins.

A successful result verifies consistency with the saved evidence. The reader shares the metadata adapter and the evidence produced by 6F. It never decodes images or makes a new anatomical or clinical determination. A separate human reviewer should verify the provenance and matching method, inspect the image-to-SOP evidence and exclusions privately, check the treatment of missing and discordant labels and document the exact draft ID, CSV checksum, reviewer, decision and unresolved concerns. Keep the draft pending if that review is incomplete. A positive technical result cannot replace a human decision or approve a source audit.

**Optional self-review by a solo investigator in section 6J.** This is a visual quality check for documenting possible errors. It cannot fulfill the independent review requirement for CMMD. A solo investigator can document this limitation and leave the source audit pending. A study that omits CMMD would need a separately defined protocol, a fresh audit and matched baselines. Keep the original three-source experiment unchanged.

In a private notebook, run sections 1–4 with the reviewed target, sealed source review ID and original unmapped AUDIT settings. Leave training disabled. Go directly to 6J and supply the draft ID and CSV hash recorded at creation. Use a consistent pseudonym and enable the first cell. It derives the original audit directory from the sealed decisions, reruns the 6I technical checks on the saved records and constructs three queues. No new DICOM series are fetched. The previous holds outside the replay queue remain inaccessible. The second cell opens only the current study's CMMD PNGs after checking source paths and file hashes. Avoid saving notebook outputs and clear them before sharing. A preview is a private image even when it contains no identifiers in its caption.

- `sample` takes up to four studies per stratum in reproducible order by the hash of the draft ID and study owner. Strata are assigned once in priority order. They cover discordant bilateral clinical pathology, malignant pathology with an Invisible assessment, benign pathology with Normal, benign pathology with Benign, a missing clinical side and all other retained studies. Their sampling fractions differ. Do not estimate error rates or claim full review from this queue.
- `held` contains all studies held by the clinical policy, including TOMPEI exclusions. `retained` contains all kept studies, including the sample. Switching queues reuses decisions for the same draft and reviewer.
- Check both projections per displayed side. The left panel of a pair shows CC, the right shows MLO. L and R refer to recorded laterality. A blank clinical value is shown with a dash. Compare view layout, completeness and visible markers. Avoid inferring laterality from screen position or changing pathology based on a preview.
- Confirm visibility before entering a choice. Record no visible issue, flag for investigation or uncertain. Defer leaves a case pending. Reopen the second cell to resume or change queues. `cmmd_self.summary(SELF_SCOPE)` reports aggregate progress. These observations cannot modify study holds, labels, sealed votes or correspondence. Investigate flags separately before considering any new decision.

The tool stores one checksummed file per draft and reviewer in the private `cmmd_self_review` directory inside the source review. It records hashed case references, choices and UTC timestamps without writing image copies. Decisions are write-once for the same reviewer and draft. Keep this directory private. The training and approval paths do not consume these files.

**Required CMMD evidence for training.** Supply an independently reviewed private CSV using `CMMD_CORRESPONDENCE` in section 3 or `sources.CMMD.correspondence` in YAML. Relative paths resolve under the clinical metadata root. Its header is

```csv
patient_id,file,sha256,laterality,view,evidence,study_uid,series_uid,sop_uid
```

Use the original ID, PNG basename, lowercase SHA-256 of the exact file, verified L/R, CC/MLO or an empty view and a nonempty reference to a verified conversion record or an independently established image match. The last three UID columns are optional. Supplied study/series values must agree with NBIA, and SOPs must be unique. The audit can verify bytes, consistency and uniqueness. A reviewer must verify the evidence itself. Never create the mapping from description labels, image sequence, study identity or counts. The first audit's `file_integrity.csv` provides hashes for review. Omit unresolved images. With no verified sides the primary experiment stops. Corrected mappings require a new source version. A verified side with unknown view remains one image.

The two pixel-collision groups in [TCIA usage notes](https://www.cancerimagingarchive.net/collection/cmmd/) are audited and conservatively quarantined as entire groups regardless of PNG recompression. Pixel matches alone do not establish aliases. Supply documented aliases only via a separate private CSV `patient_id,canonical_id,evidence` and set `CMMD_ALIASES` or `sources.CMMD.aliases`. Use a canonical ID in the digest and flatten all chains. Aliases share partitions while retaining the original patient, study and side for clinical joins. To enable separately identifiable [TOMPEI](https://www.cancerimagingarchive.net/analysis-result/tompei-cmmd/) tasks for both strategies, use a new experiment name and re-audit with, for example,

```yaml
name: additional-radiology
sources:
  CMMD:
    version: cmmd-reviewed-v2
    correspondence: /private/verified-images.csv
    enable_tasks: [tompei_density, tompei_birads]
```

**INbreast.** Verify 410 PNGs, 410 unique crosswalk keys, 410 usable workbook keys, two non-image rows, 108 patient groups and zero unmatched files. Expect 203 CC, 206 MLO and one FB. The workbook, crosswalk and original filename must agree. In `inbreast-png-v1` only, accept the filename token `ML` for a projection documented as MLO by the workbook, crosswalk and academic view. Require the exact image, patient, MG and side tokens, matching academic side and `patient_side_view_match`. The existing left-side exception below requires academic right and `patient_match_side_conflict` for this filename form. This rule is specific to the export. True ML and MLO projections are distinct. Trace every resolution in `linkage_events.csv` and check `ml_resolutions`. Review image 20588308 as L/MLO with its academic disagreement retained. Native BI-RADS subdivisions stay distinct. The adapter never supplies missing ages. Each image, including FB, is an independent example with no invented study UID. Same-side views and acquisition month cannot establish an examination. See the [crosswalk source](https://github.com/IshaShah04/INBREAST_Project/blob/main/data/metadata.csv) and [academic supplement](https://openaccess.thecvf.com/content_CVPR_2019/supplemental/Zhang_Cascaded_Generative_and_CVPR_2019_supplemental.pdf).

### Rechecking a blocked source audit after a reader update

Restart Colab and rerun sections 1–4 in AUDIT mode with the existing reviewed target ID, `FRESH_TARGET_SCAN=False`, `ACCEPTED_AUDIT=None` and training off. Wait for target verification. Run sections 5–6 against the new source code. Keep earlier private reports intact. A metadata-only check against an earlier file inventory cannot verify the current files, recompute duplicates or establish eligible class counts. Recheck the root candidate table after the newly linked images enter the scan. A difference-hash match requires investigation even when the byte and decoded hashes differ. Leave the audit unaccepted if any issue remains, including missing CMMD evidence.

During section 5 check the release line before each source pixel scan. The configured release controls linkage even when progress uses the shorter collection name. For the documented exports, expect the following checks before quarantine. Differences require private investigation. These counts are not eligibility thresholds.

| Release | Linked full files | Unmatched files | Additional evidence |
|---|---:|---:|---|
| `cbis-jpeg-v1` | 3,103 | 0 | 3,568 case rows. Series metadata resolves 246 full images and 320 excluded derivatives. |
| `inbreast-png-v1` | 410 | 0 | 206 ML filename resolutions. Verify the view totals above. |

Section 6 reports candidate rows per check. For a given digest the root report records one representative matching target file per source image. For source-to-VinDr development difference hashes, the second table counts every possible image pair using the full development inventory. If two source files share a hash with three development files, review all six possible pairs. Inspect the matching digest in `vindr_development_integrity.csv` privately. The table excludes official VinDr test images. A candidate count does not establish duplicate identity or authorize an exclusion or acceptance decision.

### Private review of source similarity candidates

**Resume from saved evidence before spending time on another audit.** Use a private CPU session, restart after updating the checkout and run sections 1–4 in AUDIT mode. Keep the existing reviewed target ID, training disabled, both source IDs unset and the same source versions. Once the target is verified, jump directly to **6B**. Enter the old 24-character folder name from `audits/` in `REVIEW_FROM_AUDIT`. A blocked report can supply matching evidence. It cannot authorize training. The reader validates the source manifest fingerprints and compares the full saved VinDr development inventory with the verified target.

- With `PRIORITY_ONLY=True`, review current development exposure first. Priority 0 covers active VinDr validation matches and priority 1 covers other currently eligible matches. Set it to False and run 6B again to add the outstanding within-source and cross-collection comparisons. Scores resume from checksummed private batches. The complete report expands every matching dHash bucket into image pairs, including source-to-source matches when the same digest also occurs in VinDr. The compact root CSV contains representative matches only.
- The reader verifies each image SHA-256 before decoding and again on visual display. Only source images outside their official test partition and verified VinDr development images are eligible for display. No historical test image is decoded. Pixel arrays stay in memory. The private `source_reviews/<context>/` directory contains candidate metadata, numeric scores, queue and decisions. Avoid publishing notebook outputs, paths, identifiers or decisions. Do not share the session or edit the saved reports.
- In **6C**, enter a private reviewer code. The left and right projections share one PNG preview. Both keep the full field of view, aspect ratio and original orientation. The viewer scales brightness separately for each image. Inspect both sides before checking **Both images visible**. **Distinct** and **Hold** save immediately without a written note. The private `reason` field records the choice code (`visual_choice/distinct` or `visual_choice/quarantine`). Existing notes are preserved. Use **Reload** if needed. If the panel shows only text, set `STATIC_VIEW=True` and rerun only 6C. This sends the PNG directly to the notebook. Type **D** for distinct, **H** for hold or **S** to skip. D or H confirms visibility and saves immediately. Press Enter to pause without saving the current pair. Clear the private outputs before saving or sharing a notebook.
- For the entire scored queue, use `PRIORITY_ONLY=False` in 6B and `GROUPED_VIEW=True` in 6C. Pages reuse one reference A for up to three comparisons, each with its own blank choice. The pair tabs enlarge A and one other projection. Compare A with each image independently, confirm all are visible, and pick Distinct, Hold or Skip for each. Press **حفظ ومتابعة** to save and advance. No text entry is needed. If saving stops partway, rerun the cell to reload the saved decisions. A new page order after resuming is expected. Skips remain open until resolved, including any from a previous session. The reviewer can set `width=1` in the grouped call for two large images per page.
- Grouping changes presentation only. No choice is inferred from a score, from sharing an image, from another decision, or from an image already being excluded. The final pending count includes unscored and protected unresolved cases. An empty page queue alone cannot establish completion. Check the full count in 6D and seal a new snapshot after all decisions. Partial snapshots preserve work and cannot certify completion.
- Inspect both projections. Use regional anatomy and acquisition details, including possible mirroring, cropping or changes in contrast. Choose **Distinct** only when a competent reviewer can rule out a duplicate or repeat exposure. **Hold** conservatively excludes the entire source patient group on each source side of the pair. **Skip** leaves it pending. Never infer identity from label agreement or filenames. Scores, group identifiers and class prevalence alone cannot authorize release. The panel saves each decision and resumes at the remaining pairs. Keep the same input audit for the entire review. Closing the panel never seals or accepts a review.
- Pairs with insufficient foreground cannot receive a distinct decision. Test-only candidates remain closed to viewing. When documented precautionary source exclusion is warranted, use `source_review.decide(pair_id, "quarantine", REVIEWER_CODE, reason)` with the full pair ID from the queue. Exact file or decoded matches cannot receive either manual override. Hard source-to-target or cross-source matches still stop the audit. Within-source exact groups remain quarantined. Unresolved dHash pairs keep the affected within-source groups quarantined and block acceptance across sources or against VinDr.
- Use **6D** to inspect counts. Only after checking the evidence, set `SEAL_REVIEW=True` to obtain a content-addressed decision ID. It can describe partial work. Decisions are bound to the target and both image identities, group memberships, partitions, paths and hashes. The pinned review is independent of the source audit ID. After review set `SOURCE_REVIEW_ID` in section 3 and rerun sections 3–6 with `ACCEPTED_AUDIT=None`. A fresh source audit rechecks bytes, recomputes duplicate groups, rejects stale decisions and regenerates patient splits and label coverage. Review `all_similarity_pairs.json`, the updated class counts and the full checklist. Never use an earlier source audit ID after the decisions change. Target assignments and target preprocessing stay fixed.
- No source review can confer CMMD laterality. Section 6B can create a private **blank** correspondence worksheet once. Its keys and SHA-256 values are supplied for reconciliation only. Establish laterality from independent evidence such as a trusted conversion log or unique verified correspondence with original DICOM projections. Omit unresolved rows, retain the original worksheet, save the verified subset separately and version the changed CMMD release. Clinical labels and image order cannot establish correspondence.

**What the scores mean.** The screen estimates background using the border median on a 384-pixel square, uses absolute contrast and robust rescaling, crops a foreground box, then resizes to 192 × 192. Both native and horizontally reflected orientations are compared on eroded common foreground. Scores are Gaussian-window structural similarity (SSIM, sigma 1.5) and centered normalized cross-correlation (NCC) in the orientation with the higher sum. Support is the fraction of the normalized area used. Small support and constant regions return no score. This normalization is only an aid for ordering visual review. Shapes, framing, orientation and shared background can mislead both measures. Synthetic mirror and intensity controls test implementation behavior. They cannot establish clinical accuracy or a cutoff. The procedure does not change the previously reviewed target screening policy.

### Acceptance checklist

1. Review `audits/<key>/report.md`, root and source `critical_issues.json`, `linkage.json`, `inventory.csv`, `unmatched.csv` and original annotations. Reconcile every difference from the expected release totals above. Those totals are manual review checks. No unresolved schema, join, corruption or identity issue may remain.
2. Review `file_integrity.csv`, `duplicate_candidates.csv`, `excluded_samples.csv` and `vindr_development_integrity.csv`. File hashes and decoded float32 grayscale hashes (including shape) are SHA-256. Equal 64-bit difference hashes identify potential near duplicates. This screen can miss transformed copies and produce false positives. Hashes cover linked full images, including quarantined ones. Crops and masks are inventoried separately. Within a raster source all candidate patient groups are quarantined before splitting unless the private review above clears all implicated dHash-only pairs for that group. Unresolved cross-source and source-to-target candidates block acceptance. Within VinDr, only groups with the exact digest and membership covered by the accepted target review are allowed. All retained digests remain in the cross-collection index. Official test comparisons use existing file hashes only. Resolve issues in a documented new release without modifying originals or changing the target split. Anonymous IDs cannot prove cross-collection patient disjointness.
3. Verify `split_assignments.csv`, `accepted_samples.csv`, `task_labels.csv`, `missing_labels.csv` and `effective_coverage.csv`. Require one assignment per canonical patient, zero official test patients in development, defensible supervision and evaluable multiclass labels for every enabled source. CMMD requires both pathology classes in training and supported pathology validation. Review validation representativeness and sample size before accepting. No source is silently dropped.
4. Only a successful automatic audit writes the shared fingerprint map `accepted.json`. This alone cannot start training. Inspect `review.json` in the run directory and copy the reviewed `audit_id` to section 3 or private YAML. Training checks this ID, the versioned manifests, discovered file lists, annotation digests and linked image bytes on reopening. Keep inputs immutable during a session. Use a new `sources.<source>.version` and rerun AUDIT after changes.

### Budgets and modes

| Mode | Work |
|---|---|
| AUDIT | CPU verification, grouped source preparation and reports only |
| SMOKE | Synthetic CPU fixtures, one warm-up and one trainable update per source, six short target arms |
| PILOT | First seed, both selected backbones, one warm-up and two trainable updates per source per strategy, no target training |
| FULL | Original 8 warm-up and 64 trainable updates per source per strategy, then the matched target protocol at all configured seeds |

At the default 8 × 2 effective batch, FULL draws 128 warm-up and 1,024 trainable examples per source. This is a fixed comparison budget. It gives less than one trainable pass when the accepted training population exceeds 1,024 and repeated passes for small sources. Review actual `trainable_passes`, class coverage, pilot memory, throughput and validation behavior. For a separately preregistered exposure study, set per-source quotas to `ceil(desired_passes * n_train / effective_batch)` under `source_training.quotas` and give the study a separate name. Both arms share these quotas. Retain the primary settings for the original comparison. A pilot cannot establish convergence.

For the pilot, rerun sections 1–9 on GPU with both reviewed IDs, `MODE="PILOT"` and `START_TRAINING=True`. For the frozen full protocol set `MODE="FULL"` and run sections 1–20. Training checks the configurable GPU and storage minima. They are lower bounds. Reserve additional space for all optimizer checkpoints, model exports and cached resolutions. No pilot or smoke handoff is eligible. The fresh ImageNet tensor digest is checked across arms and restarts for each backbone and seed.

### Supervision and preprocessing

Verified examinations with one CC and one MLO for a side can form a pair. Single observations carry explicit projection fields and a view mask. The backbone processes only valid slots. Unknown and FB images use one computational slot without a CC designation. The Stage 1 target remains paired. [tasks.yaml](../configs/stage2/tasks.yaml) defines dataset-specific heads. Missing labels and unobserved findings are masked, unknown labels require review, and training-only class weights and gradient accumulation use valid labels. Source selection averages evaluable multiclass macro F1 within each source and then across sources. Positive-only recall cannot measure specificity and never selects a checkpoint.

Rendered grayscale PNG, JPEG and TIFF use unsigned dtype scaling, aspect-preserving letterboxing, the recorded input resolution and ImageNet normalization. Identical RGB channels can be collapsed. Constant ranges, unsupported channels, unreadable files and unsafe bit depths fail the audit. Augmentation is training-only. The optional local cache stores checksummed letterboxed floats keyed by source content, settings, resolution, torch version and preprocessing version. DICOMs retain the original modality/VOI, padding and polarity policy. Install a pydicom codec for the release if needed. No DICOM transforms are applied to rendered files.


## Execute and resume

Run from the repository root. The CLI defaults to AUDIT. First run the following commands with the default paths or a private YAML override in audit mode.

```bash
sanvia-stage2 review-target --device cpu
# Perform clean target review, then set accepted_target in the private file.
sanvia-stage2 plan --config /private/reviewed.yaml
sanvia-stage2 audit --device cpu --config /private/reviewed.yaml
```

After review create a private override outside Git with the same source settings used for AUDIT. An example for FULL is

```yaml
mode: full
accepted_target: '<reviewed target_id from target_integrity>'
accepted_audit: '<reviewed audit_id from review.json>'
cache: /content/sanvia_cache
sources:
  CMMD:
    correspondence: /private/verified-images.csv
    version: cmmd-reviewed-v2
```

Use exactly the paths and version that passed AUDIT. For PILOT use `mode: pilot` and `sanvia-stage2 run-all --config /private/pilot.yaml`. For FULL the steps are

```bash
sanvia-stage2 plan --config /private/stage2.yaml
sanvia-stage2 prepare --config /private/stage2.yaml
sanvia-stage2 train-sequential --config /private/stage2.yaml
sanvia-stage2 train-multi-dataset --config /private/stage2.yaml
sanvia-stage2 finetune-vindr --config /private/stage2.yaml
sanvia-stage2 evaluate --config /private/stage2.yaml
sanvia-stage2 compare --config /private/stage2.yaml
sanvia-stage2 export --config /private/stage2.yaml
```

`run-all` runs the primary pipeline in order. `evaluate` and `compare` use saved, checksum-verified validation predictions and the recorded target metrics. The optional `linear-probe` action trains separate linear BI-RADS and density heads on fixed concatenated view features and optional fitted age inputs. Run it after source training. Its files live in `linear_probe/` and are excluded from selection.

`source_training` controls source-only effective batch size (microbatch size × accumulation), fixed head-only and trainable updates, per-source fine-tuning quotas, cosine decay, separate learning rates, AMP, clipping, prefetching and workers. Per-backbone batch overrides use `batch_by_backbone`. Planned and observed optimizer steps, projected image counts, actual images, repeated samples and valid labels are exported. A positive `replay_fraction` schedules extra training-source updates in a separately configured sequential variant. Positive `l2sp` regularizes the encoder toward its initial weights. Neither is enabled in the primary benchmark. Sequential transitions restore the selected validation checkpoint and start a fresh optimizer. Joint training selects on the equal-dataset validation score. Matched intended quotas do not guarantee equal elapsed time or valid image counts.

Rerun the same command after interruption. Source recovery resumes at a committed optimizer update and restores its best-state reference, source draw positions, optimizer, scheduler, scaler and RNG. Target recovery resumes at an epoch boundary, including the shuffle-generator state. Stage 1 persistent-worker augmentation can yield different draws after restarting a multiworker target job. Exact multiworker target numerical replay is unverified. Set a new configuration and record its identity if resource limits require a change. Full and pilot training run the repository's regression suite once per verified test/code fingerprint. Diagnostic logs and private partial checkpoints remain on disk after errors.

## Reporting and research handoff

```text
<output>/target_integrity/vindr-clean-v2/<scan_id>/   private target review and clean manifest
<output>/audits/<key>/<source>/   private inventories, labels, exclusions, splits, hashes
<output>/<mode>/<name>/<benchmark-key>/
  review.json                     review ID and projected per-source exposure
  <backbone>/<seed>/<strategy>/
    source/<stage>/               selected and last source checkpoints
    source/                       budgets, trajectories, forgetting, pre-target export
    target/                       complete target model, post-target encoder, last state,
                                  held-out predictions, metrics, lineage and plots
    linear_probe/                 optional frozen-feature evaluation
  comparison/                     seed results, class changes, intervals, decisions
  tracking/                       MLflow SQLite, artifacts, optional local DVC storage
  stage3_handoff/                 full-mode research candidates
  reproducibility_report.json
```

The primary score is the mean of BI-RADS and density macro F1 with Stage 1 class ordering. The existing evaluator excludes unsupported ground-truth classes from macro F1 and records undefined per-class metrics and AUC. Source/target stage selection only uses validation. Optional paired bootstrap samples whole studies with replacement; the same study multiplicities apply to each pair. Per-seed deltas, mean, standard deviation and class-level changes accompany the comparison. Relative gain is undefined for a zero baseline score.

The policy evaluates each backbone independently. A strategy needs positive mean improvement above the configured threshold, adequate BI-RADS performance relative to the best, acceptable per-seed task/QWK/minority recall changes and a bounded overfit gap. Missing guard metrics disqualify that adaptation. With bootstrap enabled, every compared seed must have a positive lower confidence bound. Eligible strategies rank by mean score, then lower seed dispersion and configured default arm priority (sequential first). Otherwise select ImageNet. The representative seed is closest to the selected arm's mean score, with smaller seed breaking a tie.

The handoff directory contains portable verified **pre-VinDr** feature backbones, specifications, research model cards, checksums and selection lineage. This preserves a source-only initialization for future target experiments. Fine-tuned target encoders are separate alternative artifacts. Load a handoff independently:

```python
from pathlib import Path
from sanvia.stage2.export import load_export

encoder = load_export(Path("/private/benchmark/stage3_handoff/<backbone>/backbone.pt"))
encoder.eval()
```

## MLOps and troubleshooting

Stage 2 uses the local `SANVIA_Stage2_Domain_Adaptation` MLflow experiment with per-arm parents and source/target child runs. A filesystem lock serializes writers to an output root. Use one Colab runtime per Google Drive output root because distributed Drive lock semantics depend on the mounted filesystem. Local files remain available if tracking fails; inspect `mlflow_failure.json`. Full-mode registration uses the `research_candidate` alias. These are research artifacts without clinical validation.

Optional DVC uses its own private Git/DVC workspace and local remote under the benchmark output. It stages only the compact accepted source hash references. Image hashes verify bytes. Restoring a reference file cannot restore a medical image. Keep all authorized clinical material, validation records and per-sample reports in private storage with appropriate access controls.

For a missing Stage 1 artifact, restore the original run directory with its reports and per-run YAML. For a changed sample or split hash, retrieve the corresponding snapshot. For unknown labels or view conflicts, inspect the original release and use a documented mapping. For compressed DICOM failures install a compatible decoder and rerun the audit. The runner records available bytes for the output and cache filesystems and checks the configurable minimum_free_gib bound. For missing space select a suitable private volume. To debug a failed preflight inspect `preflight.log`. In a read-only environment set `DVC_SITE_CACHE_DIR` to a writable directory. Details of executed checks and remaining real-data validation are in [the implementation ledger](stage2_implementation_status.md).
