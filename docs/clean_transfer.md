# Clean Stage 2 transfer and local model recovery

Start in the [new notebook](../notebooks/Sanvia_Stage2_Clean_Transfer.ipynb) with CHECK and training disabled. Use a private Colab session. Keep all private configuration, evidence, predictions, weights and notebook outputs out of version control. [Project status](PROJECT_STATUS.md) tracks decisions and open gates.

## Experiment registry

All cells use training seed 42. The target is the reviewed V2 development split with training-only fitted parameters and paired CC and MLO views at 384 pixels. Each adapted cell has its own source training followed by target fine-tuning.

| Backbone | ImageNet reference | Sequential | Multi-dataset |
|---|---|---|---|
| ConvNeXt-Tiny | EXP-01 | EXP-02 | EXP-03 |
| Swin-V2-T | EXP-04 | EXP-05 | EXP-06 |
| ResNet50 | EXP-07 | EXP-08 | EXP-09 |

The three references are conditional imports. The six adapted results are pending. A failed import blocks training. There is no automatic baseline rerun. Use the historical selection solely to authenticate the earlier data and protocol. ResNet50 was added as a reference after viewing results, outside the historical two-model shortlist. Seed 42 was also chosen after reviewing the results. All comparisons are conditional on that seed.

## Checks and operation

Use the mode selector in the first cell, then run all cells. The public notebook fetches training code at `9b3ed870bd40109d511114408da33814bc5600bf` even when the branch advances. It checks a combined fingerprint for the reviewed archive and acceptance file in MyDrive. No private YAML or manual hashes are needed in Colab. The private CLI configuration remains supported.

1. CHECK displays the three-seed Stage 1 ranking from the pinned selection. On a CPU build differing from the archive, this is only a summary. Choose a compatible GPU runtime for reference verification.
2. Match the reviewed manifest, split, fitted parameters, preprocessing, augmentation, models, training settings, source revision and runtime versions. Verify the 24-run index, three completion records, initialization metadata, histories, label masks, study pairs and probabilities. Recompute validation metrics. The recorded ImageNet tensor hash is checked against the actual weights when constructing models. Only backbone tensors transfer. Target heads, fusion and age parameters use the same initialization across the new arms. No historical digest of the initial heads is available.
3. METADATA checks source annotations and filenames. STORAGE runs a local capacity and I/O check. Both work on CPU. AUDIT explicitly rechecks the full reviewed inventory with the matching archived builds. These modes are independent. PILOT and FULL reuse the earlier full scan, verify the pinned metadata and check source bytes on access. Unused files can change undetected. Investigate mismatches before retrying.
4. PILOT runs six source-only trials and downloads timings only. FULL requires separate approval. For either approved mode, enable START_TRAINING and confirm the mode-specific prompt. The notebook checks the old and current policy identities before setting the scope. It uses FP32 source training, enables fast input only for FULL and leaves fast compute off. PRIVATE_BACKUP is off by default. Enabling it requires explicit approval to write weights and validation rows to Drive.
5. Run FULL with the approved configuration and unchanged revision. The registry is saved as `experiment_registry.json`. Verified completed arms are reused. Source exports remain separate from the target models. Each new target saves its best complete classifier to `target/vindr_best_model.pt`, plus metadata, history, predictions and a checksummed completion record. Preserve the work directory through delivery.

## Full source schedule

The current FULL design replaces the equal 72-update allocation after feasibility checks and before the first full run. Both strategies draw exactly the same sample sequence within each source at seed 42. Each update has two microbatches of eight in FP32. The eight initial updates per source train its heads with a frozen encoder.

| Source in sequential order | Frozen | Unfrozen | Total | Draws |
|---|---:|---:|---:|---:|
| CBIS-DDSM | 8 | 96 | 104 | 1,664 |
| CMMD | 8 | 72 | 80 | 1,280 |
| INbreast | 8 | 24 | 32 | 512 |
| Per model and strategy | 24 | 192 | 216 | 3,456 |

The allocation improves distinct training coverage at a fixed update count, at the cost of fewer passes over INbreast. Image counts can differ across budgets because sources have different numbers of projections. Coverage alone cannot establish convergence. Sequential starts with several tasks, then learns from breast-level pathology, then finishes with BI-RADS and density tasks closest to the target. The final source may have a disproportionate effect. Joint training shuffles homogeneous updates within the frozen and unfrozen phases. The strategies differ in optimizer resets, learning-rate progression and validation work. Both have 14 validation events and 27 optimizer checkpoint writes. Validation covers sources seen so far in sequential and all sources in joint.

Each completed stage transfers the verified final state. Sequential uses steps 104, 80 and 32 at the three transitions. Joint uses step 216. A validation winner during the joint warm-up could still be the initial encoder. The external best checkpoint and its scores therefore serve only as diagnostics. Each stage records `best.json`, `best_validation.json`, `transfer.json` and `final_validation.json`. The forgetting matrix uses endpoint scores. Re-entry verifies the last optimizer boundary, its identity and tensor finiteness. Only the final encoder enters target initialization. The target best-epoch rule and complete classifier packaging are unchanged.

## Validation and selection

The ranking score is the mean of BI-RADS and density macro F1 at the best validation epoch. Each backbone has two transfer contrasts against ImageNet and one sequential minus joint contrast. The 2,000 paired bootstrap draws resample whole studies, keeping both breasts together. The independent resampling RNG does not add training runs. Intervals are nominal 95% intervals and do not measure training variability. Single-run SD is unavailable. Interpret repeated validation comparisons as exploratory. The argmax BI-RADS 4 or 5 grouping measures radiological suspicion, without a pathology claim.

The existing gates in [the configuration](../configs/stage2/default.yaml) apply before ranking eligible arms. They cover score gain, task regressions, minority recall, agreement, overfitting and the paired interval. If neither adaptation qualifies, the reference remains selected. A high raw score alone does not establish eligibility. Review guard failures in `comparison/selection_report.json`. Keep the official test locked throughout.

## Saving the three models on a computer

Review [storage, interrupted updates and optional private backup](stage2_storage.md) before starting.

The notebook uses temporary storage under `/content/SANVIA_Transfer_Work`. Rolling checkpoints survive a process restart only while these files remain available. A runtime reset can erase all local files. Before FULL, measure free space for caches, optimizer state, six target runs, source exports, model copies and the ZIP. The configured minimum free space is only a lower bound. Plan private durable storage before splitting work across runtimes.

After FULL, the notebook requests a browser download of one private ZIP. Allow the download, keep the displayed SHA-256 separately, and verify the local copy before leaving Colab. Rerun just the last code cell to download again. No model is uploaded to GitHub. The ZIP contains a manifest, model packages and aggregate comparison reports. It excludes images, individual predictions and optimizer state.

- `stage3_handoff/<backbone>-42-<strategy>.sanvia` contains the selected complete classifier, tensors for both heads, fusion and optional age path, architecture, preprocessing, class order, best epoch, scores and provenance.
- `score_only/` preserves a different highest-scoring model when available. `adapted_only/` preserves the best newly trained model when neither of the other entries includes it. The manifest identifies all three roles without duplicating weights.
- If an archived winner lacks its original checkpoint, the manifest records BLOCKED and the download is partial. Never substitute a source encoder or a historical 224-pixel model. Restore the exact clean `best.pt` under `/content/sanvia_clean_work/<protocol>/<backbone>/42/` and use EXPORT with training disabled and the same private backup setting in the original runtime. Recovery requires its original digest, epoch, score and a successful validation replay. Scores and predictions cannot recreate weights.

On the receiving machine, install the recorded revision with compatible dependencies. From the checkout, verify the original ZIP offline before extracting it into a private directory.

```sh
python scripts/verify_stage3.py PATH_TO_ZIP EXPECTED_SHA256
```

The verifier reads each package on CPU, checks tensor shapes, types, finite values and the two outputs on synthetic inputs. An incomplete handoff fails verification. Load a verified selected model from the extracted directory with the same revision.

```python
from pathlib import Path
from sanvia.utils.io import load_json
from sanvia.stage2.portable import load_classifier

root = Path("stage3_handoff")
manifest = load_json(root / "manifest.json")
if not manifest["complete"]:
    raise ValueError("Incomplete research handoff")
choice = manifest["classifiers"]["ConvNeXt-Tiny"]
model, metadata = load_classifier(root / choice["file"], choice["sha256"])
```

Use the recorded input normalization, CC then MLO view order and fitted two-value age encoding. Keep the verified ZIP and a separate private backup. Stage 3 research use requires a separate selection review. These artifacts have no clinical deployment authorization.
