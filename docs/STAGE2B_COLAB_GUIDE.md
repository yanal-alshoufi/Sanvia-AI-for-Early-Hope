# Stage 2B | Colab guide

[Open the notebook in Colab](https://colab.research.google.com/github/yanal-alshoufi/Sanvia-AI-for-Early-Hope/blob/stage2b-adaptation-comparison/notebooks/Sanvia_Stage2B_Adaptation_Comparison.ipynb). Use a new private session. **First select CHECK, keep all approval flags off and choose Runtime → Run all.** Mount the same MyDrive used for the accepted review. Avoid sharing executed copies.

## FP16 quick start

The v2 notebook defaults to `PRECISION = "fp16"` and derives `RECONSTRUCTED_GROUP = True`. It uses CUDA autocast and dynamic gradient scaling. A Tesla T4 supports this path. Swin-V2-T keeps shifted-window attention in FP32 for stability in all arms. Set UNITS_PER_HOUR to the current Colab rate. The displayed 1.32 is an editable estimate. The rate affects reporting only.

1. On a new runtime run CHECK. Expect the message that historical predictions are excluded. Evidence for the original split and preprocessing is still checked. Keep HISTORICAL empty.
2. Use PILOT with EXPERIMENTS set to ["A2"] and ALLOW_REAL_TRAINING true. A pilot can run before A0. It performs nine source updates and no VinDr fit. Verify SOURCE_COMPLETE, finite losses, gradient norms, loss scale and retries. Optionally repeat for the other methods. The test lock stays on in every mode.
3. Choose REBUILD_A0 with ConvNeXt-Tiny. This separately approved target fit starts from ImageNet, runs up to 24 epochs and has zero source updates. Keep the same REPEAT, packages and precision throughout. If the VM may disappear, approve private backup for A0 and the subsequent arms. Local results are lost on VM deletion.
4. Set EXPERIMENTS to ["A1", "A2", "B2", "B3"] and select FULL_SCREENING. The matching A0 must verify first. Restore the original arms and approval flags when resuming. ANALYZE and EXPORT require both training and backup off.
5. Only after selection, run REBUILD_A0 once per secondary backbone. Then use CONFIRM_WINNER with BACKBONE set back to ConvNeXt-Tiny. Keep FP16 throughout.

Keep the original FP32 experiment available by choosing `PRECISION = "fp32"` and the imported group. Historical 216-update comparisons require that group. Old checkpoints remain in their original folders and require their original checkout. An old notebook can only fetch its original training tree if that revision is checked out.

## Required evidence

- The existing `SANVIA_Stage1_Clean_Expanded/<protocol>` archive must contain the pinned protocol, selection, completion records, histories, initializations, metrics and predictions. The clean reference pin is bd307cc. The matching selection and CMMD acceptance file must be unique.
- Preserve `SANVIA_Stage2_Outputs/CMMD_Audit_*/SANVIA_ACCEPTED_AUDIT_*.json`, its evidence tree, the V2 label review, sealed decisions, original Stage 1 outputs and reviewed source mounts. The loader uses the prior configuration and [historical path conventions](../configs/stage2/default.yaml). Do not invent mappings or substitute a public release.
- The notebook verifies the new code and test tree before installation. It installs the project with its existing stage2 and dev extras. Use a fresh runtime after changing revisions. Keep the revision, package versions, GPU model and repeat identifier from STATUS for recovery. In the FP32 imported group a different torch or torchvision build can give a metadata-only CHECK. Look for **Verified reference** before treating A0 as available. A0 weight availability means the original digest matched. It grants no deployment authorization.
- CHECK can take time. It reconstructs historical evidence and rechecks affected development images. It cannot certify every mounted file. Run AUDIT on the unchanged release before using it and after any mismatch. Inspect the counts and class support. Never edit an acceptance record to pass a check.

## Controls

Change the central cell, then run all cells in order. Keep seed 42, one precision per group, 600 source updates, 24 maximum target epochs and the test lock. No mode accepts official test access.

| MODE | Action | Training flag |
|---|---|---|
| CHECK | Replay evidence, show package compatibility, source pairing and architecture | False |
| AUDIT | Include current source discovery and full historical source byte verification | False |
| STORAGE | Compute exact eligible cache count and working space plan | False |
| BENCHMARK | Build caches where feasible, qualify source loaders, time random-weight probes | False |
| PILOT | Short source-only rehearsal, separate namespace | True |
| FULL_SCREENING | Verified matched A0 and selected pending source and target fits | True |
| STATUS | Inspect local and private status without model fitting or data verification | False |
| ANALYZE | Recheck lineage, compute paired validation contrasts and decision | False |
| EXPORT | Repeat analysis and download aggregate reports | False |
| CONFIRM_WINNER | Recompute screening decision and fit only the qualifying method on both other architectures | True |
| REBUILD_A0 | Isolated matched ImageNet target reconstruction | True |

Set ALLOW_REAL_TRAINING only in a training mode. To copy private states to Drive, also set ALLOW_PRIVATE_BACKUP and type `APPROVED PRIVATE BACKUP` at the separate prompt. The training prompt requires the exact corresponding phrase below. Empty or old Stage 2 phrases stop the run. A fresh approved session runs the checkout test suite before any real fit.

| Mode | Phrase |
|---|---|
| PILOT | `START SANVIA STAGE2B PILOT 42` |
| FULL_SCREENING | `START SANVIA STAGE2B FULL 42` |
| CONFIRM_WINNER | `START SANVIA STAGE2B CONFIRMATION 42` |
| REBUILD_A0 | `START SANVIA STAGE2B REBUILD A0 42` |

## Practical sequence

1. Verify CHECK, AUDIT and STORAGE. Use BENCHMARK on candidate hardware. Enter the observed compute-unit rate per hour if known. The optional compilation probe is off. Full fits create one reusable pre-augmentation cache for all selected arms in the invocation. Separate invocations rebuild it. See [performance notes](STAGE2B_PERFORMANCE.md).
2. Run a pilot before screening. To run just A2, use `EXPERIMENTS = ["A2"]`. To continue with all pending work, restore the four default IDs. B3 is blocked if approved correspondence cannot produce independent positive pairs. Investigate the evidence. Do not substitute another A2.
3. Leave RESUME true to recover. Compare the durable step against the latest local step. STATUS does not transfer weights. A fresh repetition needs a distinct REPEAT such as `rep02`. Keep the default for the primary analysis. See [recovery](STAGE2B_RECOVERY.md).
4. Set both flags false for ANALYZE or EXPORT. These modes do not require GPU computation. They require the same packages as the run. Only in the imported FP32 group, to supply older budget evidence, set HISTORICAL entries keyed by `Sequential216` or `Multi216`. Each value is a pair of the private historical target directory and a separately trusted SHA-256 of its target_complete.json. The sibling source folder needs the completion, encoder metadata and actual_budget records. Only authenticated 9b3ed87 results with matching identities enter the analysis. Omit an unavailable arm. The historical score table will remain empty if no records qualify.
5. If the matrix is complete and a method passes, review all gates before enabling CONFIRM_WINNER. Keep BACKBONE set to ConvNeXt-Tiny for this command. For subsequent ANALYZE or EXPORT select the desired secondary backbone. Retain each negative result. A screening winner is not a production decision.
6. For an optional separate FP32 reconstruction if predictions are unavailable or the historical builds cannot be used, keep the pinned selection and source evidence, choose a new REPEAT, set RECONSTRUCTED_GROUP true and explicitly run REBUILD_A0. The group remains separate throughout all modes. Reconstruct the corresponding secondary A0s separately before confirmation in that group. No historical budget import is permitted in this group. Missing or changed identity evidence still blocks reconstruction.

## Outputs and local development

The aggregate folder contains report.md, research.json, machine-readable tables, PNGs and SVGs. The ZIP contains only that folder. Do not share raw outputs, STATUS, checkpoint directories, notebook logs, private configuration or patient-level CSV files. Record the private run key and checkout separately.

For a CPU-only development check with matching torch and torchvision installed, run from the project root.

```sh
python -m pip install -e '.[stage2,dev]'
python -m compileall -q src tests scripts
ruff check src tests scripts
ruff format --check src tests scripts
DVC_SITE_CACHE_DIR=/tmp/sanvia-dvc python -m pytest -q
python -m pytest -q tests/stage2b
python -m sanvia.stage2b status
```

The synthetic tests use small generated images and random encoders, 600 source updates per arm, shortened two-epoch targets and separate controlled decision fixtures. No network download of model weights or real dataset is needed. The local notebook smoke test runs all cells outside Colab without mounting Drive.
