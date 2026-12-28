# SANVIA · Stage 3

[Open Stage 3 in Google Colab](https://colab.research.google.com/github/yanal-alshoufi/Sanvia-AI-for-Early-Hope/blob/stage3-sanvia-architecture/notebooks/Sanvia_Stage3_Architecture.ipynb) · [دليل التشغيل](docs/STAGE3_COLAB_GUIDE.md) · [Verification ledger](docs/STAGE3_IMPLEMENTATION_STATUS.md)

[Corrective workflow](docs/STAGE3_CORRECTIONS.md) · [Spatial supervision](docs/STAGE3_SPATIAL_SUPERVISION.md) · [Annotation evidence](docs/STAGE3_ANNOTATION_VALIDATION.md)

Start with **CHECK** in a private runtime. The paired CC/MLO study uses only reviewed VinDr development data. P0 is the first matched reference. Never approve lesion supervision from numeric round trips alone. No Stage 3 real training result is reported here.

[Methodology and historical evidence](docs/STAGE3_METHODOLOGY.md) · [Experiment registry](docs/STAGE3_EXPERIMENTS.md) · [Compute](docs/STAGE3_PERFORMANCE.md) · [Recovery and privacy](docs/STAGE3_RECOVERY.md)

The remainder documents the parent workflow for provenance. Its adaptation instructions do not apply to Stage 3.

---

# SANVIA · Stage 2B adaptation comparison

Start with [the Stage 2B notebook](https://colab.research.google.com/github/yanal-alshoufi/Sanvia-AI-for-Early-Hope/blob/stage2b-adaptation-comparison/notebooks/Sanvia_Stage2B_Adaptation_Comparison.ipynb) in **CHECK**. Leave training and backup disabled. Use a private session and the previously approved Drive. The official VinDr test remains locked.

[Colab guide](docs/STAGE2B_COLAB_GUIDE.md) · [Protocol and counts](docs/STAGE2B_EXPERIMENTS.md) · [Methodology](docs/STAGE2B_METHODOLOGY.md) · [Recovery](docs/STAGE2B_RECOVERY.md) · [Performance](docs/STAGE2B_PERFORMANCE.md)

This branch defaults to FP16 automatic mixed precision on CUDA. At seed 42, run a source PILOT, then REBUILD_A0 to fit a matching ImageNet reference on VinDr before FULL_SCREENING with ConvNeXt-Tiny. Historical FP32 comparisons are a separate option. Four fresh methods each have 600 successful source updates. Confirmation on other backbones requires a verified winner and a separate start. No private evidence or real Stage 2B result is published here.

All workflows below describe their historical revisions. Use the entry point above for Stage 2B.

---

# SANVIA · Unified research notebook

**ConvNeXt-Tiny, Swin-V2-T and ResNet50 at seed 42.** Open the [unified Colab notebook](https://colab.research.google.com/github/yanal-alshoufi/Sanvia-AI-for-Early-Hope/blob/stage2-clean-three-backbones/notebooks/Sanvia_Stage2_Clean_Transfer.ipynb) in CHECK mode. The notebook reads the existing Stage 1 ranking, runs individual Stage 2 checks or approved training, and downloads the Stage 3 handoff. Keep executed copies private. Read the [experiment registry and model recovery guide](docs/clean_transfer.md) and [project status](docs/PROJECT_STATUS.md). Training requires separate approval.

The earlier workflows below are retained for provenance. Their training instructions apply to their historical branches only.

---

# SANVIA · Clean Stage 1 comparison

This branch compares eight ImageNet backbones on the reviewed VinDr split, with three seeds per model and a variable-size shortlist. [Open Colab](https://colab.research.google.com/github/yanal-alshoufi/Sanvia-AI-for-Early-Hope/blob/stage1-clean-expanded/notebooks/Sanvia_Stage1_Clean_Expanded.ipynb) or read the [protocol and verification ledger](docs/clean_stage1.md).

The sections below describe the preceding workflows. Use the new notebook above for this experiment.

# SANVIA Stage 2: supervised transfer benchmark

The Stage 2 feature branch adds sequential and joint supervised source training, matched VinDr baselines and validation-only initialization selection. Start with the [Stage 2 protocol and commands](docs/stage2.md), [Colab notebook](notebooks/Sanvia_Stage2_Domain_Adaptation.ipynb) and [verification ledger](docs/stage2_implementation_status.md).

## Quick start (Google Colab)

1. Open [Sanvia_Stage2_Domain_Adaptation.ipynb](notebooks/Sanvia_Stage2_Domain_Adaptation.ipynb) from `stage2-domain-adaptation` in a CPU runtime. Keep AUDIT mode and training disabled.
2. Run sections 1–4. For an existing V2 scan, [reuse the same folder](docs/stage2.md#within-partition-label-review) with both acceptance IDs unset and `FRESH_TARGET_SCAN=False`. Review the per-class counts and masked labels. Enter the effective `target_id` shown in section 4 in `ACCEPTED_TARGET` and rerun sections 3–4. Stage 1 stays read-only.
3. Continue to sections 5–8 for CBIS-DDSM, CMMD and INbreast. Review source evidence separately. Keep all private outputs outside Git.

For a synthetic Stage 2 check, run `sanvia-stage2 smoke-test --output /tmp/sanvia-stage2`. The following layout and original benchmark details describe Stage 1. Do not rerun Stage 1 preparation on the archive.

## Layout

| Path | Role |
|---|---|
| `configs/*.yaml` | base, data, training, mlops, backbones configuration (the resolved config is logged per run) |
| `src/sanvia/data` | CSV loading, PNG indexing/IO, audit, labels, splitting, sample builder, age, preprocessing, dataset, pipeline steps |
| `src/sanvia/models` | backbone factory (one interface, six backbones), fusion, heads, multi-task model |
| `src/sanvia/training` | losses, optimizer, scheduler, early stopping, checkpointing, trainer, per-backbone runner, benchmark orchestration |
| `src/sanvia/evaluation` | metrics (NaN for undefined values), evaluator, plots, comparison and Validation-only selection |
| `src/sanvia/mlops` | Git metadata, SHA-256 manifests and dataset id, DVC wrapper, MLflow tracking and registry, reproducibility/lineage |
| `tests/` | pytest suite on synthetic grayscale PNGs (no real data) |
| `.github/workflows/ci.yml` | CI: compile, Ruff, pytest on CPU |

## Key methodological decisions

- **Split**: official Training studies are split 80/20 into Train/Validation by `study_id` (stratified on a study-level
  BI-RADS/density signature, with documented fallback). Official Test studies are kept unchanged and isolated. The old logic that
  built Validation from official Test studies was not reused.
- **Samples**: only complete CC+MLO pairs with readable files and consistent labels. Missing views, duplicate records, conflicting
  labels, unknown label strings and unreadable images are reported in `excluded_samples.csv`; nothing is substituted or resolved silently.
  A gate stops the pipeline if more than 5% of breasts are excluded.
- **Labels**: exact string matching from `data.labels` (no regex). Missing labels are masked per task (never class 0).
- **PNG handling**: bit depth is preserved (8/16-bit). Intensity scaling uses the container range verified by the audit; a 16-bit set whose
  observed maximum is far below 65535 stops the pipeline instead of guessing. Letterboxing preserves aspect ratio; no center crop.
- **Age**: used only if the metadata join is verified (exact match rate, duplicates, conflicts); imputation and scaling are fitted on Train only.
  Otherwise the age branch is disabled for all six backbones and the reason is recorded.
- **Model**: shared backbone for both views, concatenation `[CC, MLO]`, fusion MLP, optional age MLP, two heads returning logits.
  Identical for every backbone. Reported backbone parameter counts exclude the removed ImageNet classifier, so they are lower than the
  "approximate parameters" in the protocol table.
- **Training**: frozen-backbone phase (AdamW, lr 1e-3), then gradual unfreezing with lr 2e-5 (backbone) / 1e-4 (heads), warm-up + cosine,
  AMP, gradient accumulation to effective batch 16, early stopping on Validation mean Macro F1. Weighted cross-entropy with Train-only class weights.
  Frozen BatchNorm layers stay in eval mode.
- **Selection**: mean of BI-RADS and density Macro F1 on Validation, with guards for weak BI-RADS (below 85% of the best) and a
  train-validation gap above 0.30. Thresholds are in `configs/training.yaml`.

## MLOps scope (what is and is not versioned)

- **Git** versions code, configs, notebooks, tests and CI. Each run records the commit hash and dirty state; a dirty tree is flagged as not fully reproducible.
- **DVC** versions only small files (source CSVs, manifests, splits) via `data/tracked/` and a Drive-based remote configured with `--local`
  (machine-specific, not committed). `track_full_images` must stay `false`; PNGs are **not** copied or tracked.
- **PNG integrity** is verified through `png_image_manifest.csv` (size, SHA-256, dimensions, bit depth). It detects changed, missing and added
  images but **cannot restore** previous image versions; that needs a real backup.
- **MLflow** uses SQLite plus an artifact directory on Google Drive. This is suitable for single-user, sequential runs only; do not run concurrent writers.
  Registered models are research candidates (alias `research_candidate`), never Production. Logged models use pickle serialization and need `sanvia` installed to load.
- A stable `dataset_id` (CSV + PNG manifest checksums) and `dataset_manifest_hash` (adds sample and split manifests) are logged with every run.

## Development

```bash
pip install -r requirements.txt && pip install -e . --no-deps
ruff check src tests scripts && ruff format --check src tests scripts
pytest -q
python scripts/build_notebook.py   # regenerate the notebook
```

## Known limitations

- Single seed and a single dataset; results are Validation-only research indicators, not clinical evidence.
- Backbones use different input resolutions (standard size per weights); a common-resolution comparison of the final two is recommended afterwards.
- Left/right orientation is not standardized; images are used as stored.
- Full determinism is not guaranteed (see `sanvia.utils.seed.NONDETERMINISM_NOTES`).
- Pretrained weights are downloaded from torchvision at run time (internet required in Colab).
