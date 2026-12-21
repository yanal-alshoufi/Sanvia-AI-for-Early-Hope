# SANVIA clean Stage 1 benchmark

[Open the clean benchmark in Colab](https://colab.research.google.com/github/yanal-alshoufi/Sanvia-AI-for-Early-Hope/blob/stage1-clean-expanded/notebooks/Sanvia_Stage1_Clean_Expanded.ipynb)

This branch starts from the Stage 2 implementation at `c5aa2d8` to reuse its reviewed VinDr reader. Keep the original six-model run, its selection, and any source pilots as historical evidence. The new experiment compares eight independent ImageNet starts. A new run cannot replace an old Stage 1 artifact, grant permission for FULL, or change the original selection.

## Run in Colab

1. Use a fresh GPU runtime and the same private Drive as the successful audit. Open the notebook above and choose **Runtime → Run all**. Use one writer. Do not share notebook outputs.
2. The setup locates exactly one private `SANVIA_Stage2_Outputs/CMMD_Audit_*/SANVIA_ACCEPTED_AUDIT_*.json`. Only the reviewed target ID, split and manifest pins are used. The V2 reader verifies historical evidence, scan and final label reconciliation. The image scan ID alone is insufficient. Do not edit any reviewed file. No CMMD, INbreast or CBIS images are required for this benchmark.
3. Check the displayed counts and version. The initial regression suite must pass. By default only retained development PNGs are staged on the temporary Colab disk after SHA-256 checks. Turn off `CACHE_LOCAL` to read from Drive directly. Both paths verify image bytes on use. No official VinDr test image is opened. The historical metadata and derived target remain separate.
4. Type `TRAIN CLEAN STAGE 1` in section 5 to start or resume. Empty input stops. Set `RUN_LIMIT` to a positive number to limit this invocation or leave it at zero for the full pending queue. Schedule order is seed first. Repeat with the same software stack. A different commit, protocol, target or torch/torchvision version creates a distinct experiment. Do not combine folders. Device names are recorded per run. Compare timings only on comparable hardware.
5. Check section 6 for remaining runs. A partial or damaged matrix never generates a new shortlist. Use the private `selection.json` only after successfully rerunning verification. No source or target transfer training starts from this notebook.

### Recovering the Colab session

Readiness belongs to the current benchmark object. Section 3 constructs a new object, so an old “Ready” line can outlive the check it describes. Section 5 checks for a completed section 4 in the same session and protocol before asking for confirmation. When the object has been recreated it repeats preparation with the recorded settings. If section 4 never finished, settings changed or the runtime was lost, complete setup again. Never assign the readiness flag manually.

With local staging and `REUSE_LOCAL=True`, the notebook hashes each retained local PNG against the reviewed fingerprint. Missing or damaged copies are fetched individually from the original development paths and must match the approved digest. A cache hit verifies the staged bytes only. To check the current Drive originals again use section 4 with `CACHE_LOCAL=True` and `REUSE_LOCAL=False`. Disabling staging verifies Drive image bytes on use. No readiness flag persists on Drive.

If you already started on [the initial notebook revision](https://colab.research.google.com/github/yanal-alshoufi/Sanvia-AI-for-Early-Hope/blob/bd307cc3d78e457409f27f4d735b87ba70022529/notebooks/Sanvia_Stage1_Clean_Expanded.ipynb), keep that checkout to resume the original protocol. In a fresh runtime pin the repository to the recorded commit after cloning, before importing SANVIA. The notebook URL alone does not pin the checkout.

### Recovery when Drive cannot hold rotating checkpoints

[Open the local checkpoint recovery notebook](https://colab.research.google.com/github/yanal-alshoufi/Sanvia-AI-for-Early-Hope/blob/stage1-clean-expanded/notebooks/Sanvia_Stage1_Local_Resume.ipynb) for an existing experiment at `bd307cc3d78e457409f27f4d735b87ba70022529` with a completed ResNet50 run at seed 42 and no active Drive checkpoint. The first cell checks out the exact original trainer in a separate directory. Existing protocol identity, source digest, Torch and TorchVision versions, reviewed target, regression evidence and completed outputs must all verify. Use a single GPU runtime with one writer.

1. Run sections 1–4 in order. Verify the protocol and next pending job in section 3. A fresh VM restages the retained development images on the local disk.
2. Section 5 defaults to one run. Enter `TRAIN CLEAN STAGE 1` to start. Wait for `Verified on Drive` before discarding the runtime. Set `RUN_LIMIT=0` for the remaining queue. The original trainer enforces its 1.15 GiB space check on the disks holding checkpoints. The wrapper reserves 16 MiB of free Drive space before each new run for small reports. Quota estimates can lag.
3. If copying fails, keep the same runtime and use `SYNC_ONLY=True` in section 5 to retry publication without training. Conflicting files or an incomplete Drive report without its local counterpart require inspection. Do not overwrite them. Section 6 verifies all 24 results on Drive before generating the final selection.

The wrapper holds the original Drive writer lock, copies verified completed reports into a local working directory and calls the pinned benchmark one run at a time. It copies only the ImageNet initialization records, history, metrics, predictions and completion marker back to the protocol folder. The marker goes last. Epoch checkpoints and best weights stay on the VM. Losing that VM can cost the in-progress run or an unpublished result. A new VM can resume at the next verified run boundary. Report the storage mode in timing comparisons because checkpoint I/O can affect wall-clock training time.

### Optional input acceleration in the local recovery notebook

Enable `FAST_INPUT` in section 4 of the local recovery notebook before preparing a fresh session. In a running session, finish or interrupt section 5 first and retain the same VM. For a live upgrade run just the helper block inside `if FAST_INPUT` after preparation. It fetches one helper by immutable Git blob and checks SHA-256 before execution, leaving the trainer checkout at `bd307cc`. It does not start training. Check the logged next job and saved epoch. Zero means no local resume marker. Resume using the original confirmation in section 5 only after `FAST INPUT READY`. Repeated activation in the same cell is unnecessary. After a run, `run_local.fast_cache.close()` followed by `run_local = run_local.original` releases the cache and restores normal loading.

The optional helper parallelizes only deterministic preprocessing on the original retained, locally staged development PNGs. One grayscale FP32 image is cached per distinct local path before random augmentation, channel replication and ImageNet normalization. The footprint is 0.5625 MiB per 384² image. Use host RAM if the available budget covers the cache plus 5 GiB, otherwise use a temporary local file. A low-memory interruption can be retried with `prefer_ram=False`. The cache is private, ephemeral and never copied to Drive. The original PNG and the cached tensor must each match their SHA-256 at use. A changed input aborts the run.

The check compares up to 16 training and 8 validation batches, including images, labels, masks, sample order and final generator states against the frozen loader. It restores RNG state and requires faster sampled loading before enabling the wrapper. Loader timing excludes cache construction, GPU training and verification of the comparison itself. The original augmentation, batching, shuffle, epoch checkpoint, scoring and selection logic remain in effect. A separate small private record under `input_timing/` identifies the helper and execution mode for requested runs. A resumed run can contain epochs under both modes. Never use those timings as a controlled hardware comparison.

### Overlapping one batch with training

In section 4 of the local resume notebook enable `PREFETCH_INPUT` for an optional input-only benchmark on the same runtime. It enables `FAST_INPUT` first. When the cache is already active, run only the helper block under `if PREFETCH_INPUT` between runs. No new PNG cache is needed. The cell measures the current method, two CPU preparation threads and four threads, then measures them in reverse order. It times up to 20 training and six validation batches per pass. Input values, sample IDs, masks, labels, order and final generator states must match exactly. A candidate needs at least a 1.05× speed ratio against serial loading on the median of two passes. Otherwise section 5 keeps the existing loader. Actual epoch speed also depends on the backbone and GPU. Confirm the next pending job before section 5. Only one session should be writing results.

The pinned trainer and model stay unchanged. The wrapper samples transform parameters and any Gaussian noise in sequence, runs the original per-view operations and SHA checks on CPU threads, and returns paired samples in sampler order. Only one future batch is prepared during computation. It restores the expected Python and CPU Torch random states at the boundary, recomputing the batch if the model consumed those streams. The existing epoch-boundary checkpoint and validation policy apply. A private `input_timing/prefetch-*.json` records the helper digest, input times and requested jobs. If enabled, `run_local = run_local.original` between runs restores cache-only loading. Never compare wall-clock times across different loader modes as if they used identical hardware and scheduling.

## Frozen protocol

The roster is ResNet50, DenseNet121, InceptionV3, MobileNetV3-Large, EfficientNet-B4, EfficientNetV2-S, ConvNeXt-Tiny and Swin-V2-T. The latter two use the torchvision ConvNeXt Tiny and Swin Transformer V2 Tiny ImageNet-1K V1 weights. Each architecture's initial tensor digest must agree across seeds. ConvNeXt retains its final normalization and flattening. Swin retains its pooled features. The experiment uses the existing CC/MLO concatenation, optional verified age branch, two output heads and train-fitted preprocessing, age and weights. It tests backbone replacement only.

The three seeds are 42, 123 and 2026. All inputs are letterboxed at 384 square. FP32 is used throughout with a microbatch of 8 and effective batch of 16. The training loader runs in the main process so the epoch checkpoint can restore the augmentation and shuffle streams. Use the historical two-phase schedule and validation early stopping from the verified configuration. Training aborts on non-finite gradient norms or invalid epoch losses. GPU kernels can still introduce numerical variation.

For each seed, retain the epoch maximizing the arithmetic mean of validation BI-RADS and density macro F1. Score each model by the arithmetic mean of these three scores. Report the sample standard deviation. Missing labels are masked per task. The guard on the mean BI-RADS macro F1 is at least 85% of the best mean BI-RADS across the complete roster. The training minus validation mean F1 at each selected epoch must be at most 0.30 for every seed. This training score uses the online augmented training batches.

Select **every eligible model within 0.020 absolute score of the highest eligible mean**, inclusive, before rounding. There is no quota. If none pass, record a blocked result. Exact ties share selection status. Names order tied rows for display only. For an eligible leader scoring 0.600, an eligible model at 0.580 passes and one at 0.579 fails. The margin is a prespecified engineering tolerance. The 0.010 and 0.030 lists are sensitivity analyses only.

Validation labels, masks, samples and study IDs must pair exactly across all 24 runs. Report 95% percentile intervals for the scores and leader-minus-model differences using 2,000 paired resamples of whole validation studies, with replacement, bootstrap seed 2026. Recompute macro F1 over classes supported in each resample, then average the tasks and fixed seeds. These descriptive intervals condition on the observed leader and seeds. They do not adjust for selection or establish equivalence, clinical performance or superiority. Rare labels and reusing validation for early stopping and ranking limit interpretation. No performance inference uses the official test partition.

## Private storage and subsequent work

A new directory under `SANVIA_Stage1_Clean_Expanded/<protocol hash>/` contains the frozen protocol, validation predictions, training curves as CSV, task metrics including confusion matrices, per-class metrics, QWK and timing. `runs.csv` also reports BI-RADS 4 and 5 recall. `ranking.csv` and `selection.json` include reasons for exclusions, uncertainty and the selected names.

Reserve free space for two rotating checkpoint slots while the active epoch state is being replaced. A 1.15 GiB minimum is checked before starting each run. Quota reporting on Drive can lag. Each checkpoint carries optimizer, model, best model, RNG and shuffle state. Only after a completed result passes checksum verification are its rolling resume files retired. The best weights remain on the ephemeral runtime at `bench.local/<name>/<seed>/best.pt` until the runtime is discarded. They are for this comparison only. Save a private copy separately if long-term weight retention is needed. Never commit private outputs.

The shortlist is an input to a future separately authorized Stage 2 protocol. Its current primary path still expects the historical pair. Do not truncate the shortlist to fit it. For each selected architecture verify source feasibility and reproduce fresh matched clean ImageNet baselines for the sequential and multi-dataset arms. Never subtract historical scores or this screening leaderboard from transfer metrics.

## Verification ledger

- Lookahead tests cover all-augmentation batches, shared and independent view parameters, stochastic CPU work between batches, sampler and RNG state across epochs, corrupted inputs, failed activation, interrupted training and exact synthetic predictions and best weights across resumption.

- Tests cover RAM and local disk input equivalence, tampered PNG and tensor rejection, test-row rejection, RNG restoration, storage selection, explicit confirmation, scoped loader restoration, and a synthetic interruption that resumes using accelerated input with identical predictions and best weights.

- The local storage tests simulate a 140 MiB Drive, real completion-file checks, the next VM, interrupted publication, corruption, checkpoint conflicts, low report space and empty confirmation. The trainer and quota are simulated for these tests.

- Colab recovery tests exercise a rebuilt benchmark, missing and changed setup, cancellation, explicit consent, local SHA-256 checks, selective repair, altered originals and test-row rejection.

- `python -m pytest -q tests` covers the V2 replay with missing official images, cache checks, two added feature extractors, eligibility and inclusion boundaries, paired labels, incomplete matrices, corruption and epoch recovery.
- `OMP_NUM_THREADS=1 python scripts/smoke_clean_stage1.py` runs the eight-by-three synthetic CPU matrix at reduced resolution for two epochs with random initialization. It needs no private data or downloaded weights.
- Release checks also exercise both views at 384 for every architecture with random weights and the existing Stage 2 synthetic smoke test. Real GPU training and ranking require the private data and explicit start.
