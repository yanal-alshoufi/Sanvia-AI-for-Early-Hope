# Stage 3 · Verification ledger

## Corrective revision

The active notebook pins `8995421a2a9e58202bb6f241187e25966c4145b6`. See the [current workflow](STAGE3_CORRECTIONS.md) and [development replay](STAGE3_ANNOTATION_VALIDATION.md). The following historical ledger describes the earlier delivery only.

## Earlier lineage

Parent branch **stage2b-adaptation-comparison**, commit `f54f7efc5025d3c37a2812f34a30bd03e00af36b`. New branch **stage3-sanvia-architecture**. The notebook checks out the immutable implementation revision `c1307bc225cd14841eb19dcd1bd479aaf4b1ca11`. The delivery commit additionally contains the notebook, documentation and test import isolation. Code and configuration at the pinned revision agree with the delivery tree.

Reviewed main (project entry), master (legacy Stage 1), stage1-clean-expanded (clean reference), stage2-domain-adaptation (historical target and source review), stage2-clean-three-backbones (unified handoff) and stage2b-adaptation-comparison (FP16 reconstruction, selection and recovery). No separate Stage 2C branch or tracked AGENTS.md was present. The clean Stage 1 data, models and clean_stage1 subtrees matched Stage 2B. The historical verifier in Stage 2B also checks unrelated sources and its scan replay can create transient files beside previous evidence. Stage 3 verifies the sealed V2 scan and signed-off label decisions read-only, reusing the original reconciliation, fit, paired augmentation, normalization, fusion, metrics, bootstrap and checkpoint utilities. No separate source images are required.

Only the new branch's copy of the old Stage 2B notebook excludes newly added stage3 directories from its original checksum walk. The expected legacy digest is unchanged. Use the original branch to reproduce old work.

## What was exercised

| Scope | Evidence | Boundary |
|---|---|---|
| Development inventory | Read private V2 scan, verified bundle hashes, reconciled masks and training fits, checked all retained IDs and both annotation headers, matched 15,774 development views | No official test image, test evaluation or test-label use. Historical assignment metadata only for exclusion |
| Historical reports | Stage 1 metrics receipt, three-seed summary, A0 and Stage 2B comparison, C0 settings, progress, full epoch list and reported metrics | No independent re-scoring of private historical predictions. C0 weights unavailable in its folder |
| Real PNG preview | Eight authorized development PNGs verified against saved hashes, two sides and views across train and validation, numerical inverse and visual overlay checks | No clipped box or foreground fallback in the eight-image P1 preview. Some overlays appeared displaced. **Projection is unapproved**. The whole image cache has not been built |
| Real encoders | Five CPU forward passes at 384 with random architecture fixtures, then all five with downloaded ImageNet weights. F0/F1/F2 output 768 features, F3 768, F4 1024. Stride-16 maps were 24 × 24 | Smoke checks only. Actual Colab downloads, memory and throughput remain unmeasured |
| Real-input integration | One approved development pair, without boxes, through P0, P2 and a local H3-style P4 with F2 and F1. Finite logits from all three | Pretrained encoders, untrained heads. No diagnostic interpretation, optimization, ranking or performance claim |
| Synthetic training | Small encoders and generated uint8/uint16 pairs. Global–local and cached hybrid training, masks, class weights, gradients, independent winners, replay, export, simulated OOM and restart on fresh local storage | CPU. Interrupted and continuous final state tensors matched in the fixture |
| Notebook | nbformat validation, syntax checks, safe CHECK execution, and execution of 30 cells in an IPython kernel with local mounts substituted for private metadata | Google OAuth, actual Colab setup and GPU execution remain pending |
| Tests | 416 parent regression tests passed, nine Matplotlib deprecation warnings. 32 Stage 3 tests passed. Stage 2B notebook also passed when run alongside Stage 3. Ruff check, formatting and compile checks passed | CPU Python 3.12, torch 2.8.0+cpu, torchvision 0.23.0+cpu, timm 1.0.22. Separate test invocations |

## Remaining decisions before claims

1. Run CHECK against the unchanged private Drive and inspect counts. Complete the full development AUDIT on the runtime SSD. Preserve negative findings and quarantine decisions.
2. Establish the original DICOM-to-PNG mapping before approving P2. A successful point round trip or a visually plausible example is insufficient. Obtain reliable conversion evidence or keep spatial supervision blocked. No supervised experiment was approved here.
3. Benchmark GPU, storage and AMP using the intended runtime. Validate physical batch, private Drive publication and recovery on that hardware. The backup simulation used two local directories.
4. Train P0 first with explicit approval. No real Stage 3 fit, threshold, promoted architecture, costs or clinical result exists yet. Selection and confirmation depend on actual future outcomes. The official test stays locked.

## Local verification

Use the delivery branch for these commands. Install CPU or CUDA builds of torch and torchvision appropriate to the runtime before installing the project dependencies.

```sh
python -m pip install -r requirements-cpu.txt
python -m pip install -e . --no-deps
python -m compileall -q src tests scripts
ruff check src tests scripts
ruff format --check src tests scripts
python -m sanvia.stage3.environment
python -m pytest -q
```

All automated tests use synthetic fixtures or architecture-only weights. The separate development metadata checks and pretrained model smoke passes are outside CI. Keep notebook copies with outputs, local caches, credentials and all patient-level files private.
