# Implementation status and evidence limits

Parent `stage3-sanvia-architecture` at `0d7d12754e2b4cd832d60ca547fdacf91d9e4c8e` passed [CI](https://github.com/yanal-alshoufi/Sanvia-AI-for-Early-Hope/actions/runs/52491606392). The Stage 3B notebook pins code revision `851984b837c4c9962b6660534baf31d9cd3f4123`. Source, configuration and tests live under respective `stage3/stage3b` directories so the historical Stage 2B notebook checksum remains valid. No historical implementation was edited.

|Evidence|Scope|
|---|---|
|Historical|Reviewed Stage 1, 2B, C0 and P0 family validation reports. The C0 report does not recover matching weights.|
|New calculations|Reviewed development manifests and training weights, previous grouped confusion matrices and verified Stage 1 validation probability aggregation.|
|Limited development checks|32 training PNGs, cache parity and numerical augmentation smoke checks. Metadata projection replay yielded zero independently verified images.|
|Simulated|84 sampler schedules on development metadata. Tiny synthetic fits, interruption, local restoration, export, no-box inference, worker and numerical tests.|
|Pending|Full 15,774-view private preparation, visual review, optional actual Drive restore, GPU memory, throughput and price, authenticated pretrained downloads and training.|
|Actual Stage 3B validation results|None. Do not treat smoke checks or historical mappings as training evidence.|

Run `python -m compileall -q src tests scripts`, `ruff check src tests scripts`, `ruff format --check src tests scripts` and `pytest -q` with the repository CPU dependencies. The notebook's safe local branch performs no Drive or real model action. Colab verifies the pinned commit before importing the package. GPU support is implemented and remains unmeasured. The T4 comparison from P0 does not price this protocol.

The controls, review thresholds and architecture hypotheses are research decisions. Small validation support (71 follow-up, 71 suspicious, 13 original category 5 and ten density A), repeated selection on one split, unknown external generalization and incomplete spatial provenance limit conclusions. No official test use, clinical validation, automatic report generation or deployed detector is part of this implementation.
