# Stage 2B | Recovery and storage contract

Use one writer on one VM. Keep the approved archive, reports, identity-bearing rows, private logs and weights private. Do not put the checkout inside the data tree.

| State | Trigger | Recovery unit |
|---|---|---|
| Source | Every 16 committed updates plus transitions and endpoints | Next homogeneous update |
| Source validation | Every 48 committed updates plus transitions and endpoints | Diagnostic best per stage and endpoint state |
| Target | Every completed epoch, tagging improvements | Next epoch with the historical best restored |
| Durable copy | Synchronous after each approved commit | Latest verified receipt on Drive |

The scratch root is `/content/SANVIA_Stage2B`. The optional Drive mirror is `MyDrive/SANVIA_Stage2B_Private`. Group directories isolate pilot, screening and confirmation, numerical precision, repetition, reference type and architecture. Never resume an FP32 fit in the FP16 group. Each arm uses a SHA-256 key covering the code and commit, schema, packages, registered design, source audit, source and target fingerprints, preprocessing, split, architecture, strategy, numeric policy, initialization and budget. Historical optimizer states have no compatible identity. Do not rename a previous folder to force a match.

## What persists

A state file is written to a temporary sibling, atomically replaced and hashed. The journal commits the filename, digest, byte count, identity and named slots. Its previous, best and phase-end references protect the corresponding states from rolling cleanup. An A1 stage-end file contains the entire encoder under the backbone keys and all diagnostic heads. The final encoder export alone is used by VinDr. Each target state includes the best complete model. Interrupted writes without receipts are ignored. Only trusted private journals should be used. Checksums detect damage and are not authentication against a malicious writer.

The source state includes all model and AdamW tensors, the cosine cursor, clean accumulation boundary, plan, per-source counts, unique-sample sets, draw-chain digests, RNGs, history, active phase, best steps and detached queue with masking keys. FP16 source and target checkpoints include the dynamic scaler. Overflow retries neither advance the cursor nor add an extra presentation to the committed schedule. FP32 needs no active scaler. The next iterator starts at 16 times the committed dataset count. Prefetched draws cannot advance that cursor. The target trainer adds its sampler RNG to the original phase, optimizer, early stopping, scaler, scheduler, RNG, history and model state.

The private mirror copies only a new committed file and updates its journal after verifying the temporary and published bytes. Its durable position is separate from local progress. The mirror can contain patient-level information. The filesystem provides no guarantee against subsequent loss at the cloud provider. The output seal binds the aggregate histories, private predictions, classifier or encoder and metadata. Completed results are checked on re-entry. A fresh VM can recover the latest optimizer state or copy a completed phase without fitting again. Other retained slots can remain on Drive.

## Interruption procedure

1. Stop other writers. Open the same notebook version. Choose STATUS with both approval flags off. For a terminal, use `python -m sanvia.stage2b status` or append explicit local and private Stage 2B roots. Multiple entries may represent the local record and its mirror.
2. Check scope, repetition, code, package builds, GPU type and the durable source step or target epoch. A hard stop may leave RUNNING in the registry. Only committed journals authorize continuation.
3. Choose the original mode and arms. Use the same repeat and reference type. Leave RESUME true. Enable the original backup option and reauthorize both operations. An incomplete upload is reconciled from valid local state. Without a durable copy, VM loss can lose the run. Use a fresh repeat if the old state cannot be recovered.
4. A failed hash on one copy can be repaired from the matching other copy. If no current copy validates, the pipeline stops. Preserve everything and inspect the private previous slot with `run.restore("source", "previous")` or the target equivalent. Recovery does not silently roll back a corrupt latest journal. Restore a trusted intact copy before proceeding.
5. Recheck VERIFIED or EXPORTED before relying on results. Never edit status or manufacture a receipt. A failed run records its reason. A missing eligible pair blocks B3. A lost test lock or changed split requires new review.

No backups, optimizer files or images enter the aggregate download. For a fresh repetition, assign a new simple REPEAT slug. Repeating seed 42 cannot create independent seed evidence.
