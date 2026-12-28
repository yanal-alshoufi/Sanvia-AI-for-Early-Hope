# State, privacy and interrupted runs

## Where to look

The notebook clones a pinned revision into the runtime. The local root is `/content/SANVIA_Stage3_Work`. Only aggregate reports are mirrored by default to `/content/drive/MyDrive/SANVIA_Stage3_Results`. Full fits live in experiments and screens in screening. Under either directory, the path is experiment / seed / identity digest. The protocol binds the V2 review and code. Only local identities require a spatial review and manifest digest. The identity includes the protocol, commit, configuration, initialization tensor hashes, runtime versions, GPU, precision, seed and approval evidence. The protocol directory contains the inventory. The comparisons directory contains aggregate comparisons. The notebook does not copy prior experimental trees or datasets to the new results folder.

The private backup flags are independent of training authorization. Set both ENABLE_PRIVATE_BACKUP and APPROVE_PRIVATE_BACKUP before training if a new VM must recover it. Keep the Drive folder private. These checkpoints contain full optimizer and random state and may use multiple gigabytes. Without backup the private predictions and weights disappear with the machine. Aggregate evidence remains but paired uncertainty and export may be unavailable. Never place them in a Git checkout.

## Epoch transaction

1. The sampler seed equals run seed plus epoch. Training augmentation derives a per-sample seed from the epoch, global seed and row index. New workers and persistent workers see the same shared epoch. There is no pending gradient window at commit.
2. An epoch file is atomically renamed, hashed and referenced by a checksummed journal. It includes the full model, optimizer groups, scheduler, GradScaler, phase and block counts, history, early stopping, selected epochs, retry count and Python, NumPy, CPU and CUDA RNG states.
3. The journal points to last, previous and three independently selected best slots. Local hard links provide last.pt, best_birads.pt, best_density.pt and best_overall.pt. Ties retain the earliest epoch. A private Drive journal maps the same logical names to unique epoch files, avoiding Drive hard-link requirements. Backups transfer only changed files at the first epoch, on the configured interval and at the final epoch. The default interval is two epochs.
4. Finalization reloads the BI-RADS winner, validates it again, checks the primary score and derives the other metrics from that same state. A completion receipt covers the exported reports and, for private runs, the recovery journal and predictions. A progress record cannot authorize a resume or a completed skip.

## After a disconnect

Use the same notebook revision, GPU, package versions, settings, protocol, seed, reason and alignment token. Enable the same backup options and RESUME. Run all in the original mode. Rebuilding a deleted SSD cache takes time. Preflight probes are discarded. Recovery continues from the latest committed compatible local or approved private boundary. A partial epoch is repeated. With interval two, a VM loss can also require repeating an unmirrored epoch. Exact numerical replay on arbitrary GPUs is not guaranteed. Keep one writer per experiment. A Drive mount is not a distributed lock across machines.

If the runtime disappears before the first backup, there is no durable training state. Preserve the unfinished folder and use an explicitly named fresh protocol for a restart. A mismatched identity or corrupt checkpoint is rejected. Preserve any intact local copy and the previous journal slot for diagnosis. Never edit the completion marker or use an untrusted checkpoint. PyTorch training-state restoration uses pickle. The integrity hashes detect accidental changes and are not third-party signatures.

AUTO_SKIP_COMPLETED verifies the stored artifacts. A completed aggregate-only run remains completed even if the VM is gone. Its missing private files cannot be reconstructed from scores. EXPORT rechecks the chosen checkpoint and emits a smaller inference package and metrics JSON in the local final_model directory. Download it privately before the runtime is released. Its preprocessing information assumes the reviewed PNG convention. There is no clinical deployment endpoint.
