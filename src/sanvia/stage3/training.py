"""Boundary recovery includes optimizer, scheduler, AMP, sampler recipe and best-state pointers."""

from time import perf_counter

import pandas as pd
import torch
from filelock import FileLock

from sanvia.stage2.stage1_artifacts import require
from sanvia.stage2b.recovery import copy_checked
from sanvia.training.checkpointing import capture_rng_state, restore_rng_state
from sanvia.utils.io import save_json, sha256_file

from .checkpointing import Journal, completed, seal, select
from .dataset import loader
from .engine import Engine, phase
from .evaluation import flat
from .reporting import reports

PUBLIC = [
    "identity.json",
    "config.json",
    "metrics.json",
    "resource_usage.json",
    "history.csv",
    "progress.json",
    "per_class_metrics.csv",
    "training_curves.png",
    "confusion.png",
    "confusion_matrix.csv",
    "normalized_confusion_matrix.csv",
    "density_confusion_matrix.csv",
    "density_normalized_confusion_matrix.csv",
    "localization_metrics.json",
]


def fit(
    model,
    td,
    datasets,
    c,
    device,
    identity,
    root,
    archive,
    *,
    backup=False,
    resume=True,
    skip=True,
    rate=None,
    profile=None,
    quiet=False,
    interrupt=None,
):
    root.mkdir(parents=True, exist_ok=True)
    archive.mkdir(parents=True, exist_ok=True)
    with FileLock(archive / ".writer.lock", timeout=0):
        if completed(archive, identity):
            require(skip, "Completed experiment is immutable")
            return "SKIPPED"
        j = Journal(root, identity, archive if backup else None)
        require(resume or not j.slots, "Recovery exists. Set RESUME=True.")
        require(
            j.slots or not (archive / "progress.json").exists(),
            "Prior progress but no compatible checkpoint. Recover local state or use a new protocol.",
        )
        started = perf_counter()
        train, val = [loader(ds, c, i == 0) for i, ds in enumerate(datasets)]
        engine = Engine(model, c, td, device)
        history, best, stale, done = [], {}, 0, False
        if j.slots:
            s = j.load()
            model.load_state_dict(s["model"])
            engine.opt.load_state_dict(s["optimizer"])
            engine.schedule.load_state_dict(s["scheduler"])
            engine.scaler.load_state_dict(s["scaler"])
            history, best, stale, done = s["history"], s["best"], s["stale"], s["done"]
            engine.retries = s["retries"]
            restore_rng_state(s["rng"])
            del s
        for folder in (root, archive):
            save_json(identity, folder / "identity.json")
            save_json(c, folder / "config.json")
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        previous_epochs = len(history)
        for epoch in range(len(history) + 1, c["epochs"] + 1):
            if done:
                break
            start = perf_counter()
            phase_info = phase(model, c, epoch)
            rates = {g["name"]: g["lr"] for g in engine.opt.param_groups}
            if not quiet:
                print(dict(epoch=epoch, **phase_info, learning_rates=rates, best=best, patience=stale))
            train_loss = engine.train_epoch(train, epoch, phase_info, rate, quiet)
            metrics, _ = engine.validate(val)
            scores = flat(metrics)
            labels = select(best, scores, epoch)
            stale = 0 if epoch <= 6 or "best_birads" in labels else stale + 1
            done = epoch == c["epochs"] or (not c["screen"] and stale >= c["patience"])
            row = dict(
                epoch=epoch,
                **phase_info,
                lr=rates,
                **scores,
                seconds=perf_counter() - start,
                stale=stale,
                retries=engine.retries,
                **{"train_" + k: v for k, v in train_loss.items()},
                **{"val_" + k: v for k, v in metrics["loss"].items()},
            )
            history.append(row)
            state = dict(
                model=model.state_dict(),
                optimizer=engine.opt.state_dict(),
                scheduler=engine.schedule.state_dict(),
                scaler=engine.scaler.state_dict(),
                epoch=epoch,
                phase=phase_info,
                best=best,
                history=history,
                stale=stale,
                done=done,
                retries=engine.retries,
                rng=capture_rng_state(),
                sampler=dict(next_seed=c["seed"] + epoch + 1, epoch_boundary=True),
            )
            durable = backup and (epoch == 1 or done or epoch % c["backup_interval"] == 0)
            saved = perf_counter()
            j.commit(state, labels, durable)
            row["checkpoint_backup_s"] = perf_counter() - saved
            row["wall_s"] = perf_counter() - start
            elapsed = sum(r["seconds"] for r in history)
            progress = dict(
                epoch=epoch,
                best=best,
                stale=stale,
                checkpoint="saved",
                backup="synced" if durable else "interval" if backup else "local only",
                elapsed_s=elapsed,
                eta_s=0 if done else elapsed / epoch * (c["epochs"] - epoch),
                units=rate * elapsed / 3600 if rate is not None else None,
                official_test_used=False,
            )
            for folder in (root, archive):
                save_json(progress, folder / "progress.json")
                pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
            if not quiet:
                print(
                    pd.DataFrame([row])[["epoch", "train_total", "val_total", *scores]].round(4).to_string(index=False), progress
                )
            if interrupt == epoch:
                raise InterruptedError("Simulated disconnect")
        # Regenerate aggregate progress if the VM stopped immediately after the final journal write.
        for folder in (root, archive):
            pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
            save_json(
                dict(
                    epoch=len(history),
                    best=best,
                    stale=stale,
                    checkpoint="saved",
                    backup="synced" if backup else "local only",
                    elapsed_s=sum(r["seconds"] for r in history),
                    eta_s=0,
                    units=sum(r["seconds"] for r in history) * rate / 3600 if rate else None,
                    official_test_used=False,
                ),
                folder / "progress.json",
            )
        if backup:
            from .checkpointing import journal, sync

            if journal(archive, identity) != j.slots:
                sync(root, archive, identity, j.slots)
        primary = j.load("best_birads")
        model.load_state_dict(primary["model"])
        m, frame = engine.validate(val)
        require(abs(best["birads"]["value"] - m["birads"]["macro_f1"]) < 1e-7, "Best checkpoint replay mismatch")
        m.update(selection="best_birads", epoch=primary["epoch"], official_test_used=False)
        reports(root, history, m, frame)
        elapsed = (
            perf_counter()
            - started
            + sum(h.get("wall_s", h["seconds"]) for h in history[:previous_epochs])
            + (profile or {}).get("preflight_wall_s", 0)
        )
        resource = dict(
            end_to_end_s=elapsed,
            units=elapsed * rate / 3600 if rate else None,
            checkpoint_backup_s=sum(h.get("checkpoint_backup_s", 0) for h in history),
            seconds=sum(h["seconds"] for h in history),
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            profile=profile,
            retries=engine.retries,
            private_backup=backup,
            epochs=len(history),
        )
        save_json(resource, root / "resource_usage.json")
        files = PUBLIC + ["predictions.csv"]
        seal(root, identity, [*files, "journal.json"], True)
        shared = [*files, "journal.json"] if backup else PUBLIC
        for name in shared:
            copy_checked(root / name, archive / name, sha256_file(root / name))
        seal(archive, identity, shared, backup)
        return "COMPLETED"
