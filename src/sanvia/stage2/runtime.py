"""Local stage progress and independently committed source checkpoints."""

import time
from pathlib import Path

import torch

from sanvia.stage2.stage1_artifacts import require
from sanvia.training.checkpointing import load_checkpoint, save_checkpoint
from sanvia.utils.io import load_json, save_json, sha256_file


def progress(name, done, total, elapsed, count, device, validation, checkpoint):
    blocks = done * 20 // total
    eta = (total - done) * elapsed / count
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.0
    print(
        f"{name} [{'#' * blocks}{'.' * (20 - blocks)}] {done}/{total} | estimated {eta / 60:.1f} min left in stage | "
        f"validation {validation:.2f}s | save {checkpoint:.2f}s | peak GPU {peak:.0f} MiB",
        flush=True,
    )


def boundaries(steps, settings):
    """Commit every validation, end of warmup, periodic boundary and final step."""
    interval = settings.get("checkpoint_every", 1)
    require(type(interval) is int and interval >= 1, "Invalid source checkpoint interval")
    return [
        i
        for i in range(1, len(steps) + 1)
        if i == len(steps) or i % interval == 0 or i % settings["eval_every"] == 0 or steps[i - 1][1] != steps[i][1]
    ]


class Journal:
    """Two slots and an atomic pointer. The final slot keeps the historical filename."""

    def __init__(self, folder: Path, identity, stage, settings):
        self.folder = folder
        self.identity = identity
        self.name, steps, _ = stage
        self.pointer = folder / "source_resume.json"
        self.steps = boundaries(steps, settings)
        self.slots = {
            step: folder / ("last_checkpoint.pt" if i % 2 == 0 else "alternate.pt") for i, step in enumerate(reversed(self.steps))
        }
        self.best = None

    def restore(self, resume):
        if not self.pointer.exists():
            # Only an interrupted first write may exist. Never load an uncommitted pickle.
            if any(p.exists() for p in self.slots.values()):
                print("No committed source pointer. Replaying from the start of this stage.", flush=True)
            return None
        rec = load_json(self.pointer)
        require(
            resume and rec["identity"] == self.identity and rec["stage"] == self.name and rec["step"] in self.slots,
            "Incompatible or unrequested source resume",
        )
        path = self.slots[rec["step"]]
        require(path.name == rec["file"] and sha256_file(path) == rec["sha256"], "Source resume checksum mismatch")
        self.best = rec["best"]
        if self.best:
            self.check_best(self.best["step"])
        state = load_checkpoint(path)
        require(
            state["step"] == rec["step"] == len(state["history"])
            and state["identity"] == self.identity
            and state["stage"] == self.name
            and state["accumulation_pending"] == 0
            and state["best_step"] == (self.best["step"] if self.best else 0),
            "Inconsistent source resume",
        )
        print("Verified source resume", self.name, rec["step"], "of", self.steps[-1], flush=True)
        return state

    def check_best(self, step):
        path = self.folder / f"best-{step}.pt"
        require(
            self.best and self.best["step"] == step and self.best["sha256"] == sha256_file(path), "Source best checksum mismatch"
        )

    def commit(self, state):
        step = state["step"]
        path = self.slots[step]
        best = state["best_step"]
        if best and (not self.best or best != self.best["step"]):
            self.best = dict(step=best, sha256=sha256_file(self.folder / f"best-{best}.pt"))
        size = save_checkpoint(path, state)
        save_json(
            dict(identity=self.identity, stage=self.name, step=step, file=path.name, sha256=sha256_file(path), best=self.best),
            self.pointer,
        )
        return size


def monitored(base):
    """Time the unchanged target trainer using its epoch and checkpoint hooks."""

    class TimedTarget(base):
        def _train_epoch(self):
            self.started = time.perf_counter()
            result = super()._train_epoch()
            self.train_s = time.perf_counter() - self.started
            return result

        def _save_epoch(self, payload, improved):
            start = time.perf_counter()
            super()._save_epoch(payload, improved)
            saved = time.perf_counter() - start
            rec = self.history[-1]
            validation = max(0.0, rec["epoch_time_s"] - self.train_s)
            epoch = rec["epoch"]
            row = dict(
                epoch=epoch,
                train_s=self.train_s,
                validation_and_scoring_s=validation,
                checkpoint_s=saved,
                peak_gpu_mb=rec["peak_gpu_mb"],
            )
            save_json(row, self.run_dir / f"timing-{epoch:02d}.json")
            self.elapsed = getattr(self, "elapsed", 0.0) + time.perf_counter() - self.started
            self.observed = getattr(self, "observed", 0) + 1
            progress("Target", epoch, self.f_epochs + self.t_epochs, self.elapsed, self.observed, self.device, validation, saved)

    return TimedTarget
