"""A single clean ImageNet run, with a rolling checkpoint on persistent storage."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import pandas as pd
import torch

from sanvia.data.pipeline import make_dataloaders
from sanvia.evaluation.evaluator import evaluate, measure_inference_time
from sanvia.models.backbone_factory import get_backbone_spec, weights_metadata
from sanvia.models.multitask_model import build_model
from sanvia.stage2.export import verify_initialization
from sanvia.stage2.stage1_artifacts import require
from sanvia.stage2.target import TargetTrainer
from sanvia.training.checkpointing import load_checkpoint, save_checkpoint
from sanvia.training.losses import MultiTaskLoss
from sanvia.utils.io import load_json, save_json, sha256_file
from sanvia.utils.seed import set_global_seed


class RollingTrainer(TargetTrainer):
    """Commit current optimizer/RNG + best weights together. No partial epoch can replace the last good epoch."""

    def resume_from(self, persistent: Path):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.pointer = persistent / "resume.json"
        self.last_path = self.run_dir / "unused.pt"
        if self.pointer.exists():
            record = load_json(self.pointer)
            require(record["identity"] == self.identity and record["slot"] in (0, 1), "Resume protocol mismatch")
            self.last_path = self.pointer.with_name(f"epoch-{record['slot']}.pt")
            require(sha256_file(self.last_path) == record["sha256"], "Resume checkpoint changed")
        else:
            # An interrupted first write has no committed state.
            self.best_path.unlink(missing_ok=True)

    def _restore(self, ckpt):
        start = super()._restore(ckpt)
        save_checkpoint(self.best_path, ckpt["best_model"])
        return start

    def _save_epoch(self, payload, improved):
        latest = self.history[-1]
        require(
            all(math.isfinite(latest[k]) for k in ("train_loss", "val_loss", "val_macro_f1_mean", "train_macro_f1_mean")),
            "Non-finite training or validation result",
        )
        if improved:
            save_checkpoint(self.best_path, {k: payload[k] for k in ("model_state_dict", "epoch", "best_score")})
        payload["best_model"] = load_checkpoint(self.best_path)
        slot = payload["epoch"] % 2
        dest = self.pointer.with_name(f"epoch-{slot}.pt")
        save_checkpoint(dest, payload)
        save_json(dict(identity=self.identity, slot=slot, epoch=payload["epoch"], sha256=sha256_file(dest)), self.pointer)
        self.last_path = dest
        self.pointer.with_name(f"epoch-{1 - slot}.pt").unlink(missing_ok=True)


def clear_resume(folder):
    """Only after rechecking a committed result in this new run's private directory."""
    for name in ("resume.json", "epoch-0.pt", "epoch-1.pt"):
        (folder / name).unlink(missing_ok=True)


def train_one(cfg, td, name, seed, protocol, folder, local, device, *, pretrained):
    settings = copy.deepcopy(cfg)
    t = settings["training"]
    t["seed"] = seed
    set_global_seed(seed, t["deterministic"])
    spec = get_backbone_spec(settings, name)
    model = build_model(spec, t, td.age_enabled, pretrained=pretrained)
    init = weights_metadata(spec)["weights_identifier"] if pretrained else "synthetic_random"
    folder.mkdir(parents=True, exist_ok=True)
    origin = verify_initialization(model.backbone, {"weights_identifier": init}, folder)
    if pretrained:
        verify_initialization(model.backbone, {"weights_identifier": init}, folder.parent)
    identity = dict(
        config_hash=protocol,
        backbone_name=name,
        dataset_id=td.dataset_id,
        split_id=td.split_id,
        dataset_manifest_hash=td.dataset_manifest_hash,
        seed=seed,
        initialization=origin,
    )
    train, val = make_dataloaders(td, spec, settings)
    weights = {k: torch.tensor(v, dtype=torch.float32) for k, v in td.class_weights.items()}
    criterion = MultiTaskLoss(weights["birads"], weights["density"], t["loss"]["task_weights"])
    trainer = RollingTrainer(model, settings, train, val, criterion, device, local, identity)
    trainer.resume_from(folder)
    result = trainer.fit(resume=True)
    metrics = evaluate(model, val, criterion, device, False, include_probabilities=True)
    require(
        math.isclose(metrics["selection_score"], result["best_score"], abs_tol=1e-8), "Best checkpoint failed validation replay"
    )
    pred = metrics.pop("predictions").merge(
        td.val_df[["sample_id", "study_id"]], on="sample_id", how="left", validate="one_to_one"
    )
    require(pred.study_id.notna().all() and len(pred) == len(td.val_df), "Missing validation samples")
    pred.to_csv(folder / "predictions.csv", index=False)
    pd.DataFrame(result.pop("history")).to_csv(folder / "history.csv", index=False)
    timing = t["inference_timing"]
    latency = measure_inference_time(
        model, spec.input_size, device, td.age_enabled, False, timing["batch_size"], timing["warmup_iters"], timing["iters"]
    )
    summary = dict(
        protocol=protocol,
        backbone=name,
        seed=seed,
        identity=identity,
        birads=metrics["birads"]["macro_f1"],
        density=metrics["density"]["macro_f1"],
        gap=result["train_val_f1_gap"],
        validation=metrics,
        parameters=model.parameter_counts(),
        inference_ms_per_batch=latency,
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        official_test_used=False,
        best_local_sha256=sha256_file(trainer.best_path),
        **result,
    )
    save_json(summary, folder / "metrics.json")
    checks = {
        p: sha256_file(folder / p) for p in ("metrics.json", "predictions.csv", "history.csv", "imagenet_initialization.json")
    }
    save_json(dict(protocol=protocol, files=checks), folder / "complete.json")
