"""Controlled VinDr training using the original factory, loaders, trainer and evaluators."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sanvia.data.pipeline import make_dataloaders
from sanvia.evaluation.evaluator import evaluate, measure_inference_time
from sanvia.evaluation.visualizations import plot_confusion_matrix, plot_learning_curves
from sanvia.models.backbone_factory import build_backbone
from sanvia.models.multitask_model import MultiViewMultiTaskModel, build_model
from sanvia.stage2.export import export_backbone, load_export, verify_initialization
from sanvia.stage2.stage1_artifacts import require
from sanvia.training.checkpointing import save_checkpoint, verify_resume_compatibility
from sanvia.training.losses import MultiTaskLoss
from sanvia.training.trainer import Trainer
from sanvia.utils.config import config_hash, run_config_subset
from sanvia.utils.io import save_json, sha256_file
from sanvia.utils.seed import set_global_seed


class TargetTrainer(Trainer):
    """Extend Stage 1 epoch checkpoints with the shuffle stream and complete Stage 2 identity."""

    def _payload(self, epoch):
        return dict(super()._payload(epoch), loader_rng=self.train_loader.generator.get_state())

    def _restore(self, ckpt):
        verify_resume_compatibility(ckpt, self.identity)
        self.train_loader.generator.set_state(ckpt["loader_rng"].cpu())
        start = super()._restore(ckpt)
        if ckpt["phase"] == 2:
            self.early.load_state_dict(ckpt["early_stopping"])
            if self.early.should_stop:
                return self.f_epochs + self.t_epochs + 1
        return start


class FrozenProbe(MultiViewMultiTaskModel):
    """Linear heads on frozen concatenated projections and optional standardized age."""

    def __init__(self, spec, settings, use_age, pretrained):
        super().__init__(build_backbone(spec, pretrained), settings, use_age)
        self.fusion = torch.nn.Identity()
        if use_age:
            self.age_branch = torch.nn.Identity()
        dim = 2 * spec.feature_dim + 2 * int(use_age)
        self.birads_head = torch.nn.Linear(dim, 5)
        self.density_head = torch.nn.Linear(dim, 4)
        self.backbone.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self


def target_protocol(cfg, spec, td, seed, code):
    return config_hash(
        dict(
            config=run_config_subset(cfg, spec.name),
            dataset=td.dataset_manifest_hash,
            split=td.split_id,
            seed=seed,
            normalizer=td.normalizer.to_dict(),
            class_weights=td.class_weights,
            age=td.age_processor.to_dict() if td.age_enabled else None,
            train_samples=list(td.train_df.sample_id),
            samples=list(td.val_df.sample_id),
            code=code,
        ),
        64,
    )


def add_minority(metrics, td):
    for s in (td.birads_space, td.density_space):
        m = metrics[s.name]
        # Define minority classes from train counts, prior to target evaluation.
        counts = td.train_df.loc[td.train_df[f"{s.name}_valid"], f"{s.name}_encoded"].value_counts()
        minority = sorted(int(k) for k, v in counts.items() if v == counts.min())
        m["minority_classes"] = minority
        m["minority_recall"] = float(np.mean([m["per_class"]["recall"][k] for k in minority]))


def train_target(
    spec,
    snapshot,
    seed: int,
    pretrained: bool,
    source: Path | None,
    out: Path,
    identity: dict,
    resume: bool,
    device,
    tracker=None,
    probe_epochs: int = 0,
    loader_factory=make_dataloaders,
    measured_trainer=None,
) -> dict:
    td = snapshot.data
    if identity.get("target_id"):
        require(td.extras.get("verified_png_hashes"), "Reviewed target requires checked image loading")
    cfg = copy.deepcopy(snapshot.config)
    cfg["training"]["seed"] = seed
    t = cfg["training"]
    set_global_seed(seed, t["deterministic"])
    out.mkdir(parents=True, exist_ok=True)
    require(not (out / "last_checkpoint.pt").exists() or resume, "Target exists. Use resume or a new configuration.")
    # Identical RNG consumption for fusion/age/head initialization in all three arms.
    if probe_epochs:
        t["phase1"]["epochs"] = probe_epochs
        t["phase2"]["epochs"] = 0
        model = FrozenProbe(spec, t, td.age_enabled, pretrained)
    else:
        model = build_model(spec, t, td.age_enabled, pretrained=pretrained)
    origin_record = verify_initialization(model.backbone, identity, out.parents[1]) if pretrained else None
    if identity.get("imagenet"):
        require(origin_record == identity["imagenet"], "Clean ImageNet tensor digest mismatch")
    if identity.get("imagenet"):
        # Same seed and RNG consumption before the only permitted change, the backbone.
        from sanvia.stage2.export import verify_head_initialization

        verify_head_initialization(model, out.parents[1])
    initial = source or (out / "initial_backbone.pt")
    if source is not None:
        load_export(source, spec, model.backbone)
    else:
        if resume and initial.is_file():
            load_export(initial, spec, model.backbone)
            if pretrained:
                verify_initialization(model.backbone, identity, out.parents[1])
        else:
            export_backbone(
                model.backbone,
                spec,
                initial,
                dict(
                    identity=identity,
                    imagenet=origin_record,
                    origin="imagenet" if pretrained else "smoke_random",
                    preprocessing=cfg["data"]["preprocessing"],
                ),
            )
    protocol = target_protocol(cfg, spec, td, seed, identity["code"])
    ckid = dict(
        config_hash=protocol,
        dataset_id=td.dataset_id,
        split_id=td.split_id,
        backbone_name=spec.name,
        dataset_manifest_hash=td.dataset_manifest_hash,
        initialization_sha256=sha256_file(initial),
        experiment_identity=identity,
    )
    train, val = loader_factory(td, spec, cfg)
    w = {k: torch.tensor(v, dtype=torch.float32) for k, v in td.class_weights.items()}
    criterion = MultiTaskLoss(w["birads"], w["density"], t["loss"]["task_weights"])
    trainer_type = TargetTrainer
    if identity.get("imagenet"):
        from sanvia.clean_stage1.training import RollingTrainer
        from sanvia.stage2.runtime import monitored

        trainer_type = monitored(measured_trainer or RollingTrainer)
    trainer = trainer_type(
        model, cfg, train, val, criterion, device, out, ckid, dict(mlflow_run_id=tracker.run_id if tracker else None), tracker
    )
    if identity.get("imagenet"):
        require(resume or not (out / "resume.json").exists(), "Use resume for an unfinished target")
        trainer.resume_from(out)
    else:
        trainer.last_path = out / "last_checkpoint.pt"
    result = trainer.fit(resume=resume)
    if identity.get("imagenet"):
        from sanvia.utils.io import load_json

        save_json([load_json(file) for file in sorted(out.glob("timing-*.json"))], out / "target_timings.json")
    else:
        save_json(
            [dict(epoch=h["epoch"], epoch_time_s=h["epoch_time_s"]) for h in result["history"]], out / "target_timings.json"
        )
    if measured_trainer:
        save_json(trainer.timings, out / "compute_timings.json")
    history = result.pop("history")
    pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)
    plot_learning_curves(history, t["phase1"]["epochs"], out / "learning_curves.png")
    amp = t["amp"] and device.type == "cuda"
    metrics = evaluate(model, val, criterion, device, amp, include_probabilities=True)
    preds = metrics.pop("predictions").merge(
        td.val_df[["sample_id", "study_id"]], on="sample_id", how="left", validate="one_to_one"
    )
    require(preds.study_id.notna().all() and len(preds) == len(td.val_df), "Validation sample mismatch")
    preds.to_csv(out / "validation_predictions.csv", index=False)
    for s in (td.birads_space, td.density_space):
        m = metrics[s.name]
        plot_confusion_matrix(m["confusion_matrix"], s.class_names, s.name, out / f"confusion_{s.name}.png")
        pd.DataFrame(m["per_class"], index=s.class_names).to_csv(out / f"per_class_{s.name}.csv")
    if not np.isclose(metrics["selection_score"], result["best_score"], rtol=0, atol=1e-8):
        raise ValueError("Best checkpoint failed validation replay")
    add_minority(metrics, td)
    timing = t["inference_timing"]
    metrics["inference_ms_per_batch"] = measure_inference_time(
        model, spec.input_size, device, td.age_enabled, amp, timing["batch_size"], timing["warmup_iters"], timing["iters"]
    )
    save_checkpoint(out / "vindr_best_model.pt", model.state_dict())
    meta = dict(
        identity=identity,
        protocol=protocol,
        initialization_sha256=ckid["initialization_sha256"],
        validation=metrics,
        origin="vindr_finetuned",
        preprocessing=cfg["data"]["preprocessing"],
    )
    export_backbone(model.backbone, spec, out / "vindr_backbone.pt", meta)
    save_json(
        dict(
            meta,
            model_sha256=sha256_file(out / "vindr_best_model.pt"),
            architecture=t,
            age_enabled=td.age_enabled,
            normalizer=td.normalizer.to_dict(),
            age_processor=td.age_processor.to_dict() if td.age_enabled else None,
        ),
        out / "vindr_model_metadata.json",
    )
    summary = dict(
        identity=identity,
        backbone=spec.name,
        seed=seed,
        strategy=identity["strategy"],
        protocol=protocol,
        mode=identity["mode"],
        initial=str(initial.resolve()),
        initial_sha256=ckid["initialization_sha256"],
        directory=str(out.resolve()),
        validation=metrics,
        parameters=model.parameter_counts(),
        model_sha256=sha256_file(out / "vindr_best_model.pt"),
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        history_sha256=sha256_file(out / "training_history.csv"),
        predictions_sha256=sha256_file(out / "validation_predictions.csv"),
        **result,
    )
    save_json(summary, out / "target_summary.json")
    save_json(dict(summary_sha256=sha256_file(out / "target_summary.json"), identity=identity), out / "target_complete.json")
    return summary
