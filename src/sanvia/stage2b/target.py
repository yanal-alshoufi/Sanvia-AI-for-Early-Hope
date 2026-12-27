"""Retain the clean trainer's optimization, tie, early stopping and RNG semantics."""

import math
from time import perf_counter as clock

import torch

from sanvia.evaluation.evaluator import evaluate
from sanvia.models.multitask_model import build_model
from sanvia.stage2.export import load_export, verify_head_initialization, verify_initialization
from sanvia.stage2.references import validate_predictions
from sanvia.stage2.stage1_artifacts import require
from sanvia.stage2.target import TargetTrainer, target_protocol
from sanvia.training.checkpointing import load_checkpoint, save_checkpoint
from sanvia.training.losses import MultiTaskLoss
from sanvia.utils.io import load_json, save_json, sha256_file
from sanvia.utils.seed import set_global_seed

from .trainability import inventory


def validation_hook(trainer):
    def collect(module, args, result):
        out, b = args
        require(
            torch.isfinite(result[0]) and all(torch.isfinite(v).all() for v in out.values()), "Nonfinite target loss or logits"
        )
        require(any(b[k + "_mask"].any() for k in out), "Empty target batch")
        if not trainer.model.training:
            m = b["birads_mask"]
            trainer.observed.append(torch.stack([b["birads"][m], out["birads"][m].argmax(1)]))

    return collect


class MatchedTrainer(TargetTrainer):
    def _train_epoch(self):
        self.started = clock()
        self.observed = []
        self.detail = inventory(self.model)
        self.detail["rates"] = [g["lr"] for g in self.optimizer.param_groups]
        result = super()._train_epoch()
        self.train_s = clock() - self.started
        return result

    def _restore(self, ckpt):
        require(
            ckpt["key"] == self.run.key and ckpt["part"] == "target" and ckpt["step"] == ckpt["state"]["epoch"],
            "Bad target journal",
        )
        state = ckpt["state"]
        save_checkpoint(self.best_path, state.pop("best_model"))
        return super()._restore(state)

    def _save_epoch(self, payload, improved):
        rec = self.history[-1]
        e = rec["epoch"]
        require(
            all(math.isfinite(rec[k]) for k in ("train_loss", "val_loss", "val_macro_f1_mean", "train_macro_f1_mean")),
            "Invalid epoch",
        )
        y, p = torch.cat(self.observed, dim=1).cpu()

        def rate(a, b):
            return float(b[a].float().mean()) if a.any() else None

        if self.phase == 1:
            rec["lr_backbone"] = 0.0
        rec.update(
            recall4=rate(y == 3, p == 3),
            recall5=rate(y == 4, p == 4),
            sensitivity=rate(y >= 3, p >= 3),
            train_s=self.train_s,
            validation_s=rec["epoch_time_s"] - self.train_s,
            trainability=self.detail,
        )
        if improved:
            save_checkpoint(self.best_path, {k: payload[k] for k in ("model_state_dict", "epoch", "best_score")})
        payload.update(
            best_model=load_checkpoint(self.best_path), successful_updates=e * math.ceil(len(self.train_loader) / self.accum)
        )
        times = self.run.commit("target", e, payload, ["best"] if improved else [])
        self.run.update(
            "RUNNING",
            target_epochs=e,
            phase=f"target-{self.phase}",
            best_epoch=self.best_epoch,
            best_score=self.best_score,
            target_s=sum(r["epoch_time_s"] for r in self.history),
        )
        eta = (self.f_epochs + self.t_epochs - e) * (self.run.record["target_s"] / e + times["local_s"] + times["backup_s"])
        print(
            self.run.identity["strategy"],
            f"target {e}/{self.f_epochs + self.t_epochs}",
            {
                k: rec[k]
                for k in (
                    "phase",
                    "train_loss",
                    "val_loss",
                    "val_macro_f1_birads",
                    "val_macro_f1_density",
                    "val_macro_f1_mean",
                    "val_qwk_birads",
                    "recall4",
                    "recall5",
                    "sensitivity",
                    "peak_gpu_mb",
                )
            },
            "parameters",
            self.detail["model_trainable"],
            "best",
            self.best_epoch,
            "patience",
            self.early.counter,
            "ETA min",
            round(eta / 60, 1),
            "durable",
            self.run.record["durable"],
            flush=True,
        )
        if self.interrupt == e:
            raise InterruptedError("Synthetic target interruption")


def fit_target(run, snapshot, spec, source, device, loaders, interrupt=None):
    ident = run.identity
    td, cfg = snapshot.data, snapshot.config
    t = cfg["training"]
    require((source is None) == (ident["strategy"] == "A0"), "Encoder required only for adaptation")
    if source:
        meta = load_json(source.with_name("encoder_metadata.json"))
        require(
            meta["identity"] == ident and meta["selected_by"] == "stage_end" and meta["updates"] == 600,
            "Wrong source initialization",
        )
    set_global_seed(42, t["deterministic"])
    model = build_model(spec, t, td.age_enabled, pretrained=ident["scope"] != "synthetic")
    require(verify_initialization(model.backbone, ident, run.root.parent) == ident["imagenet"], "Target ImageNet mismatch")
    verify_head_initialization(model, run.root.parent)
    if source:
        load_export(source, spec, model.backbone)
    folder = run.root / "target"
    folder.mkdir(parents=True, exist_ok=True)
    train, val = loaders(td, spec, cfg)
    weights = {k: torch.tensor(v, dtype=torch.float32) for k, v in td.class_weights.items()}
    require(all(torch.isfinite(v).all() and (v > 0).all() for v in weights.values()), "Missing mandatory target class")
    criterion = MultiTaskLoss(weights["birads"], weights["density"], t["loss"]["task_weights"])
    key = target_protocol(cfg, spec, td, 42, ident["code"])
    ckid = dict(
        config_hash=key,
        dataset_id=td.dataset_id,
        split_id=td.split_id,
        backbone_name=spec.name,
        dataset_manifest_hash=td.dataset_manifest_hash,
        initialization_sha256=sha256_file(source) if source else ident["imagenet"]["tensor_sha256"],
        experiment_identity=ident,
    )
    trainer = MatchedTrainer(model, cfg, train, val, criterion, device, folder, ckid)
    trainer.run, trainer.interrupt = run, interrupt
    ck = run.restore("target")
    if ck:
        trainer.last_path = folder / f"state-{ck['step']}.pt"
        del ck
    else:
        trainer.best_path.unlink(missing_ok=True)
    hook = criterion.register_forward_hook(validation_hook(trainer))
    result = trainer.fit(resume=True)
    hook.remove()
    with torch.inference_mode():
        metrics = evaluate(model, val, criterion, device, False, include_probabilities=True)
        # Same unaugmented evaluation on the best classifier, after selection.
        clean, _ = loaders(td, spec, cfg)
        clean.dataset.aug = None
        training = evaluate(model, clean, criterion, device, False)
    require(math.isclose(metrics["selection_score"], result["best_score"], abs_tol=1e-8), "Replay mismatch")
    preds = metrics.pop("predictions").merge(td.val_df[["sample_id", "study_id"]], on="sample_id", validate="one_to_one")
    preds.to_csv(folder / "predictions.csv", index=False)
    validate_predictions(td, folder / "predictions.csv", metrics)
    save_checkpoint(folder / "classifier.pt", model.state_dict())
    result.update(
        validation=metrics,
        eval_gap=training["selection_score"] - metrics["selection_score"],
        protocol=key,
        identity=ident,
        initialization_sha256=ckid["initialization_sha256"],
        official_test_used=False,
    )
    save_json(result, folder / "summary.json")
    run.update("TARGET_COMPLETE")
    run.seal("target", ["summary.json", "predictions.csv", "classifier.pt"])
    return result
