"""Validate read-only clean Stage 1 evidence without loading any test images."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from sanvia.clean_stage1.benchmark import read_completed
from sanvia.clean_stage1.protocol import NAMES, development_files, expand, protocol_record
from sanvia.clean_stage1.selection import SEEDS, TASKS
from sanvia.evaluation.metrics import compute_task_metrics
from sanvia.models.backbone_factory import get_backbone_spec
from sanvia.stage2.stage1_artifacts import require
from sanvia.stage2.target import add_minority, target_protocol
from sanvia.stage2.target_integrity import _fitted
from sanvia.utils.config import config_hash
from sanvia.utils.io import load_json, sha256_file

BACKBONES = ("ConvNeXt-Tiny", "Swin-V2-T", "ResNet50")
ARMS = ("imagenet", "sequential", "multi-dataset")
PIN = "bd307cc3d78e457409f27f4d735b87ba70022529"
PIN_CODE = "c8a132d5155eb34954092dbc027a913a2cffc736cc01097d77b11a347dc897f9"


def clean_snapshot(target):
    """Preserve the two historical selections used to authenticate V2."""
    cfg = expand(target.snapshot.config)
    return replace(target.snapshot, config=cfg, selected=list(BACKBONES))


def validate_predictions(td, path, metrics):
    frame = pd.read_csv(path, dtype={"sample_id": str, "study_id": str}, keep_default_na=False, float_precision="round_trip")
    truth = td.val_df.set_index("sample_id", verify_integrity=True).sort_index()
    frame = frame.set_index("sample_id", verify_integrity=True).sort_index()
    require(frame.index.equals(truth.index) and frame.study_id.equals(truth.study_id), "Validation identity mismatch")
    for task, width in TASKS.items():
        mask = frame[task + "_valid"]
        require(mask.dtype == bool and np.array_equal(mask, truth[task + "_valid"]), "Validation mask mismatch")
        labels = frame.loc[mask, task + "_true"].to_numpy()
        require(np.array_equal(labels, truth.loc[mask, task + "_encoded"]), "Validation label mismatch")
        probs = frame.loc[mask, [f"{task}_prob_{i}" for i in range(width)]].to_numpy()
        pred = frame.loc[mask, task + "_pred"].to_numpy()
        require(
            np.isfinite(probs).all()
            and (probs >= 0).all()
            and (probs <= 1).all()
            and np.allclose(probs.sum(1), 1, atol=1e-6, rtol=0)
            and np.array_equal(pred, probs.argmax(1)),
            "Invalid validation probabilities",
        )
        actual = compute_task_metrics(labels, pred, probs, width)
        for field in ("confusion_matrix", "macro_f1", "macro_recall", "accuracy", "qwk", "macro_auc"):
            require(np.allclose(actual[field], metrics[task][field], rtol=0, atol=1e-7), f"Inconsistent {task} {field}")
        for field in ("support", "precision", "recall", "f1"):
            require(
                np.allclose(
                    actual["per_class"][field],
                    np.asarray(metrics[task]["per_class"][field], dtype=float),
                    rtol=0,
                    atol=1e-8,
                    equal_nan=True,
                ),
                f"Inconsistent {task} {field}",
            )
    require(
        np.isclose(metrics["selection_score"], np.mean([metrics[t]["macro_f1"] for t in TASKS]), rtol=0, atol=1e-10),
        "Inconsistent validation score",
    )


def check_archive(target, snapshot, root: Path, selection_sha256: str):
    """Anchor all three references to a separately recorded private selection digest."""
    td = snapshot.data
    protocol = load_json(root / "protocol.json")
    key = config_hash(protocol, 64)
    require(key == root.name, "Clean protocol folder digest mismatch")
    expected = protocol_record(target, snapshot.config, PIN_CODE, PIN)
    fields = sorted(f for f in set(expected) | set(protocol) if expected.get(f) != protocol.get(f))
    require(protocol == expected, f"Unmatched clean protocol fields {fields}. Review differences before training.")
    require(_fitted(td) == protocol["fitted"] and td.age_enabled, "Train-derived fit mismatch")
    jobs = development_files(td)
    require(
        len(jobs) == 2 * (len(td.train_df) + len(td.val_df)) and all(len(x) == 64 for x in jobs.values()),
        "Incomplete development fingerprints",
    )
    return _read_evidence(snapshot, root, key, selection_sha256)


def _read_evidence(snapshot, root, key, selection_sha256):
    """Replay aggregate and row evidence independently from the training runtime check."""
    td = snapshot.data
    path = root / "selection.json"
    require(sha256_file(path) == selection_sha256, "Clean selection digest mismatch")
    selection = load_json(path)
    require(
        selection["protocol"] == key
        and selection["manifest"] == td.dataset_manifest_hash
        and selection["split"] == td.split_id
        and selection["status"] == "complete"
        and selection["official_test_used"] is False
        and selection["selected"] == list(BACKBONES[:2]),
        "Clean selection mismatch",
    )
    pins = {(r["model"], r["seed"]): r["completion_sha256"] for r in selection["runs"]}
    require(
        len(selection["runs"]) == 24 and set(pins) == {(m, b) for m in NAMES for b in SEEDS}, "Invalid clean selection matrix"
    )
    results = {}
    for name in BACKBONES:
        folder = root / name / "42"
        require(sha256_file(folder / "complete.json") == pins[name, 42], "Completion digest mismatch")
        r = read_completed(folder, key, name, 42)
        i = r["identity"]
        spec = get_backbone_spec(snapshot.config, name)
        require(
            i
            == dict(
                config_hash=key,
                backbone_name=name,
                seed=42,
                dataset_id=td.dataset_id,
                split_id=td.split_id,
                dataset_manifest_hash=td.dataset_manifest_hash,
                initialization=i["initialization"],
            )
            and i["initialization"]["weights"] == f"{spec.weights_enum}.{spec.weights_name}"
            and len(i["initialization"]["tensor_sha256"]) == 64,
            "Baseline initialization or study identity mismatch",
        )
        hist = pd.read_csv(folder / "history.csv")
        best = hist.loc[hist.val_macro_f1_mean.idxmax()]
        require(
            list(hist.epoch) == list(range(1, r["epochs_run"] + 1))
            and r["epochs_run"] <= 24
            and best.epoch == r["best_epoch"]
            and np.allclose(
                [best.val_macro_f1_mean, r["best_score"], best.train_macro_f1_mean - best.val_macro_f1_mean],
                [r["validation"]["selection_score"]] * 2 + [r["gap"]],
                rtol=0,
                atol=1e-9,
            ),
            "Baseline best epoch or gap mismatch",
        )
        validate_predictions(td, folder / "predictions.csv", r["validation"])
        add_minority(r["validation"], td)
        r["predictions_sha256"] = load_json(folder / "complete.json")["files"]["predictions.csv"]
        results[name] = r
    return results


def reference_row(root, record, snapshot, identity):
    name = identity["backbone"]
    require(identity["strategy"] == "imagenet" and identity["seed"] == 42 and record["backbone"] == name, "Baseline arm mismatch")
    path = root / name / "42" / "predictions.csv"
    spec = get_backbone_spec(snapshot.config, name)
    return dict(
        identity=identity,
        backbone=name,
        seed=42,
        strategy="imagenet",
        mode=identity["mode"],
        protocol=target_protocol(snapshot.config, spec, snapshot.data, 42, identity["code"]),
        archive_protocol=record["protocol"],
        archive_checkpoint_sha256=record["best_local_sha256"],
        archived=True,
        prediction_file=str(path),
        predictions_sha256=record["predictions_sha256"],
        **{k: record[k] for k in ("best_epoch", "train_val_f1_gap", "peak_gpu_mb", "training_time_s", "device", "validation")},
    )
