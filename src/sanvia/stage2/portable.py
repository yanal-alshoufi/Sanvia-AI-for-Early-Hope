"""Portable breast classifiers, validation-only selection and verified offline loading."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision

from sanvia.data.pipeline import make_dataloaders
from sanvia.evaluation.evaluator import evaluate
from sanvia.models.backbone_factory import BackboneSpec, get_backbone_spec
from sanvia.models.multitask_model import build_model
from sanvia.stage2.stage1_artifacts import require
from sanvia.training.checkpointing import save_checkpoint
from sanvia.training.losses import MultiTaskLoss
from sanvia.utils.io import load_json, save_json, sha256_file, to_jsonable

FORMAT = "sanvia-breast-v1"


def _restore(meta, state):
    spec = BackboneSpec(**meta["spec"])
    model = build_model(spec, meta["training"], meta["age_enabled"], pretrained=False)
    for key, v in model.state_dict().items():
        require(
            key in state
            and state[key].dtype == v.dtype
            and state[key].shape == v.shape
            and torch.isfinite(state[key]).all().item(),
            f"Invalid model tensor {key}",
        )
    model.load_state_dict(state, strict=True)
    return model.eval()


def load_classifier(path: Path, expected_sha256: str):
    """No network access or pickled model objects. Use a trusted external checksum."""
    path = Path(path)
    require(sha256_file(path) == expected_sha256, "Classifier checksum mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    meta = payload["metadata"]
    require(meta["format"] == FORMAT and meta["official_test_used"] is False, "Invalid classifier record")
    return _restore(meta, payload["state_dict"]), meta


def verify_target(row, folder):
    for filename, key in [
        ("vindr_best_model.pt", "model_sha256"),
        ("training_history.csv", "history_sha256"),
        ("validation_predictions.csv", "predictions_sha256"),
    ]:
        require(sha256_file(folder / filename) == row[key], f"Completed target changed: {filename}")
    history = pd.read_csv(folder / "training_history.csv")
    best = history.loc[history.val_macro_f1_mean.idxmax()]
    require(
        best.epoch == row["best_epoch"]
        and np.isclose(best.val_macro_f1_mean, row["validation"]["selection_score"], rtol=0, atol=1e-8),
        "Target selection mismatch",
    )


def metadata(row, snapshot):
    td = snapshot.data
    cfg = snapshot.config
    return to_jsonable(
        dict(
            format=FORMAT,
            official_test_used=False,
            research_only=True,
            spec=asdict(get_backbone_spec(cfg, row["backbone"])),
            training=cfg["training"],
            preprocessing=cfg["data"]["preprocessing"],
            normalizer=td.normalizer.to_dict(),
            age_enabled=td.age_enabled,
            age_processor=td.age_processor.to_dict() if td.age_enabled else None,
            class_names={s.name: s.class_names for s in (td.birads_space, td.density_space)},
            views=["CC", "MLO"],
            identity=row["identity"],
            protocol=row["protocol"],
            archive_protocol=row.get("archive_protocol"),
            strategy=row["strategy"],
            best_epoch=row["best_epoch"],
            validation=row["validation"],
            source_weights_sha256=row.get("model_sha256") or row["archive_checkpoint_sha256"],
            torch=str(torch.__version__),
            torchvision=str(torchvision.__version__),
        )
    )


def _recover(row, meta, path, snapshot, device):
    require(sha256_file(path) == row["archive_checkpoint_sha256"], "Unmatched archived best.pt")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    require(
        ckpt["epoch"] == meta["best_epoch"]
        and np.isclose(ckpt["best_score"], meta["validation"]["selection_score"], atol=1e-9, rtol=0),
        "Recovered checkpoint epoch mismatch",
    )
    state = ckpt["model_state_dict"]
    model = _restore(meta, state).to(device)
    td = snapshot.data
    _, val = make_dataloaders(td, BackboneSpec(**meta["spec"]), snapshot.config)
    w = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in td.class_weights.items()}
    criterion = MultiTaskLoss(w["birads"], w["density"], meta["training"]["loss"]["task_weights"]).to(device)
    pred = evaluate(model, val, criterion, device, False, include_probabilities=True)["predictions"]
    original = pd.read_csv(row["prediction_file"], dtype={"sample_id": str}, keep_default_na=False)
    pred = pred.set_index("sample_id", verify_integrity=True).sort_index()
    original = original.set_index("sample_id", verify_integrity=True).sort_index()
    require(pred.index.equals(original.index), "Recovered validation sample mismatch")
    for col in pred:
        if "_prob_" in col or col.endswith("_pred"):
            require(np.allclose(pred[col], original[col], rtol=1e-5, atol=1e-6), "Recovered validation predictions differ")
    return state


def package(row, snapshot, dest, device, recovered=None):
    """Package only a full target model. Never fall back to an encoder or a runner-up."""
    name = row["backbone"]
    meta = metadata(row, snapshot)
    filename = f"{name}-42-{row['strategy']}.sanvia"
    path = dest / filename
    marker = path.with_suffix(".json")
    if marker.exists():
        info = load_json(marker)
        _, existing = load_classifier(path, info["sha256"])
        require(existing == meta and info["file"] == filename, "Conflicting previous classifier")
        return info
    if row.get("archived"):
        if not recovered or not (Path(recovered) / name / "42" / "best.pt").is_file():
            return dict(
                status="BLOCKED", reason="Missing matching clean best.pt", expected_sha256=row["archive_checkpoint_sha256"]
            )
        state = _recover(row, meta, Path(recovered) / name / "42" / "best.pt", snapshot, device)
    else:
        folder = Path(row["directory"])
        verify_target(row, folder)
        state = torch.load(folder / "vindr_best_model.pt", map_location="cpu", weights_only=True)
    dest.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        save_checkpoint(path, dict(metadata=meta, state_dict=state))
    digest = sha256_file(path)
    restored, existing = load_classifier(path, digest)
    restored_state = restored.state_dict()
    require(
        existing == meta
        and state.keys() == restored_state.keys()
        and all(torch.equal(v, restored_state[k]) for k, v in state.items()),
        "Classifier round-trip mismatch",
    )
    info = dict(
        file=filename,
        status="VERIFIED",
        sha256=digest,
        bytes=path.stat().st_size,
        score=row["validation"]["selection_score"],
        strategy=row["strategy"],
        epoch=row["best_epoch"],
    )
    save_json(info, marker)
    return info


def handoff_classifiers(rows, report, snapshot, dest, device, recovered=None):
    from sanvia.stage2.references import ARMS, BACKBONES

    require(
        report["mode"] == "full" and report["eligible_for_handoff"] and report["official_test_used"] is False,
        "Only full results qualify",
    )
    index = {(r["backbone"], r["strategy"]): r for r in rows}
    require(
        len(rows) == 9
        and set(index) == {(b, a) for b in BACKBONES for a in ARMS}
        and all(r["mode"] == "full" and r["seed"] == 42 for r in rows),
        "Incomplete full matrix",
    )
    choices = {}
    for name in BACKBONES:
        decision = report["decisions"][name]
        arm = decision["strategy"]
        row = index[name, arm]
        raw = max(ARMS, key=lambda a: index[name, a]["validation"]["selection_score"])
        adapted = max(ARMS[1:], key=lambda a: index[name, a]["validation"]["selection_score"])
        result = package(row, snapshot, dest, device, recovered)
        choices[name] = dict(selected=arm, highest_score_arm=raw, best_adapted_arm=adapted, **result)
        if adapted not in {arm, raw}:
            choices[name]["adapted_backup"] = package(index[name, adapted], snapshot, dest / "adapted_only", device)
        if raw != arm:
            choices[name]["highest_score_backup"] = package(index[name, raw], snapshot, dest / "score_only", device, recovered)
        save_json(
            dict(
                complete=len(choices) == 3 and all(c["status"] == "VERIFIED" for c in choices.values()),
                classifiers=choices,
                official_test_used=False,
            ),
            dest / "manifest.json",
        )
    return choices


def classifier_entries(entry):
    return [
        ("", entry),
        ("score_only/", entry.get("highest_score_backup", {})),
        ("adapted_only/", entry.get("adapted_backup", {})),
    ]


def download_bundle(dest: Path):
    """Allowlist only model packages, aggregate comparisons and a portable manifest."""
    import zipfile

    manifest = load_json(dest / "manifest.json")
    records = manifest["classifiers"]
    files = [dest / "manifest.json"]
    for name, entry in records.items():
        for folder, info in classifier_entries(entry):
            base = dest / folder
            if info.get("status") == "VERIFIED":
                path = base / info["file"]
                require(path.name == info["file"] and not path.is_symlink() and path.suffix == ".sanvia", "Invalid package path")
                model, meta = load_classifier(path, info["sha256"])
                require(
                    meta["spec"]["name"] == name
                    and meta["strategy"] == info["strategy"]
                    and (base != dest or info["strategy"] == entry["selected"]),
                    "Wrong model package",
                )
                del model
                files.append(path)
    for filename in (
        "selection_report.json",
        "seed_results.csv",
        "paired_differences.csv",
        "class_changes.csv",
        "bootstrap.json",
    ):
        path = dest.parent / "comparison" / filename
        if path.is_file():
            files.append(path)
    status = "complete" if manifest["complete"] else "partial"
    path = dest.parent / f"SANVIA-{dest.parent.name}-{status}.zip"
    tmp = path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as archive:
        for file in files:
            name = Path("stage3_handoff") / file.relative_to(dest) if file.is_relative_to(dest) else file.relative_to(dest.parent)
            archive.write(file, name.as_posix())
    with zipfile.ZipFile(tmp) as archive:
        require(archive.testzip() is None, "Download archive failed CRC verification")
    tmp.replace(path)
    return path, sha256_file(path)
