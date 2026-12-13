"""Read a private Stage 1 output snapshot without running its indexing or audit pipeline."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from sanvia.data.age_processing import AgeProcessor
from sanvia.data.labels import build_label_spaces
from sanvia.data.pipeline import TrainingData
from sanvia.data.preprocessing import IntensityNormalizer, fit_global_window
from sanvia.data.splitting import compute_split_id
from sanvia.evaluation.backbone_comparison import select_top_backbones
from sanvia.mlops.data_versioning import compute_dataset_id, manifest_checksum
from sanvia.models.backbone_factory import get_backbone_spec, weights_metadata
from sanvia.training.losses import compute_class_weights
from sanvia.utils.config import config_hash, run_config_subset, validate_config
from sanvia.utils.io import load_json, sha256_file


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def local_path(root: Path, relative: str) -> Path:
    """Reject stale absolute paths and symlinks escaping the configured dataset root."""
    path = (root / relative).resolve()
    require(not Path(relative).is_absolute() and path.is_relative_to(root.resolve()), f"Unsafe relative path {relative!r}")
    return path


@dataclass
class Snapshot:
    config: dict
    selected: list[str]
    data: TrainingData
    baselines: dict
    report: dict
    png_hashes: set[str]


@dataclass
class TargetManifest:
    studies: dict[str, str]
    rows: list[dict]
    references: list[dict]
    png_hashes: set[str]
    sizes: dict[str, int]


def read_manifest(root: Path, cfg: dict, dataset: dict) -> TargetManifest:
    """Authenticate the historical assignments. Metadata alone never authorizes training."""
    splits = root / "splits"
    study_partitions = {}
    groups = []
    files = {}
    settings = cfg["data"]["split"]
    for partition in ("train", "validation", "official_test"):
        path = splits / f"{partition}_studies.csv"
        files[path.name] = sha256_file(path)
        frame = pd.read_csv(path, dtype=str, keep_default_na=False, usecols=["study_id", "official_split", "final_split"])
        official = settings["official_test_value" if partition == "official_test" else "official_train_value"]
        ids = frame.study_id.tolist()
        require(
            ids and all(ids) and len(set(ids)) == len(ids) and not set(ids).intersection(study_partitions),
            "Overlapping or missing study IDs",
        )
        require(
            set(frame.official_split) == {official} and set(frame.final_split) == {partition},
            f"Incorrect study partition in {path}",
        )
        study_partitions.update(dict.fromkeys(ids, partition))
        groups.append(sorted(ids))
    digest = manifest_checksum(pd.DataFrame({"f": list(files), "h": list(files.values())}))
    summary = load_json(splits / "split_summary.json")
    sid = compute_split_id(settings["seed"], settings["val_fraction"], summary["stratification_level"], *groups)
    require(
        digest == dataset["split_manifest_checksum"] and sid == dataset["split_id"] == summary["split_id"],
        "Stage 1 split fingerprint mismatch",
    )
    path = splits / "final_sample_manifest.csv"
    require(sha256_file(path) == dataset["sample_manifest_checksum"], "Stage 1 sample manifest checksum mismatch")
    png_path = root / "manifests/png_image_manifest.csv"
    require(
        manifest_checksum(pd.read_csv(png_path)) == dataset["png_manifest_checksum"], "Stage 1 PNG manifest checksum mismatch"
    )
    require(
        compute_dataset_id(dataset["csv_checksums"], dataset["png_manifest_checksum"]) == dataset["dataset_id"],
        "Stage 1 dataset ID mismatch",
    )
    index = pd.read_csv(png_path, dtype=str, keep_default_na=False).set_index("relative_path", verify_integrity=True)
    rows = []
    references = []
    seen = set()
    require(index.sha256.str.fullmatch(r"[0-9a-fA-F]{64}").all(), "Invalid or missing PNG SHA-256")
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            part = study_partitions.get(row["study_id"])
            require(
                part in {"train", "validation", "official_test"} and row["final_split"] == part, "Sample/study split mismatch"
            )
            official = settings["official_test_value" if part == "official_test" else "official_train_value"]
            require(row["official_split"] == official, "Sample official assignment mismatch")
            for view in ("cc", "mlo"):
                rel = row[f"{view}_image_relpath"]
                entry = index.loc[rel]
                require(
                    entry.image_id.strip() and entry.image_id == row[f"{view}_image_id"],
                    "Image identifier disagrees with PNG manifest",
                )
                require(
                    rel and not Path(rel).is_absolute() and ".." not in Path(rel).parts and Path(rel).as_posix() == rel,
                    "Unsafe image reference",
                )
                require(rel not in seen, "Repeated target path or official-test alias")
                seen.add(rel)
                references.append(
                    dict(
                        study_id=row["study_id"],
                        sample_id=row["sample_id"],
                        laterality=row["laterality"],
                        view=view,
                        partition=part,
                        image_id=entry.image_id,
                        relative_path=rel,
                        sha256=entry.sha256.lower(),
                    )
                )
            rows.append(row)
    require(len({r["sample_id"] for r in rows}) == len(rows), "Repeated target sample")
    return TargetManifest(
        study_partitions, rows, references, set(index.sha256.str.lower()), index.file_size.astype(int).to_dict()
    )


def enforce_split_integrity(references: list[dict]) -> None:
    image_splits = {}
    for ref in references:
        part = ref["partition"]
        require(image_splits.setdefault(ref["sha256"], part) == part, "Image fingerprint crosses target splits")


def development_path(images: Path, ref: dict) -> Path:
    require(ref["partition"] in ("train", "validation"), "Official test image access prohibited")
    rel = ref["relative_path"]
    actual = local_path(images, rel)
    require(actual == images.resolve() / rel, "Symlinked target image paths are prohibited")
    return actual


def read_target(
    root: Path, images: Path, cfg: dict, dataset: dict, development: dict | None = None
) -> tuple[TrainingData, set[str]]:
    """Strict direct reader. Only an independently derived clean split can resolve conflicts."""
    manifest = read_manifest(root, cfg, dataset)
    enforce_split_integrity(manifest.references)
    paths = {}
    for ref in manifest.references:
        if ref["partition"] == "official_test":
            continue
        rel = ref["relative_path"]
        actual = development_path(images, ref)
        if development is not None:
            from sanvia.stage2.integrity import inspect_file

            development[rel] = inspect_file(actual)
            digest = development[rel]["sha256"]
        else:
            digest = sha256_file(actual)
        require(digest == ref["sha256"], f"Changed eligible VinDr image {rel}")
        paths[rel] = str(actual)
    return historical_fit(root, cfg, dataset, manifest.rows, paths), manifest.png_hashes


def fit_target(cfg, dataset, rows, paths, age_report, *, reviewed_window=None) -> TrainingData:
    """Fit on train only. An authenticated replay may restore its previously fitted intensity window."""
    rows = [r for r in rows if r["final_split"] != "official_test"]
    require(bool(rows), "No retained development samples")
    frame = pd.DataFrame(rows)
    require(
        not frame.sample_id.duplicated().any() and set(frame.final_split) == {"train", "validation"},
        "Invalid eligible target sample identities",
    )
    for view in ("cc", "mlo"):
        frame[f"{view}_image_path"] = [paths[rel] for rel in frame[f"{view}_image_relpath"]]
    spaces = build_label_spaces(cfg)
    for space in spaces:
        task = space.name
        mask = frame[f"{task}_valid"].map({"True": True, "False": False})
        require(mask.notna().all(), f"Invalid {task} mask")
        frame[f"{task}_valid"] = mask
        frame[f"{task}_encoded"] = pd.to_numeric(frame[f"{task}_encoded"])
        raw = frame.loc[mask, f"{task}_original"].str.strip().str.upper().map(space.mapping)
        require(raw.notna().all() and (raw == frame.loc[mask, f"{task}_encoded"]).all(), f"Invalid {task} encoding")
    frame["age"] = pd.to_numeric(frame.age)
    train, val = [frame[frame.final_split == p].reset_index(drop=True) for p in ("train", "validation")]
    norm_cfg = cfg["data"]["normalization"]
    normalizer = IntensityNormalizer()
    if reviewed_window is not None:
        normalizer = IntensityNormalizer.from_dict(reviewed_window)
        require(normalizer.strategy == norm_cfg["strategy"], "Reviewed normalization strategy changed")
    elif norm_cfg["strategy"] == "global_window":
        normalizer = fit_global_window(
            pd.concat([train.cc_image_path, train.mlo_image_path]).tolist(), norm_cfg, cfg["project"]["seed"]
        )
    age = AgeProcessor().fit(train.drop_duplicates("study_id").age.to_numpy()) if age_report["enabled"] else None
    weights = {}
    for space in spaces:
        labels = train.loc[train[f"{space.name}_valid"], f"{space.name}_encoded"].astype(int)
        weights[space.name] = compute_class_weights(
            labels.to_numpy(), space.num_classes, cfg["training"]["class_weights"]["scheme"]
        )
    return TrainingData(
        train,
        val,
        *spaces,
        normalizer,
        weights,
        bool(age),
        age,
        age_report["reason"],
        dataset["dataset_id"],
        dataset["dataset_manifest_hash"],
        dataset["split_id"],
    )


def historical_fit(root, cfg, dataset, rows, paths, *, reviewed=False):
    fitted = load_json(root / "preprocessing/fitted_preprocessing.json")
    td = fit_target(
        cfg,
        dataset,
        rows,
        paths,
        load_json(root / "splits/age_report.json"),
        reviewed_window=fitted["normalizer"] if reviewed else None,
    )
    require(td.normalizer.to_dict() == fitted["normalizer"], "Stage 1 normalizer differs from the original train-only fit")
    require(td.age_enabled == bool(fitted["age_processor"]), "Inconsistent age artifacts")
    if td.age_enabled:
        require(
            all(np.isclose(fitted["age_processor"][k], v) for k, v in td.age_processor.to_dict().items()),
            "Age processor differs from training-only fit",
        )
        td.age_processor = AgeProcessor.from_dict(fitted["age_processor"])
    for task, values in td.class_weights.items():
        require(np.allclose(values, fitted["class_weights"][task]), "Target class weights differ from training-only fit")
    return td


def read_snapshot(root: Path, images: Path, pair: list[str] | None = None, development: dict | None = None) -> Snapshot:
    cfg, report, selected = read_selection(root, pair)
    td, hashes = read_target(root, images, cfg, report["dataset"], development)
    return historical_snapshot(root, cfg, report, selected, td, hashes)


def read_selection(root: Path, pair: list[str] | None = None):
    reports = root / "reports"
    report = load_json(reports / "reproducibility_report.json")
    decision = load_json(reports / "selection_decision.json")
    cfg = yaml.safe_load((reports / "resolved_config.yaml").read_text())
    validate_config(cfg)
    require(report["official_test_used"] is False and decision == report["final_selection"], "Unverified Stage 1 selection")
    require(config_hash(cfg) == report["config_hash"], "Stage 1 resolved configuration mismatch")
    comparison = pd.DataFrame(decision["comparison"])
    configured = {b["name"] for b in cfg["backbones"]}
    require(comparison.backbone.is_unique and set(comparison.backbone) == configured, "Incomplete Stage 1 validation comparison")
    expected_scores = (comparison.birads_macro_f1 + comparison.density_macro_f1) / 2
    require(
        np.allclose(expected_scores, comparison.selection_score, equal_nan=True),
        "Stage 1 comparison score disagrees with validation tasks",
    )
    policy = cfg["selection"]
    ranked = comparison.sort_values("selection_score", ascending=False, kind="stable", na_position="last")
    verified = select_top_backbones(ranked, 2, policy["min_birads_f1_fraction_of_best"], policy["max_overfit_gap"])
    require(verified["selected"] == decision["selected"], "Stage 1 selection disagrees with recorded validation ranking")
    selected = pair if pair is not None else decision["selected"]
    require(len(selected) == 2 and len(set(selected)) == 2, "Exactly two distinct backbones required")
    dataset = load_json(root / "manifests/dataset_manifest.json")
    require(dataset == report["dataset"], "Dataset and reproducibility report disagree")
    return cfg, report, selected


def historical_snapshot(root, cfg, report, selected, td, hashes):
    """Match the original checkpoints and validation files against historical data only."""
    baselines = {}
    for name in selected:
        spec = get_backbone_spec(cfg, name)
        runs = [e for e in report["experiments"] if e["backbone"] == name]
        require(len(runs) == 1, f"Expected one Stage 1 run for {name}")
        run = local_path(root / "checkpoints", f"{name}/{runs[0]['run_id']}")
        summary = load_json(run / "run_summary.json")
        expected = dict(
            backbone=name,
            run_id=runs[0]["run_id"],
            dataset_id=td.dataset_id,
            split_id=td.split_id,
            input_size=spec.input_size,
            weights_identifier=weights_metadata(spec)["weights_identifier"],
            config_hash=config_hash(run_config_subset(cfg, name)),
            git_commit=report["git"].get("commit"),
        )
        issues = [k for k, v in expected.items() if summary.get(k) != v]
        run_cfg = yaml.safe_load((run / "resolved_config.yaml").read_text())
        if run_config_subset(run_cfg, name) != run_config_subset(cfg, name):
            issues.append("resolved target protocol")
        if summary["validation"]["selection_score"] != runs[0]["validation_selection_score"]:
            issues.append("validation metrics")
        predictions = run / "validation_predictions.csv"
        if predictions.exists():
            ids = pd.read_csv(predictions, usecols=["sample_id"], dtype=str).sample_id
            if sorted(ids) != sorted(td.val_df.sample_id):
                issues.append("eligible validation samples")
        # Old summaries record the enum even when pretrained=False. Matched
        # reproduction supplies positive provenance for each seed and package version.
        pre = dict(normalizer=td.normalizer.to_dict(), input_size=spec.input_size, **cfg["data"]["preprocessing"])
        if summary.get("preprocessing_hash") != config_hash(pre):
            issues.append("preprocessing hash")
        baseline_file = run / "best.pt"
        if baseline_file.is_file():
            from sanvia.training.checkpointing import load_checkpoint

            checkpoint = load_checkpoint(baseline_file)
            for k, v in dict(
                model_config={
                    **spec.__dict__,
                    "use_age": td.age_enabled,
                    **{k: cfg["training"][k] for k in ("fusion", "head", "age_branch")},
                },
                preprocessing_config=pre,
                class_weights={k: v.tolist() for k, v in td.class_weights.items()},
                age_processor=td.age_processor.to_dict() if td.age_enabled else None,
                seed=cfg["training"]["seed"],
                dataset_manifest_hash=td.dataset_manifest_hash,
                backbone_name=name,
                split_id=td.split_id,
                weights_identifier=expected["weights_identifier"],
            ).items():
                if checkpoint.get(k) != v:
                    issues.append("checkpoint " + k)
            del checkpoint
        issues.append("historical summary does not prove ImageNet initialization")
        baselines[name] = dict(summary=summary, checkpoint=run / "best.pt", predictions=predictions, incompatibilities=issues)
    return Snapshot(cfg, list(selected), td, baselines, report, hashes)


def verify_reference(snapshot: Snapshot, root: Path, reference: dict) -> dict:
    """Compare independently computed evidence with user-supplied acceptance assertions."""
    splits = root / "splits"
    partitions = ("train", "validation", "official_test")
    counts = pd.read_csv(splits / "final_sample_manifest.csv", usecols=["final_split"]).final_split.value_counts().to_dict()
    observed = dict(
        split_id=snapshot.data.split_id,
        seed=snapshot.config["data"]["split"]["seed"],
        studies={k: len(pd.read_csv(splits / f"{k}_studies.csv", usecols=["study_id"])) for k in partitions},
        samples=counts,
        runs={},
    )
    for k in ("split_id", "seed", "studies", "samples"):
        require(observed[k] == reference[k], f"Original Stage 1 {k} differs from the expected snapshot: {observed[k]}")
    require(set(snapshot.selected) == set(reference["runs"]), "Unexpected Stage 1 backbone selection")
    comparison = {r["backbone"]: r for r in snapshot.report["final_selection"]["comparison"]}
    for name in snapshot.selected:
        baseline = snapshot.baselines[name]
        for file in ("checkpoint", "predictions"):
            require(baseline[file].is_file(), f"Restore the original Stage 1 {file} at {baseline[file]}")
        conflicts = [k for k in baseline["incompatibilities"] if not k.startswith("historical summary")]
        require(not conflicts, f"Incompatible original {name} artifacts: {conflicts}")
        summary = baseline["summary"]
        val = summary["validation"]
        actual = dict(
            run_id=summary["run_id"],
            input_size=summary["input_size"],
            birads=val["birads"]["macro_f1"],
            density=val["density"]["macro_f1"],
            score=val["selection_score"],
        )
        expected = reference["runs"][name]
        for k, field in dict(
            run_id="run_id",
            input_size="input_size",
            birads="birads_macro_f1",
            density="density_macro_f1",
            score="selection_score",
        ).items():
            matches = (
                actual[k] == expected[k]
                if k in {"run_id", "input_size"}
                else np.isclose(actual[k], expected[k], atol=5.01e-7, rtol=0)
            )
            require(matches and comparison[name][field] == actual[k], f"Inconsistent Stage 1 {name} {k}")
        observed["runs"][name] = actual
    return observed
