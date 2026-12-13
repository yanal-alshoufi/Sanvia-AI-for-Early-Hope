"""Synthetic historical evidence for the real target-review entry point."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image

from sanvia.data.pipeline import make_training_data
from sanvia.mlops.data_versioning import manifest_checksum, write_dataset_manifest
from sanvia.models.backbone_factory import get_backbone_spec, weights_metadata
from sanvia.utils.config import config_hash, run_config_subset, save_resolved_config
from sanvia.utils.io import save_json, sha256_file


@pytest.fixture
def conflicted(prepared, tmp_path, request):
    paths, cfg = prepared["paths"], prepared["cfg"]
    rows = prepared["samples"]["samples"]
    index = prepared["manifest"].copy().set_index("relative_path")
    train, val, test = [rows[rows.final_split == p].reset_index(drop=True) for p in ("train", "validation", "official_test")]
    rng = np.random.default_rng(45)
    for view in ("cc", "mlo"):
        for rel in pd.concat([train, val])[f"{view}_image_relpath"]:
            file = paths.images_dir / rel
            Image.fromarray(rng.integers(0, 256, (80, 64), dtype=np.uint8)).save(file)
        for file in test[f"{view}_image_path"]:
            Path(file).unlink()
    Path(val.cc_image_path[0]).write_bytes(Path(train.cc_image_path[0]).read_bytes())
    if getattr(request, "param", None) in ("distinct_ids", "near_copy"):
        for i, partition in enumerate((train, val)):
            # Two distinct studies with identical files within each partition.
            Path(partition.cc_image_path[6]).write_bytes(Path(partition.cc_image_path[4]).read_bytes())
            if request.param == "distinct_ids":
                # Three shared projections and one alternate exposure, with one discordant task.
                for col, j in [("cc_image_path", 5), ("mlo_image_path", 4)]:
                    Path(partition[col][j + 2]).write_bytes(Path(partition[col][j]).read_bytes())
                cols = ["birads_original", "birads_encoded", "density_original", "density_encoded"]
                for j in (4, 5):
                    dest = rows.sample_id == partition.sample_id[j + 2]
                    rows.loc[dest, cols] = partition.loc[j, cols].tolist()
                    rows.loc[dest, "age"] = np.nan
                    rows.loc[dest, "age_missing_flag"] = 1
                task, n, names = (
                    ("birads", 5, [f"BI-RADS {j}" for j in range(1, 6)])
                    if i == 0
                    else ("density", 4, [f"DENSITY {j}" for j in "ABCD"])
                )
                changed = (int(partition[task + "_encoded"][4]) + 1) % n
                rows.loc[rows.sample_id == partition.sample_id[6], [task + "_encoded", task + "_original"]] = [
                    changed,
                    names[changed],
                ]
            # Different intensity values with the same horizontal difference hash.
            gradient = np.tile(np.arange(64, dtype=np.uint8) * 2 + i, (80, 1))
            if i and request.param == "distinct_ids":
                gradient[40:] += 120  # different content, same horizontal dHash
            Image.fromarray(gradient).save(partition.mlo_image_path[5])
    for view in ("cc", "mlo"):
        for rel in pd.concat([train, val])[f"{view}_image_relpath"]:
            file = paths.images_dir / rel
            index.at[rel, "sha256"] = sha256_file(file)
            index.at[rel, "file_size"] = file.stat().st_size
    for i, part in enumerate((train, val)):
        index.at[test.cc_image_relpath[2 * i], "sha256"] = index.at[part.cc_image_relpath[2], "sha256"]
    if getattr(request, "param", None) == "distinct_ids":
        rows.to_csv(paths.splits_dir / "final_sample_manifest.csv", index=False)
    manifest_path = paths.manifests_dir / "png_image_manifest.csv"
    index.reset_index().to_csv(manifest_path, index=False)
    original = prepared["samples"]["dataset_record"]
    parent = write_dataset_manifest(
        paths.manifests_dir / "dataset_manifest.json",
        original["dataset_release_id"],
        original["csv_checksums"],
        manifest_checksum(pd.read_csv(manifest_path)),
        len(index),
        {"sample_manifest_checksum": sha256_file(paths.splits_dir / "final_sample_manifest.csv")},
    )
    cfg["data"]["normalization"]["strategy"] = "global_window"
    td = make_training_data(
        cfg, paths, rows, prepared["audit"], True, prepared["samples"]["age_reason"], parent, parent["split_id"]
    )
    selected = ["ResNet50", "EfficientNetV2-S"]
    decision = dict(selected=selected, comparison=[])
    experiments = []
    reference = dict(
        split_id=parent["split_id"],
        seed=cfg["data"]["split"]["seed"],
        studies=rows.groupby("final_split").study_id.nunique().to_dict(),
        samples=rows.final_split.value_counts().to_dict(),
        runs={},
    )
    for spec_cfg in cfg["backbones"]:
        name = spec_cfg["name"]
        score = 0.4 if name in selected else 0.1
        spec = get_backbone_spec(cfg, name)
        run_id = name + "-fixture"
        decision["comparison"].append(
            dict(
                backbone=name,
                run_id=run_id,
                input_size=spec.input_size,
                selection_score=score,
                birads_macro_f1=score,
                density_macro_f1=score,
                train_val_f1_gap=0.01,
                birads_qwk=0.1,
                density_qwk=0.1,
                training_time_min=1,
                peak_gpu_mb=0,
                params_total=12,
            )
        )
        if name not in selected:
            continue
        reference["runs"][name] = dict(score=score, run_id=run_id, input_size=spec.input_size, birads=score, density=score)
        experiments.append(dict(backbone=name, run_id=run_id, validation_selection_score=score))
        run = paths.checkpoints_dir / name / run_id
        run.mkdir(parents=True)
        save_resolved_config(cfg, run / "resolved_config.yaml")
        val[["sample_id"]].to_csv(run / "validation_predictions.csv", index=False)
        pre = dict(normalizer=td.normalizer.to_dict(), input_size=spec.input_size, **cfg["data"]["preprocessing"])
        weights = weights_metadata(spec)["weights_identifier"]
        save_json(
            dict(
                backbone=name,
                run_id=run_id,
                dataset_id=td.dataset_id,
                split_id=td.split_id,
                input_size=spec.input_size,
                weights_identifier=weights,
                git_commit="fixture",
                config_hash=config_hash(run_config_subset(cfg, name)),
                preprocessing_hash=config_hash(pre),
                validation=dict(selection_score=score, birads=dict(macro_f1=score), density=dict(macro_f1=score)),
            ),
            run / "run_summary.json",
        )
        torch.save(
            dict(
                model_config=dict(
                    **vars(spec), use_age=True, **{k: cfg["training"][k] for k in ("fusion", "head", "age_branch")}
                ),
                preprocessing_config=pre,
                class_weights={k: v.tolist() for k, v in td.class_weights.items()},
                age_processor=td.age_processor.to_dict(),
                seed=cfg["training"]["seed"],
                dataset_manifest_hash=td.dataset_manifest_hash,
                backbone_name=name,
                split_id=td.split_id,
                weights_identifier=weights,
            ),
            run / "best.pt",
        )
    save_json(
        dict(
            official_test_used=False,
            final_selection=decision,
            config_hash=config_hash(cfg),
            dataset=parent,
            git=dict(commit="fixture"),
            experiments=experiments,
        ),
        paths.reports_dir / "reproducibility_report.json",
    )
    save_json(decision, paths.reports_dir / "selection_decision.json")
    save_resolved_config(cfg, paths.reports_dir / "resolved_config.yaml")
    ref = tmp_path / "reference.yaml"
    ref.write_text(yaml.safe_dump(reference))
    return dict(
        stage1_output=str(paths.output_dir),
        vindr_images=str(paths.images_dir),
        stage1_reference=str(ref),
        output=str(tmp_path / "private"),
    )
