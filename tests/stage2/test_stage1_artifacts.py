from pathlib import Path

import pandas as pd
import pytest

from sanvia.stage2.stage1_artifacts import read_target
from sanvia.utils.io import load_json


def test_exact_target_split_without_official_test_images(prepared):
    paths = prepared["paths"]
    rows = prepared["samples"]["samples"]
    for name in ("cc", "mlo"):
        for file in rows.loc[rows.final_split == "official_test", f"{name}_image_path"]:
            Path(file).unlink()
    dataset = load_json(paths.manifests_dir / "dataset_manifest.json")
    development = {}
    data, hashes = read_target(paths.output_dir, paths.images_dir, prepared["cfg"], dataset, development)
    assert len(development) == 2 * (len(data.train_df) + len(data.val_df))
    assert all("decoded_sha256" in info for info in development.values())
    assert set(data.train_df.sample_id) == set(prepared["td"].train_df.sample_id)
    assert set(data.val_df.sample_id) == set(prepared["td"].val_df.sample_id)
    assert hashes and data.age_enabled and data.split_id == dataset["split_id"]
    path = paths.splits_dir / "train_studies.csv"
    studies = pd.read_csv(path)
    studies.loc[0, "final_split"] = "validation"
    studies.to_csv(path, index=False)
    with pytest.raises(ValueError, match="partition"):
        read_target(paths.output_dir, paths.images_dir, prepared["cfg"], dataset)


def test_original_evidence_assertions_use_artifacts(prepared, tmp_path):
    from types import SimpleNamespace

    from sanvia.stage2.stage1_artifacts import verify_reference

    splits = prepared["paths"].splits_dir
    dataset = prepared["samples"]["dataset_record"]
    names = ["fixture-a", "fixture-b"]
    file = tmp_path / "artifact"
    file.write_text("synthetic")
    validation = dict(birads={"macro_f1": 0.21234512}, density={"macro_f1": 0.4}, selection_score=0.30617256)
    rows = [
        dict(backbone=n, run_id=n, input_size=64, birads_macro_f1=0.21234512, density_macro_f1=0.4, selection_score=0.30617256)
        for n in names
    ]
    baselines = {
        n: dict(
            checkpoint=file, predictions=file, incompatibilities=[], summary=dict(run_id=n, input_size=64, validation=validation)
        )
        for n in names
    }
    snapshot = SimpleNamespace(
        data=prepared["td"],
        config=prepared["cfg"],
        selected=names,
        baselines=baselines,
        report={"final_selection": {"comparison": rows}},
    )
    reference = dict(
        seed=prepared["cfg"]["data"]["split"]["seed"],
        split_id=dataset["split_id"],
        studies={k: len(pd.read_csv(splits / f"{k}_studies.csv")) for k in ("train", "validation", "official_test")},
        samples=pd.read_csv(splits / "final_sample_manifest.csv").final_split.value_counts().to_dict(),
        runs={n: dict(run_id=n, input_size=64, birads=0.212345, density=0.4, score=0.306173) for n in names},
    )
    observed = verify_reference(snapshot, splits.parent, reference)
    assert observed["runs"][names[0]]["birads"] == 0.21234512
    reference["runs"][names[0]]["run_id"] = "changed"
    with pytest.raises(ValueError, match="run_id"):
        verify_reference(snapshot, splits.parent, reference)
