"""Target remediation must be fail-closed even before any source is inspected."""

import builtins
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from sanvia.data.age_processing import AgeProcessor
from sanvia.data.preprocessing import fit_global_window
from sanvia.mlops.data_versioning import manifest_checksum
from sanvia.stage2.pipeline import Benchmark
from sanvia.stage2.stage1_artifacts import read_manifest, read_target
from sanvia.stage2.target_integrity import VERSION, scan
from sanvia.training.losses import compute_class_weights
from sanvia.utils.io import load_json, sha256_file

ROOT = Path(__file__).resolve().parents[2]


def tree(root):
    return {p: sha256_file(p) for p in root.rglob("*") if p.is_file()}


def test_review_is_reproducible_and_isolates_official_images(conflicted, prepared, monkeypatch):
    paths, cfg = prepared["paths"], prepared["cfg"]
    parent = load_json(paths.manifests_dir / "dataset_manifest.json")
    before = tree(paths.output_dir)
    rows = prepared["samples"]["samples"]
    official = rows[rows.final_split == "official_test"]
    blocked = {Path(file) for v in ("cc", "mlo") for file in official[f"{v}_image_path"]}

    def guard(opener):
        def guarded(file, *args, **kwargs):
            if isinstance(file, (str, Path)):
                assert Path(file) not in blocked
            return opener(file, *args, **kwargs)

        return guarded

    for module in (builtins, io):
        monkeypatch.setattr(module, "open", guard(module.open))
    with pytest.raises(ValueError, match="crosses target splits"):
        read_target(paths.output_dir, paths.images_dir, cfg, parent)
    bench = Benchmark(ROOT, conflicted, "cpu")
    out = bench.execute("review-target")
    report = load_json(out / "duplicate_conflicts.json")
    summary = report["summary"]
    assert summary["conflict_types"] == {"train+validation": 1, "official_test+train": 1, "official_test+validation": 1}
    assert summary["affected"] == dict(images=6, studies=6, samples=6)
    assert summary["verified_development"] == 120
    assert not any(summary["retained_candidate_groups"].values())
    for group in report["conflicts"].values():
        for ref in group:
            if ref["partition"] == "official_test":
                assert ref["verification"] == "manifest_only" and "observed_sha256" not in ref
            else:
                assert ref["observed_sha256"] == ref["sha256"]
    quarantine = load_json(out / "exclusions.json")
    assert len(quarantine["projections"]) == 16
    excluded = set(quarantine["study_conflicts"])
    assert len(excluded) == 4
    clean = pd.read_csv(out / "final_sample_manifest.csv", dtype=str, keep_default_na=False)
    old = pd.read_csv(paths.splits_dir / "final_sample_manifest.csv", dtype=str, keep_default_na=False)
    pd.testing.assert_frame_equal(clean, old[~old.study_id.isin(excluded)].reset_index(drop=True))
    assert set(official.study_id) <= set(clean.study_id)
    td = bench.snapshot.data
    assert td.dataset_id != parent["dataset_id"] and td.dataset_manifest_hash != parent["dataset_manifest_hash"]
    assert bench.verified_stage1["split_id"] == parent["split_id"] != td.split_id
    assert set(td.train_df.study_id) | set(td.val_df.study_id) == set(clean.study_id) - set(official.study_id)
    for p, frame in (("train", td.train_df), ("validation", td.val_df)):
        assert summary["retained"][p] == dict(studies=frame.study_id.nunique(), samples=len(frame), images=2 * len(frame))
    train = td.train_df
    assert td.age_processor == AgeProcessor().fit(train.drop_duplicates("study_id").age.to_numpy())
    assert td.normalizer == fit_global_window(
        [*train.cc_image_path, *train.mlo_image_path], cfg["data"]["normalization"], cfg["project"]["seed"]
    )
    for task, n in (("birads", 5), ("density", 4)):
        expected = compute_class_weights(train[f"{task}_encoded"].to_numpy(), n)
        np.testing.assert_array_equal(td.class_weights[task], expected)
    target_id = bench.target.review["target_id"]
    assert Benchmark(ROOT, dict(conflicted, accepted_target=target_id), "cpu").target.review == bench.target.review
    assert before == tree(paths.output_dir)
    with pytest.raises(ValueError, match="identity changed"):
        Benchmark(ROOT, dict(conflicted, accepted_target="wrong"), "cpu")
    (out / "fitted_preprocessing.json").write_text("{}")
    with pytest.raises(ValueError, match="Derived target file changed"):
        Benchmark(ROOT, dict(conflicted, accepted_target=target_id), "cpu")


@pytest.mark.parametrize("index", [0, 6])
def test_changed_quarantined_or_retained_file_blocks_publication(conflicted, prepared, index):
    file = Path(prepared["td"].train_df.cc_image_path.iloc[index])
    with file.open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="verification failed"):
        Benchmark(ROOT, conflicted, "cpu")
    parent = Path(conflicted["output"]) / "target_integrity" / VERSION
    assert not list(parent.glob("*/review.json"))
    report = load_json(next(parent.glob("attempt-*/duplicate_conflicts.json")))
    assert len(report["conflicts"]) == 3 and len(report["errors"]) == 1


def test_reencoded_pixels_block_and_invalid_hash_rejected(conflicted, prepared, tmp_path):
    paths, cfg = prepared["paths"], prepared["cfg"]
    parent = load_json(paths.manifests_dir / "dataset_manifest.json")
    source = Path(prepared["td"].train_df.cc_image_path.iloc[6])
    other = Path(prepared["td"].val_df.cc_image_path.iloc[6])
    with Image.open(source) as img:
        img.save(other, compress_level=0)
    assert sha256_file(source) != sha256_file(other)
    path = paths.manifests_dir / "png_image_manifest.csv"
    index = pd.read_csv(path)
    for digest in (sha256_file(other), "bad"):
        index.loc[index.image_id == other.stem, "sha256"] = digest
        index.to_csv(path, index=False)
        parent["png_manifest_checksum"] = manifest_checksum(pd.read_csv(path))
        from sanvia.mlops.data_versioning import compute_dataset_id

        parent["dataset_id"] = compute_dataset_id(parent["csv_checksums"], parent["png_manifest_checksum"])
        if digest == "bad":
            with pytest.raises(ValueError, match="Invalid or missing"):
                read_manifest(paths.output_dir, cfg, parent)
        else:
            manifest = read_manifest(paths.output_dir, cfg, parent)
            with pytest.raises(ValueError, match="Unresolved"):
                scan(manifest, paths.images_dir, tmp_path, {})
            assert load_json(tmp_path / "duplicate_conflicts.json")["retained_candidates"]["decoded_sha256"]


def test_prevent_stage1_output_overlap(tmp_path):
    with pytest.raises(ValueError, match="separate"):
        Benchmark(ROOT, dict(output=str(tmp_path / "archive" / "nested"), stage1_output=str(tmp_path)), "cpu")
    assert not (tmp_path / "archive").exists()
