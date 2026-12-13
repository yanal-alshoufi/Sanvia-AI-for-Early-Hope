"""Within-split labels are reconciled without modifying the V2 scan."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sanvia.data.age_processing import AgeProcessor
from sanvia.data.pipeline import make_dataloaders
from sanvia.data.preprocessing import fit_global_window
from sanvia.models.backbone_factory import get_backbone_spec
from sanvia.stage2 import target_integrity as ti
from sanvia.stage2.pipeline import Benchmark, configuration
from sanvia.stage2.target_labels import reconcile
from sanvia.training.losses import compute_class_weights
from sanvia.utils.io import load_json, sha256_file

ROOT = Path(__file__).resolve().parents[2]


def twins():
    rows, files = [], {}
    for study, age in (("a", ""), ("b", "57")):
        for side in ("L", "R"):
            row = dict(
                study_id=study,
                sample_id=study + side,
                laterality=side,
                final_split="train",
                age=age,
                birads_valid="True",
                density_valid="True",
                birads_encoded="4",
                density_encoded="1",
                birads_original="BI-RADS 5",
                density_original="DENSITY B",
            )
            for view in ("cc", "mlo"):
                path = study + side + view
                files[path] = dict(sha256=path, decoded_sha256=side + view)
                row[view + "_image_relpath"] = path
            rows.append(row)
    rows.append(dict(final_split="official_test", sample_id="test"))
    return rows, files


def test_reconcile_partial_views_and_unusable_breast_without_label_selection():
    rows, files = twins()
    rows[0].update(density_encoded="0", birads_encoded="0")
    rows[1].update(density_encoded="0")
    files["aRcc"]["decoded_sha256"] = "other"
    original = deepcopy(rows)
    result, decisions = reconcile(rows, files, True)
    assert rows == original
    assert [r["sample_id"] for r in result] == ["bR", "test"]
    assert result[-1] == rows[-1]
    assert result[0]["birads_encoded"] == "4" and result[0]["density_valid"] == "False"
    assert result[0]["density_encoded"] == "" and result[0]["density_original"] == ""
    assert decisions[0]["study"] == "b"
    assert len(decisions[0]["matching_views"]) == 3
    reverse, other = reconcile(rows[::-1], files, True)
    assert reverse[::-1] == result and other == decisions
    assert reconcile(rows, files, False)[1][0]["study"] == "a"


@pytest.mark.parametrize("case", ["age", "cross", "isolated", "view", "multi"])
def test_ambiguous_study_links_block(case):
    rows, files = twins()
    if case == "age":
        for r in rows[:2]:
            r["age"] = "61"
    if case == "cross":
        rows[2]["final_split"] = "validation"
    if case == "isolated":
        for path in ("aLcc", "aLmlo", "aRcc"):
            files[path]["decoded_sha256"] = path
    if case == "view":
        files["aRcc"]["decoded_sha256"], files["aRmlo"]["decoded_sha256"] = "Rmlo", "Rcc"
    if case == "multi":
        rows.append(dict(rows[0], study_id="third", sample_id="thirdL"))
    with pytest.raises(ValueError):
        reconcile(rows, files, True)


@pytest.mark.parametrize("conflicted", ["distinct_ids"], indirect=True)
def test_existing_v2_scan_one_compact_review_and_masked_replay(conflicted, monkeypatch):
    cfg = configuration(ROOT, conflicted)
    base = Path(cfg["output"]) / "target_integrity" / ti.VERSION
    out = base / "fixture"
    out.mkdir(parents=True)
    old = ti._derive(ROOT, cfg, ti.V2_SCANNER_CODE, "09fd035", out, None)
    scan_id = old.review["target_id"]
    folder = base / scan_id
    out.rename(folder)
    before = {p: sha256_file(p) for p in folder.iterdir()}
    monkeypatch.setattr(ti, "inspect_file", lambda *_: pytest.fail("old evidence decoded again"))
    with pytest.raises(ValueError, match="Scan ID only"):
        Benchmark(ROOT, dict(cfg, accepted_target=scan_id), "cpu")
    new = Benchmark(ROOT, dict(cfg, target_scan_id=scan_id), "cpu")
    assert new.target.directory == folder
    assert set(folder.iterdir()) - before.keys() == {folder / ti.LABEL_REVIEW}
    assert all(sha256_file(p) == digest for p, digest in before.items())
    review = new.target.review
    assert review["scan_id"] == scan_id != review["target_id"]
    assert review["summary"]["duplicate_study_pairs"] == 2
    assert review["summary"]["retained"]["official_test"] == old.review["summary"]["retained"]["official_test"]
    for field in ("dataset_id", "split_id", "dataset_manifest_hash"):
        assert review[field] != old.review[field]
    with pytest.raises(ValueError, match="accepted_target"):
        new.execute("audit")
    td = new.snapshot.data
    train, val = td.train_df, td.val_df
    assert (len(train), train.birads_valid.sum(), train.density_valid.sum()) == (42, 41, 42)
    assert (len(val), val.birads_valid.sum(), val.density_valid.sum()) == (6, 6, 5)
    assert train.loc[~train.birads_valid, "birads_encoded"].isna().all()
    assert val.loc[~val.density_valid, "density_encoded"].isna().all()
    assert td.age_processor == AgeProcessor().fit(train.drop_duplicates("study_id").age.to_numpy())
    settings = new.snapshot.config
    assert td.normalizer == fit_global_window(
        [*train.cc_image_path, *train.mlo_image_path], settings["data"]["normalization"], settings["project"]["seed"]
    )
    for task, k in (("birads", 5), ("density", 4)):
        labels = train.loc[train[task + "_valid"], task + "_encoded"].astype(int)
        np.testing.assert_allclose(td.class_weights[task], compute_class_weights(labels.to_numpy(), k))
    loaders = make_dataloaders(td, get_backbone_spec(settings, new.snapshot.selected[0]), settings)
    assert loaders[0].dataset.birads_mask.sum() == 41 and loaders[1].dataset.density_mask.sum() == 5
    pin = dict(cfg, accepted_target=review["target_id"])
    assert Benchmark(ROOT, pin, "cpu").target.review == review
    assert Benchmark(ROOT, dict(pin, target_scan_id=scan_id), "cpu").target.review == review
    assert list(base.glob("*/review.json")) == [folder / "review.json"]
    removed = review["decisions"][0]["duplicate"]
    record = pd.read_csv(folder / "final_sample_manifest.csv")
    path = Path(cfg["vindr_images"]) / record.loc[record.study_id == removed, "cc_image_relpath"].iloc[0]
    original = path.read_bytes()
    path.write_bytes(bytes(len(original)))
    with pytest.raises(ValueError, match="Duplicate study bytes changed"):
        Benchmark(ROOT, pin, "cpu")
    path.write_bytes(original)
    (folder / ti.LABEL_REVIEW).write_text("{}")
    with pytest.raises(ValueError, match="Label review changed"):
        new.target.verify(review["target_id"])
    assert load_json(folder / "review.json") == old.review


@pytest.mark.parametrize("conflicted", ["distinct_ids"], indirect=True)
def test_pre_parallel_target_pin_recomputes_same_identity(conflicted):
    cfg = configuration(ROOT, conflicted)
    old = ti.review_target(ROOT, cfg, ti.V2_LABEL_CODE, "685094d")
    accepted = old.review["target_id"]
    replay = Benchmark(ROOT, dict(cfg, accepted_target=accepted), "cpu")
    assert replay.code != old.review["label_code"]
    assert replay.target.review == old.review
    assert replay.snapshot.data.split_id == old.snapshot.data.split_id
