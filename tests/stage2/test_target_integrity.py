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


def test_reencoded_pixels_quarantined_and_invalid_hash_rejected(conflicted, prepared, tmp_path):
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
            clean, _, _, summary = scan(manifest, paths.images_dir, tmp_path, {})
            report = load_json(tmp_path / "duplicate_conflicts.json")
            assert report["secondary_screen"]["candidate_groups"]["decoded_sha256"]
            assert not report["retained_candidates"]["decoded_sha256"]
            assert summary["secondary_screen"]["additional_studies"] == 2
            removed = {r["study_id"] for r in manifest.references if r["image_id"] in {source.stem, other.stem}}
            assert len(removed) == 2 and not removed.intersection(clean.studies)


def test_prevent_stage1_output_overlap(tmp_path):
    with pytest.raises(ValueError, match="separate"):
        Benchmark(ROOT, dict(output=str(tmp_path / "archive" / "nested"), stage1_output=str(tmp_path)), "cpu")
    assert not (tmp_path / "archive").exists()


def test_pinned_target_skips_retained_reads_and_checks_bytes_on_use(conflicted, monkeypatch):
    from sanvia.data.pipeline import make_dataloaders
    from sanvia.models.backbone_factory import get_backbone_spec
    from sanvia.stage2 import target_integrity

    first = Benchmark(ROOT, conflicted, "cpu")
    target = first.target
    pinned = dict(conflicted, accepted_target=target.review["target_id"])
    files = {Path(conflicted["vindr_images"]) / rel for rel in target.development}
    before = tree(target.directory)
    opened = set()
    opener = io.open

    def watch(path, *args, **kwargs):
        if isinstance(path, (str, Path)) and Path(path) in files:
            opened.add(Path(path))
        return opener(path, *args, **kwargs)

    monkeypatch.setattr(io, "open", watch)
    monkeypatch.setattr(target_integrity, "inspect_file", lambda *_: pytest.fail("decoded twice"))
    # A new runtime reuses the original scanner's authenticated bundle.
    with pytest.raises(ValueError, match="Unrecognised scanner"):
        target_integrity.review_target(ROOT, dict(first.cfg, **pinned), "unknown-source", "next-commit")
    restored = target_integrity.review_target(ROOT, dict(first.cfg, **pinned), first.code, "next-commit")
    assert not opened and restored.review == target.review and tree(target.directory) == before
    snap = restored.snapshot
    train, val = make_dataloaders(snap.data, get_backbone_spec(snap.config, snap.selected[0]), snap.config)
    for loader in (train, val):
        frame = loader.dataset.m
        loader.dataset[0]
        assert Path(frame.cc_image_path[0]) in opened
        file = Path(frame.mlo_image_path[0])
        original = file.read_bytes()
        file.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        with pytest.raises(ValueError, match="SHA-256 changed"):
            loader.dataset[0]
        file.write_bytes(original)
    Path(frame.cc_image_path[0]).write_bytes(b"truncated")
    with pytest.raises(ValueError, match="verification failed"):
        Benchmark(ROOT, pinned, "cpu")


def test_partial_resume_requires_matching_bytes_and_worker_count_is_irrelevant(conflicted, monkeypatch):
    from sanvia.stage2 import target_integrity

    monkeypatch.setattr(target_integrity, "CHUNK", 16)
    original = target_integrity.inspect_file
    inspected = []

    def interrupted(path):
        if len(inspected) == 25:
            raise KeyboardInterrupt
        inspected.append(path)
        return original(path)

    monkeypatch.setattr(target_integrity, "inspect_file", interrupted)
    with pytest.raises(KeyboardInterrupt):
        Benchmark(ROOT, dict(conflicted, target_workers=1), "cpu")
    base = Path(conflicted["output"]) / "target_integrity" / VERSION
    assert not list(base.glob("*/review.json"))
    cached = {k for chunk in base.glob("partial/*/*.json") for k in load_json(chunk)["images"]}
    assert cached
    inspected.clear()

    def record(path):
        inspected.append(path)
        return original(path)

    monkeypatch.setattr(target_integrity, "inspect_file", record)
    resumed = Benchmark(ROOT, dict(conflicted, target_workers=3), "cpu")
    assert len(inspected) + len(cached) == len(resumed.target.development)
    full = Benchmark(ROOT, dict(conflicted, target_workers=1, fresh_target_scan=True), "cpu")
    assert resumed.target.review == full.target.review
    path = Path(conflicted["vindr_images"]) / next(iter(cached))
    path.write_bytes(b"different")
    with pytest.raises(ValueError, match="verification failed"):
        Benchmark(ROOT, conflicted, "cpu")


def test_image_or_study_id_must_differ_for_every_pair():
    from sanvia.stage2.target_integrity import retention_decisions

    one = dict(image_id="a", study_id="a", partition="train")
    two = dict(one, image_id="b")
    three = dict(one, study_id="b")
    other = dict(three, partition="validation")
    groups = dict(
        image=[one, two], study=[one, three], both=[two, three], repeated=[one, two, three, one], cross=[one, two, other]
    )
    decisions = retention_decisions(dict(sha256=groups, decoded_sha256=groups, difference_hash=groups))
    for kind in ("sha256", "decoded_sha256"):
        assert all(decisions[kind][k]["action"] == "retain_distinct_ids" for k in ("image", "study", "both"))
        assert decisions[kind]["cross"]["action"] == "block_cross_split_match"
    for mapping in decisions.values():
        assert mapping["repeated"]["action"] == "block_repeated_identity"
    assert decisions["difference_hash"]["cross"]["action"] == "screened_cross_split_similarity"


@pytest.mark.parametrize("conflicted", ["distinct_ids"], indirect=True)
def test_v1_pixel_checkpoint_reused_read_only_and_same_identity_blocks(conflicted, prepared, monkeypatch, tmp_path):
    from sanvia.stage2 import target_integrity as ti
    from sanvia.utils.config import config_hash
    from sanvia.utils.io import save_json

    first = Benchmark(ROOT, conflicted, "cpu")
    cfg = dict(conflicted, output=str(tmp_path / "second"))
    prior = dict(
        first.target.review["provenance"], policy=ti.LEGACY_VERSION, stage2_commit=ti.PREVIOUS_COMMIT, code=ti.PREVIOUS_CODE
    )
    previous = Path(cfg["output"]) / "target_integrity" / ti.LEGACY_VERSION / "partial" / config_hash(prior, 64)
    info = first.development
    save_json(dict(images=info, checksum=config_hash(info, 64)), previous / "0.json")
    before = tree(previous)
    with monkeypatch.context() as patch:
        patch.setattr(ti, "inspect_file", lambda *_: pytest.fail("lost compatible v1 pixel checks"))
        reopened = Benchmark(ROOT, cfg, "cpu")
    assert first.target.review == reopened.target.review and tree(previous) == before

    paths = prepared["paths"]
    manifest = read_manifest(paths.output_dir, prepared["cfg"], load_json(paths.manifests_dir / "dataset_manifest.json"))
    a, b = [r for r in manifest.references if r["partition"] == "train"][16:18]
    b.update(study_id=a["study_id"], image_id=a["image_id"])
    with pytest.raises(ValueError, match="repeated image/study"):
        scan(manifest, paths.images_dir, tmp_path, {})
    assert len(load_json(tmp_path / "duplicate_conflicts.json")["repeated_identities"]) == 2


def test_source_audit_only_allows_the_reviewed_target_members(tmp_path):
    from sanvia.stage2.audit import audit_sources

    cfg = dict(enabled_sources=[])
    dev = {path: dict(decoded_sha256="same", difference_hash="similar") for path in ("a", "b")}
    reviewed = {("decoded_sha256", "same"): set(dev), ("difference_hash", "similar"): set(dev)}
    audit_sources(cfg, {}, tmp_path / "pass", set(), dev, reviewed_groups=reviewed)
    with pytest.raises(ValueError, match="duplicates"):
        audit_sources(cfg, {}, tmp_path / "unreviewed", set(), dev)
    with pytest.raises(ValueError, match="duplicates"):
        audit_sources(cfg, {}, tmp_path / "changed", set(), dict(dev, c=dev["a"]), reviewed_groups=reviewed)


@pytest.mark.parametrize("conflicted", ["near_copy"], indirect=True)
def test_secondary_quarantine_replayed_with_no_pixel_rescan(conflicted, monkeypatch):
    from sanvia.stage2 import target_similarity

    first = Benchmark(ROOT, conflicted, "cpu")
    target = first.target
    report = load_json(target.directory / "duplicate_conflicts.json")
    screen = report["secondary_screen"]
    assert report["summary"]["secondary_screen"] == dict(
        cross_split_pairs=1, precautionary_pairs=1, additional_studies=2, remaining_cross_split_exact_groups=0, unresolved_pairs=0
    )
    assert screen["pairs"][0]["abs_correlation"] > 0.999
    assert len(screen["excluded_development"]) == 8
    assert not set(screen["excluded_development"]).intersection(first.development)
    assert len(load_json(target.directory / "exclusions.json")["projections"]) == 24
    assert len(first.snapshot.data.train_df) == 42 and len(first.snapshot.data.val_df) == 6
    assert first.target.review == Benchmark(ROOT, dict(conflicted, target_workers=1, fresh_target_scan=True), "cpu").target.review
    monkeypatch.setattr(target_similarity, "_standardized", lambda *_: pytest.fail("repeated similarity comparison"))
    pinned = dict(conflicted, accepted_target=target.review["target_id"])
    assert Benchmark(ROOT, pinned, "cpu").target.review == target.review
    path = Path(conflicted["vindr_images"]) / next(iter(screen["excluded_development"]))
    path.write_bytes(bytes(path.stat().st_size))
    with pytest.raises(ValueError, match="Quarantined target bytes changed"):
        Benchmark(ROOT, pinned, "cpu")


def test_shared_bucket_all_pairs_no_transitive_quarantine(monkeypatch):
    from sanvia.stage2 import target_similarity as sim

    def ref(i):
        return dict(study_id=str(i), relative_path=str(i), partition="train" if i < 2 else "validation")

    inputs = [np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([1.0, 0.0]), None]
    monkeypatch.setattr(sim, "_standardized", lambda _, r: inputs[int(r["study_id"])])
    group = [ref(i) for i in range(4)]

    def screen(g):
        return sim.screen_cross_split(dict(decoded_sha256={}, difference_hash={"x": g}), None, 2)

    reasons, evidence = screen(group[:3])
    assert set(reasons) == {"0", "2"} and len(evidence["pairs"]) == 2
    reasons, evidence = screen(group)
    assert set(reasons) == {"0", "1", "2", "3"} and len(evidence["pairs"]) == 4
    assert sum(x["quarantine"] for x in evidence["pairs"]) == 3


@pytest.mark.parametrize("conflicted", ["distinct_ids"], indirect=True)
def test_missing_second_pass_pair_cannot_be_accepted(conflicted, monkeypatch):
    from sanvia.stage2 import target_integrity as ti

    monkeypatch.setattr(ti, "screen_cross_split", lambda *args: ({}, {"pairs": []}))
    with pytest.raises(ValueError, match="Unresolved"):
        Benchmark(ROOT, conflicted, "cpu")
    base = Path(conflicted["output"]) / "target_integrity" / VERSION
    assert not list(base.glob("*/review.json"))
    report = load_json(next(base.glob("attempt-*/duplicate_conflicts.json")))
    assert report["summary"]["secondary_screen"]["unresolved_pairs"] == 1
