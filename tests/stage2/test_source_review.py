"""Review decisions are bound to pixel evidence and cannot release confirmed duplicates."""

from pathlib import Path

import numpy as np
import pytest
import test_rasters
from test_rasters import ROOT

from sanvia.stage2.pipeline import Benchmark
from sanvia.stage2.source_pairs import (
    AUTO,
    TARGET,
    apply_votes,
    decision_file,
    enumerate_pairs,
    exact,
    load_votes,
    reconcile_cross,
    validate_vote,
)
from sanvia.stage2.source_review import SourceReview, _review_path, compare, thumbnail
from sanvia.utils.io import load_json, save_json

releases = test_rasters.releases


def row(n, patient=None):
    return dict(
        dataset="A",
        image=str(n),
        path=f"{n}.png",
        partition="train",
        patient=patient or str(n),
        sha256=str(n) * 64,
        decoded_sha256=str(n + 1) * 64,
        difference_hash="a" * 16,
        quarantine=AUTO,
    )


def distinct(pair):
    return dict(
        decision="distinct",
        reason="Different structures",
        time="test",
        reviewer="trial",
        viewed=True,
        pair=pair,
        scores=dict(ncc=0.4, ssim=0.5),
    )


def test_foreground_controls_and_constant():
    y, x = np.mgrid[:180, :120]
    a = np.zeros((180, 120), dtype=np.float32)
    area = (x - 5) ** 2 + (y - 100) ** 2 < 80**2
    a[area] = 0.3 + x[area] / 200 + np.sin(y[area] / 5) / 8
    u = thumbnail(a)
    match = compare(u, thumbnail(np.fliplr(a) * 0.8))
    assert match["mirrored"] and min(match["ssim"], match["ncc"]) > 0.98
    other = compare(u, thumbnail(np.random.default_rng(3).random(a.shape, dtype=np.float32)))
    assert other["ssim"] < 0.5
    assert compare(u, thumbnail(np.zeros_like(a))) is None


def test_all_owners_and_changed_membership():
    sources = {"A": {"1": row(1), "2": row(2)}, "B": {"3": row(3)}}
    dev = {"4": row(4), "5": row(5)}
    pairs = enumerate_pairs(sources, dev)
    assert len(pairs) == 9
    votes = {k: distinct(pair) for k, pair in pairs.items()}
    assert reconcile_cross(sources, dev, votes)[1] == set()
    left = next(k for k, pair in pairs.items() if pair[0]["dataset"] == "A" and pair[1]["dataset"] == "B")
    votes.pop(left)
    assert reconcile_cross(sources, dev, votes)[1] == {"a" * 16}
    sources["A"]["1"]["sha256"] = "f" * 64
    with pytest.raises(ValueError, match="Stale"):
        reconcile_cross(sources, dev, votes)


def test_whole_group_and_exact_hold():
    rows = {"1": row(1), "2": row(2), "3": row(3, "1"), "4": row(4)}
    rows["3"]["difference_hash"] = "b" * 16
    rows["4"]["quarantine"] = "clinical side requires adjudication"
    votes = {k: distinct(pair) for k, pair in enumerate_pairs({"A": rows}).items()}
    mixed = {k: v for k, v in votes.items() if v["pair"][0]["image"] != "1"}
    apply_votes("A", rows, mixed)
    assert rows["3"]["quarantine"] == AUTO and rows["1"]["quarantine"] == AUTO
    apply_votes("A", rows, votes)
    assert not rows["1"]["quarantine"] and not rows["3"]["quarantine"] and rows["4"]["quarantine"].startswith("clinical")
    for r in rows.values():
        r["quarantine"] = AUTO
    rows["3"]["decoded_sha256"] = rows["2"]["decoded_sha256"]
    apply_votes("A", rows, votes)
    assert all(rows[k]["quarantine"] for k in ("1", "2", "3"))
    rows["2"]["decoded_sha256"] = rows["1"]["decoded_sha256"]
    pair = next(p for p in enumerate_pairs({"A": rows}).values() if exact(p))
    with pytest.raises(ValueError, match="Exact"):
        validate_vote(distinct(pair))


def test_no_test_access_or_unsupported_clearance(monkeypatch, tmp_path):
    cfg = dict(vindr_images=str(tmp_path))
    monkeypatch.setattr(Path, "read_bytes", lambda *_: pytest.fail("Test read"))
    with pytest.raises(ValueError, match="development"):
        _review_path(cfg, dict(dataset=TARGET, image="official.png"), {"official.png": row(1)}, {"official.png": "official_test"})
    with pytest.raises(ValueError, match="Test images"):
        _review_path(cfg, dict(dataset="A", partition="test"), {}, {})
    for record in (
        dict(distinct([row(1), row(2)]), scores=None),
        dict(distinct([row(1), row(2)]), viewed=False),
        distinct([dict(row(1), partition="test"), row(2)]),
    ):
        with pytest.raises(ValueError, match="Distinct"):
            validate_vote(record)


@pytest.mark.parametrize("conflicted", ["distinct_ids"], indirect=True)
def test_private_review_replay_preserves_target_and_cmmd(releases, conflicted, tmp_path, monkeypatch):
    from sanvia.stage2 import integrity

    releases.update(conflicted)
    releases["sources"]["CMMD"]["correspondence"] = None
    releases["accepted_target"] = Benchmark(ROOT, releases, "cpu").target.review["target_id"]
    b = Benchmark(ROOT, releases, "cpu")
    original = integrity.inspect_file
    target = next(iter(b.development.values()))

    def force(path, expected=None):
        info = original(path, expected)
        if path.parent.name == "Inbreast_png" and path.stem in {"0", "1"}:
            info["difference_hash"] = target["difference_hash"]
        return info

    monkeypatch.setattr(integrity, "inspect_file", force)
    with pytest.raises(ValueError, match="cross-dataset"):
        b.execute("audit")
    r = SourceReview(b, b.audit_dir.name)
    assert len(r.pairs) >= 3
    r.score()
    assert all(r.scores[k] for k, p in r.pairs.items() if not exact(p))
    before = r.table()
    key = before[before.status == "review"].iloc[0].pair_id
    with pytest.raises(ValueError, match="Distinct"):
        r.decide(key, "distinct", "R", "checked")
    monkeypatch.setattr("matplotlib.pyplot.show", lambda: None)
    r.show(key)
    with monkeypatch.context() as mp:
        mp.setattr(Path, "read_bytes", lambda _: b"wrong bytes")
        with pytest.raises(ValueError, match="image changed"):
            r.show(key)
    r.show(key)
    r.decide(key, "distinct", "R", "Different texture")
    again = SourceReview(b, b.audit_dir.name)
    assert again.votes[key]["decision"] == "distinct"
    with monkeypatch.context() as mp:
        mp.setattr(again, "_pixels", lambda *_: pytest.fail("Reopened cached image"))
        again.score()
    for k, p in r.pairs.items():
        if k != key and not exact(p):
            r.decide(k, "quarantine", "R", "Keep both patients excluded")
    pin = r.seal()
    cfg = dict(releases, source_review_id=pin)
    assert load_votes(cfg) == r.votes
    with pytest.raises(ValueError, match="wrong target"):
        load_votes(dict(cfg, accepted_target="other"))
    new = Benchmark(ROOT, cfg, "cpu")
    assert new.audit_dir != b.audit_dir
    with pytest.raises(ValueError, match="No verified image"):
        new.execute("audit")
    assert not (new.audit_dir / "accepted.json").exists()
    assert not any("cross-dataset" in x for x in load_json(new.audit_dir / "critical_issues.json"))
    assert not list(r.folder.rglob("*.png"))
    assert "laterality" in r.cmmd_template().read_text()
    path = decision_file(releases["output"], pin)
    save_json({}, path)
    with pytest.raises(ValueError, match="changed"):
        load_votes(cfg)


@pytest.mark.parametrize("conflicted", ["distinct_ids"], indirect=True)
def test_distinct_after_review_and_new_audit_only(releases, conflicted, monkeypatch):
    from sanvia.stage2 import integrity

    releases.update(conflicted)
    releases["accepted_target"] = Benchmark(ROOT, releases, "cpu").target.review["target_id"]
    b = Benchmark(ROOT, releases, "cpu")
    original = integrity.inspect_file
    target = next(iter(b.development.values()))

    def force(path, expected=None):
        info = original(path, expected)
        if path.parent.name == "Inbreast_png" and path.stem in {"0", "1"}:
            info["difference_hash"] = target["difference_hash"]
        return info

    monkeypatch.setattr(integrity, "inspect_file", force)
    with pytest.raises(ValueError, match="cross-dataset"):
        b.execute("audit")
    review = SourceReview(b, b.audit_dir.name)
    monkeypatch.setattr("matplotlib.pyplot.show", lambda: None)
    review.score()
    for key, pair in review.pairs.items():
        if not exact(pair):
            review.show(key)
            review.decide(key, "distinct", "Test", "Simulated distinct synthetic samples")
    pin = review.seal()
    assert not (b.audit_dir / "accepted.json").exists()
    cfg = dict(releases, source_review_id=pin)
    fresh = Benchmark(ROOT, cfg, "cpu")
    fresh.execute("audit")
    assert len(fresh.data["INbreast"]["images"]) == 12
    assert fresh.audit_dir != b.audit_dir
    replay = Benchmark(ROOT, cfg, "cpu")
    replay.execute("audit")
    assert replay.audit_id == fresh.audit_id
    with pytest.raises(ValueError, match="cross-dataset"):
        b.execute("audit")
