"""Synthetic review-only CMMD drafts. No medical fixtures or network calls."""

import csv
import io
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

from sanvia.utils.config import config_hash
from sanvia.utils.io import load_json

helper = SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/review_cmmd_clinical.py")))


@pytest.fixture
def cohort():
    records, queue, studies, clinical, imaging, sides = {}, {}, {}, {}, {}, {}
    for p in ("ok", "notes", "excluded", "discordant"):
        studies[p] = {"Study Instance UID": p + "-study", "Series Instance UID": p + "-series"}
        clinical[p, "L"] = {"classification": "Malignant"}
        imaging[p, "L"] = {"classification": "Normal" if p == "discordant" else "Malignant"}
        imaging[p, "R"] = {"classification": "Exclusion" if p == "excluded" else "Normal"}
        sides[p] = {"L", "R"}
        queue[p] = []
        results = []
        originals = []
        for n, (side, view) in enumerate([("R", "MLO"), ("L", "CC"), ("L", "MLO"), ("R", "CC")]):
            key = f"{p}/{n}.png"
            tag = dict(laterality=side, view=view, sop_uid=f"{p}-{n}", dicom_sha256=config_hash([p, n], 64))
            originals.append(tag)
            row = dict(image=key, sha256=config_hash(key, 64))
            queue[p].append(row)
            results.append(dict(**row, hits=[dict(tag)]))
        ctx = dict(
            patient_id=p, study_uid=p + "-study", series_uid=p + "-series", images=[[r["image"], r["sha256"]] for r in queue[p]]
        )
        records[p] = dict(context=ctx, results=results, originals=originals, run="cache")
    report = helper._summary(sides, clinical, imaging, {"notes"})
    studies["prior"] = {}
    return records, queue, studies, clinical, report


def test_private_draft_roundtrip(tmp_path, cohort, monkeypatch):
    records, queue, studies, clinical, report = cohort

    def collect(review, pin, verified, out):
        out.update(records)
        return report, studies, clinical, queue

    monkeypatch.setitem(helper.draft_correspondence.__globals__, "_collect", collect)
    ctx = dict(target_id="target", manifests={"CMMD": "inventory"})
    cfg = dict(output=tmp_path, sources={"CMMD": {}})
    root = tmp_path / "source_reviews" / config_hash(ctx, 64)
    review = SimpleNamespace(folder=root, cfg=cfg, context=ctx)
    plan = dict(review="pin", held=frozenset({"excluded", "discordant", "notes"}), eligible_pathology=frozenset({("ok", "L")}))

    def build(plan):
        return helper.draft_correspondence(review, "pin", {}, report, plan=plan)

    for change in (dict(review="bad"), dict(held={"excluded", "notes", "ok"}), dict(eligible_pathology={("ok", "R")})):
        with pytest.raises(ValueError, match="plan"):
            build(dict(plan, **change))
    assert not root.exists()
    result = build(plan)
    assert result == build(plan)
    assert result["counts"] == dict(
        prior_holds=1,
        clinical_holds=3,
        held_images=12,
        studies=1,
        breasts=2,
        images=4,
        benign=0,
        malignant=1,
        unlabeled=1,
        pathology_eligible=1,
    )
    folder = root / "cmmd_drafts" / result["draft_id"]
    assert config_hash(load_json(folder / "review.json"), 64) == result["draft_id"]
    path = folder / "correspondence.draft.csv"
    rows = list(csv.DictReader(io.StringIO(path.read_text())))
    assert len(rows) == 4 and {r["patient_id"] for r in rows} == {"ok"}
    assert rows[0]["laterality"] == "R" and rows[0]["view"] == "MLO"
    assert not {"evidence", "pathology", "classification"} & rows[0].keys()
    assert cfg["sources"]["CMMD"] == {}
    path.write_text("damaged")
    with pytest.raises(ValueError, match="changed"):
        build(plan)
    assert path.read_text() == "damaged"


@pytest.mark.parametrize(
    "column",
    [
        "patient_id",
        "file",
        "laterality",
        "view",
        "study_uid",
        "series_uid",
        "sop_uid",
        "sha256",
        "candidate_reference",
        "repeated",
        "missing",
    ],
)
def test_corrupt_draft(cohort, column):
    records, queue, studies, clinical, _ = cohort
    data = helper._candidate_csv(records, {"ok"})
    rows = list(csv.reader(io.StringIO(data.decode())))
    if column == "repeated":
        rows.append(rows[-1])
    elif column == "missing":
        rows.pop()
    else:
        rows[1][rows[0].index(column)] = "wrong"
    out = io.StringIO()
    csv.writer(out).writerows(rows)
    with pytest.raises(ValueError):
        helper._check_csv(out.getvalue().encode(), records, queue, {"ok"}, studies, clinical)


def test_do_not_trust_hit_over_original(cohort):
    records, queue, studies, clinical, _ = cohort
    records["ok"]["results"][0]["hits"][0]["laterality"] = "L"
    data = helper._candidate_csv(records, {"ok"})
    with pytest.raises(ValueError, match="tag"):
        helper._check_csv(data, records, queue, {"ok"}, studies, clinical)


def test_decline_mapped_review():
    review = SimpleNamespace(cfg={"sources": {"CMMD": {"correspondence": "mapped.csv"}}})
    with pytest.raises(ValueError, match="unmapped"):
        helper.draft_correspondence(review, "pin", {}, None)
