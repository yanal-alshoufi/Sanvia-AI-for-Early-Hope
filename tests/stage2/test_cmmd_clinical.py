"""Read-only CMMD clinical evidence checks on synthetic identifiers only."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

from sanvia.stage2 import cmmd_replay as replay
from sanvia.utils.config import config_hash
from sanvia.utils.io import save_json

clinical = SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/review_cmmd_clinical.py")))


def evidence(tmp_path, problem=""):
    context = dict(images=[["a", "1"], ["b", "2"]])
    originals = [dict(sop_uid=v, view=v, laterality="R", dicom_sha256=v * 4) for v in ("CC", "MLO")]
    if problem == "incomplete":
        originals[-1]["view"] = "CC"
    results = [dict(image=i, sha256=sha, hits=[dict(meta)]) for (i, sha), meta in zip(context["images"], originals, strict=True)]
    if problem == "stale":
        results[0]["sha256"] = "wrong"
    if problem == "changed":
        results[1]["hits"][0]["laterality"] = "L"
    if problem == "missing":
        results[1]["hits"] = []
    if problem == "ambiguous":
        results[1]["hits"].append(originals[0])
    record = dict(context=context, results=results, originals=originals, run=tmp_path.name)
    key = config_hash(context, 64)
    path = tmp_path / (key + ".json")
    save_json(dict(record=record, checksum=config_hash(record, 64) if problem != "checksum" else "bad"), path)
    return {key: path}, context


def test_sop_unique_across_studies(tmp_path):
    paths, context = evidence(tmp_path)
    seen = set()
    assert clinical._views(paths, context, seen) == {"R"}
    with pytest.raises(ValueError, match="SOP"):
        clinical._views(paths, context, seen)


@pytest.mark.parametrize("problem", ["incomplete", "stale", "changed", "missing", "ambiguous", "checksum"])
def test_bad_evidence_fails_closed(tmp_path, monkeypatch, problem):
    paths, context = evidence(tmp_path, problem)
    monkeypatch.setattr(replay, "_fetch", lambda *a: pytest.fail("download"))
    monkeypatch.setattr(replay, "save_json", lambda *a: pytest.fail("write"))
    with pytest.raises(ValueError):
        clinical._views(paths, context, set())


def test_distinguish_annotations_and_flag_both_breasts():
    sides = {p: {"L", "R"} for p in ("a", "b", "c", "d")}
    pathology = {(p, "L"): dict(classification="Malignant") for p in sides}
    pathology["c", "R"] = dict(classification="Benign")
    imaging = {
        (p, s): dict(classification=label)
        for p, labels in zip(
            sides,
            [("Normal", "Malignant"), ("Invisible", "Exclusion"), ("Malignant", "Normal"), ("Malignant", "Benign")],
            strict=True,
        )
        for s, label in zip(("L", "R"), labels, strict=True)
    }
    result = clinical._summary(sides, pathology, imaging, {"a"})
    assert result["counts"] == dict(
        studies=4,
        images=16,
        breasts=8,
        clinical_rows=5,
        no_clinical_row=3,
        reversal_notes=1,
        review_studies=2,
        review_images=8,
        tompei_exclusion_breasts=1,
        tompei_exclusion_studies=1,
    )
    assert result["impact"].loc["Malignant", True] == 2
    assert result["cross_table"].loc["missing", "Malignant"] == 1
    assert result["cross_table"].loc["Benign", "Normal"] == 1
    assert result["issues"].patient.tolist() == ["a", "a", "b", "d", "d"]
    assert pathology["a", "L"]["classification"] == "Malignant"


def test_dicom_side_mismatch_is_visible():
    result = clinical._summary(
        {"a": {"L"}}, {("a", "R"): dict(classification="Benign")}, {("a", "R"): dict(classification="Normal")}, set()
    )
    assert result["counts"]["review_images"] == 2
    assert set(result["issues"].review) == {"side coverage"}


def test_refuse_incomplete_verification(monkeypatch):
    env = clinical.review_clinical.__globals__
    monkeypatch.setitem(env, "_tables", lambda *args: ({}, {}, {}, set()))
    monkeypatch.setitem(env, "_eligible", lambda *args: {"a": [{}, {}]})
    with pytest.raises(ValueError, match="6F"):
        clinical.review_clinical(None, "pin", {"cached_studies": 1})


def test_unsealed_audit_guard():
    with pytest.raises(ValueError, match="AUDIT"):
        clinical.review_clinical(SimpleNamespace(cfg={"mode": "full"}), "pin", {})


def test_cached_queue_join_without_images(monkeypatch, tmp_path):
    pin = "fake"
    protocol = dict(
        method=replay.METHOD,
        api=replay.API,
        review=pin,
        opencv="4.14.0",
        numpy="2.4.6",
        pydicom="3.0.2",
        code=clinical.CODE,
        fallback=replay.FRACTIONS,
    )
    folder = tmp_path / "cmmd_replay" / config_hash(protocol, 64)
    folder.mkdir(parents=True)
    save_json(protocol, folder / "protocol.json")
    paths, context = evidence(folder)
    record = replay.load_json(next(iter(paths.values())))["record"]
    context.update(study_uid="study", series_uid="series", patient_id="case")
    record["context"] = context
    save_json(dict(record=record, checksum=config_hash(record, 64)), folder / (config_hash(context, 64) + ".json"))
    inventory = [dict(image=image, sha256=sha) for image, sha in context["images"]]
    study = {"case": {"Study Instance UID": "study", "Series Instance UID": "series"}}
    key = ("case", "R")
    env = clinical.review_clinical.__globals__
    monkeypatch.setitem(
        env, "_tables", lambda *a: (study, {key: dict(classification="Benign")}, {key: dict(classification="Normal")}, set())
    )
    monkeypatch.setitem(env, "_eligible", lambda *a: {"case": inventory})
    monkeypatch.setattr(replay, "_fetch", lambda *a: pytest.fail("download"))
    monkeypatch.setattr(replay, "save_json", lambda *a: pytest.fail("write"))
    verified = dict(
        cached_studies=1,
        exact_candidate_studies=1,
        candidate_images=2,
        held_studies=0,
        held_images=0,
        no_hit_images=0,
        ambiguous_images=0,
    )
    review = SimpleNamespace(folder=tmp_path)
    result = clinical.review_clinical(review, pin, verified)
    assert result["counts"]["images"] == 2 and result["issues"].empty
    assert result["cross_table"].loc["Benign", "Normal"] == 1
    with pytest.raises(ValueError, match="Missing"):
        clinical.review_clinical(review, "another", verified)
