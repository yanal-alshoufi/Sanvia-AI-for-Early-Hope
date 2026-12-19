"""Exercise the independent reader with synthetic data and no calls to the draft writer."""

import hashlib
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

from sanvia.stage2 import cmmd_replay as replay
from sanvia.utils.config import config_hash
from sanvia.utils.io import load_json, save_json

check = SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/check_cmmd_draft.py")))


def digest(x):
    return config_hash(x, 64)


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    pin = digest("synthetic review")
    ctx = dict(target_id="test", manifests={"CMMD": "original"})
    rv = SimpleNamespace(folder=tmp_path, context=ctx)
    name = "fake"
    inventory = {}
    clinical = {(name, "R"): dict(classification="Benign")}
    imaging = {(name, "R"): dict(classification="Normal")}
    studies = {name: {"Study Instance UID": "study", "Series Instance UID": "series", "Image Count": "2"}}
    protocol = dict(
        method=replay.METHOD, api=replay.API, review=pin, opencv="4.14.0", numpy="2.4.6", pydicom="3.0.2", code=replay.BASE_CODE
    )
    run = digest(protocol)
    cache = tmp_path / "cmmd_replay" / run
    save_json(protocol, cache / "protocol.json")
    context = dict(patient_id=name, study_uid="study", series_uid="series", images=[])
    rec = dict(run=run, context=context, originals=[], results=[])
    for i, view in enumerate(("MLO", "CC")):
        key = f"fake/{i}.png"
        inventory[key] = dict(
            image=key,
            original_patient=name,
            sha256=digest(key),
            study="study",
            quarantine="unverified breast side",
            width=10,
            height=10,
        )
        context["images"].append([key, digest(key)])
        tag = dict(laterality="R", view=view, sop_uid=f"uid{i}", dicom_sha256=digest(view))
        rec["originals"].append(tag)
        rec["results"].append(
            dict(image=key, sha256=digest(key), pixels_sha256=digest(i), hits=[dict(tag, transform="identity")] if i else [])
        )
    path = cache / (digest(context) + ".json")
    save_json(dict(record=rec, checksum=digest(rec)), path)
    hit = dict(rec["originals"][0], transform=replay.FULL_PEAK, peak=250, crop_peak=249, xywh=[1, 1, 8, 8])
    extra = path.with_suffix(f".{replay.PEAK_CODE}.frame-peak.json")
    retry = dict(parent=digest(rec), method=replay.FULL_PEAK, code=replay.PEAK_CODE, hits=[[hit]])
    save_json(dict(retry=retry, checksum=digest(retry)), extra)
    rec["results"][0]["hits"] = [hit]
    data = (
        ",".join(check.SCHEMA)
        + "\n"
        + "".join(
            f"fake,{i}.png,{digest(f'fake/{i}.png')},R,{view},{run}/{path.name},study,series,uid{i}\n"
            for i, view in enumerate(("MLO", "CC"))
        )
    ).encode()
    sha = hashlib.sha256(data).hexdigest()
    counts = dict(
        prior_holds=0,
        clinical_holds=0,
        held_images=0,
        studies=1,
        images=2,
        breasts=1,
        unlabeled=0,
        pathology_eligible=1,
        benign=1,
        malignant=0,
    )
    meta = dict(
        policy="cmmd-whole-study-clinical-holds-v1",
        status="draft_pending_independent_review",
        source_review_id=pin,
        target_id="test",
        source_manifest="original",
        replay_code=check.CODE,
        counts=counts,
        prior_holds=[],
        clinical_holds={},
        merged_record_hashes={name: digest(rec)},
        pathology_keys_hash=digest([(name, "R")]),
        csv_sha256=sha,
    )
    folder = tmp_path / "cmmd_drafts" / digest(meta)
    save_json(meta, folder / "review.json")
    csv_path = folder / "correspondence.draft.csv"
    csv_path.write_bytes(data)

    def inputs(review, pin):
        return inventory, studies, clinical, imaging, set(), set()

    monkeypatch.setitem(check.check_cmmd_draft.__globals__, "_inputs", inputs)

    def deny(*a, **kw):
        pytest.fail("No image access, replay, or writes")

    for attr in ("_fetch", "_supplement", "save_json", "_study"):
        monkeypatch.setattr(replay, attr, deny)
    return SimpleNamespace(
        args=(rv, pin, digest(meta), sha), extra=extra, csv=csv_path, inventory=inventory, imaging=imaging, path=path
    )


def test_readonly_complete_chain(bundle):
    before = {p: p.read_bytes() for p in bundle.args[0].folder.rglob("*") if p.is_file()}
    result = check.check_cmmd_draft(*bundle.args)
    assert result["counts"]["images"] == 2 and result["counts"]["benign"] == 1
    assert result["status"] == "technical_checks_passed_pending_human_review"
    assert before == {p: p.read_bytes() for p in bundle.args[0].folder.rglob("*") if p.is_file()}


@pytest.mark.parametrize(
    "problem",
    ["missing_retry", "wrong_parent", "changed_csv", "csv_pin", "draft_pin", "clinical", "prior", "missing_image", "changed_tag"],
)
def test_refuse_changes(bundle, problem):
    args = list(bundle.args)
    if problem == "missing_retry":
        bundle.extra.unlink()
    elif problem == "wrong_parent":
        retry = load_json(bundle.extra)["retry"]
        retry["parent"] = digest("different")
        save_json(dict(retry=retry, checksum=digest(retry)), bundle.extra)
    elif problem == "changed_csv":
        bundle.csv.write_bytes(bundle.csv.read_bytes().replace(b",R,MLO", b",L,MLO"))
    elif problem == "csv_pin":
        args[3] = digest("different")
    elif problem == "draft_pin":
        args[2] = "../unsafe"
    elif problem == "clinical":
        bundle.imaging["fake", "R"]["classification"] = "Exclusion"
    elif problem == "prior":
        bundle.inventory["fake/0.png"]["quarantine"] = "held"
    elif problem == "missing_image":
        bundle.inventory.pop("fake/1.png")
    else:
        rec = load_json(bundle.path)["record"]
        rec["originals"][0]["laterality"] = "L"
        save_json(dict(record=rec, checksum=digest(rec)), bundle.path)
    with pytest.raises(ValueError):
        check.check_cmmd_draft(*args)


@pytest.mark.parametrize("change", ["side", "view", "patient", "sha", "sop", "duplicate", "omit"])
def test_reconcile_all_fields(change):
    row = ["fake", "0.png", "hash", "L", "MLO", "reference", "study", "series", "sop"]
    expected = {"fake/0.png": tuple(row)}
    rows = [row]
    if change == "duplicate":
        rows.append(row)
    elif change == "omit":
        rows = []
    else:
        row[{"side": 3, "view": 4, "patient": 0, "sha": 2, "sop": 8}[change]] = "wrong"
    data = "\n".join(",".join(values) for values in [check.SCHEMA, *rows]).encode()
    with pytest.raises(ValueError):
        check._reconcile(data, expected, {"fake"})
