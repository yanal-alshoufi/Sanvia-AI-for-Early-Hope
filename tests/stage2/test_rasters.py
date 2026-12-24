"""Small generated release layouts. All image content and annotations are synthetic."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import xlwt
import yaml
from PIL import Image

from sanvia.stage2.adapters import adapter_for
from sanvia.stage2.audit import audit_sources, build_source
from sanvia.stage2.cmmd import DUPLICATE_GROUPS
from sanvia.stage2.pipeline import configuration
from sanvia.stage2.preprocessing import pixels, preprocess
from sanvia.stage2.source_data import SourceDataset
from sanvia.stage2.source_model import SourceModel, masked_loss
from sanvia.utils.io import load_json, sha256_file

SIDE_REVIEW = {"SIDE-A", "SIDE-B", "SIDE-C"}
ROOT = Path(__file__).resolve().parents[2]
TASKS = yaml.safe_load((ROOT / "configs/stage2/tasks.yaml").read_text())


def raster(path, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.random.default_rng(seed).integers(0, 256, (31, 17), dtype=np.uint8)).save(path)
    return path


def cbis(root, cfg):
    (root / "csv").mkdir(parents=True)
    info = []
    for n, e in enumerate(cfg["annotations"][:4]):
        rows = []
        for j in range(4):
            i = n * 4 + j
            patient = "FAKE" + str(0 if i == 12 else i)
            case = f"{'Mass' if n >= 2 else 'Calc'}-{'Test' if n % 2 else 'Training'}_{patient}_LEFT_CC"
            directory = f"1.2.{i}"
            rel = f"{directory}/scan.jpg"
            raster(root / "jpeg" / rel, i)
            info.append(
                dict(
                    SeriesDescription="full mammogram images",
                    SeriesInstanceUID=f"1.4.{i}",
                    StudyInstanceUID=f"1.5.{i}",
                    image_path="dataset/jpeg/" + rel,
                    PatientID=case,
                )
            )
            rows.append(
                {
                    "patient_id": patient,
                    "left or right breast": "LEFT",
                    "image view": "CC",
                    "abnormality id": "1",
                    "abnormality type": e["finding"],
                    "image file path": f"{case}/study/{directory}/000.dcm",
                    "cropped image file path": "other/crop.dcm",
                    "ROI mask file path": "other/mask.dcm",
                    "breast density" if n < 2 else "breast_density": "2",
                    "pathology": ["BENIGN", "MALIGNANT"][j % 2],
                }
            )
        if n == 0:
            rows.append({**rows[1], "abnormality id": "2", "pathology": "BENIGN"})
        pd.DataFrame(rows).to_csv(root / e["path"], index=False)
    for j, role in enumerate(["ROI mask images", "cropped images"]):
        file = raster(root / "jpeg" / "1.2.1" / f"derivative{j}.jpg", 30 + j)
        info.append(dict(SeriesDescription=role, SeriesInstanceUID="1.4.1", image_path=str(file)))
    pd.DataFrame(info).to_csv(root / "csv/dicom_info.csv", index=False)
    pd.DataFrame({"Series UID": ["1.4.1"]}).to_csv(root / "csv/meta.csv", index=False)


def cmmd(root, cfg):
    clinical, imaging, digest, desc, links = [], [], [], [], []
    ids = [f"FAKE{i}" for i in range(8)] + sorted(SIDE_REVIEW) + [p for pair in DUPLICATE_GROUPS for p in pair]
    for j, p in enumerate(ids):
        digest.append(
            {"Patient ID": p, "Study Instance UID": f"1.{j}", "Series Instance UID": f"2.{j}", "Image Count": 4 if not j else 2}
        )
        for s in "LR" if j == 0 else "L":
            label = "Malignant" if s == "R" or j % 2 else "Benign"
            clinical.append(dict(ID1=p, LeftRight=s, classification=label))
            imaging.append(
                {
                    "ID": p,
                    "LeftRight": "R" if p in SIDE_REVIEW else s,
                    "Breast density": "fatty",
                    "classification": "Invisible" if j == 1 else "Normal",
                    "BI-RADS\nCategory": "1",
                }
            )
        for i in range(4 if j == 0 else 2):
            file = f"1-{i + 1}.png"
            seed = 100 + j * 5 + i
            if p == DUPLICATE_GROUPS[0][1]:
                seed -= 5
            png = raster(root / "cmmd_png" / p / file, seed)
            desc.append(
                dict(ID=p, LeftRight="L", Age="", Abnormality="", Classification="Benign", Subtype="", Path=f"Benign/{p}_{file}")
            )
            if j != 7:
                links.append(
                    dict(
                        patient_id=p,
                        file=file,
                        laterality="R" if i >= 2 else "L",
                        view="" if j == 1 else ["CC", "MLO"][i % 2],
                        sha256=sha256_file(png),
                        evidence="synthetic correspondence",
                    )
                )
    pd.DataFrame(desc).to_csv(root / "description.csv", index=False)
    pd.DataFrame(links).to_csv(root / "mapping.csv", index=False)
    pd.DataFrame(clinical).to_excel(root / cfg["annotations"][1]["path"], index=False)
    pd.DataFrame(digest).to_excel(root / cfg["annotations"][2]["path"], index=False)
    with pd.ExcelWriter(root / cfg["annotations"][3]["path"], engine="openpyxl") as writer:
        pd.DataFrame(["fixture"]).to_excel(writer, sheet_name="README")
        pd.DataFrame([{}, *imaging]).to_excel(writer, sheet_name="Imaging Diagnosis Details Sheet", index=False)
    cfg.update(metadata_root=str(root), correspondence="mapping.csv")


def inbreast(root, cfg):
    book = xlwt.Workbook()
    sheet = book.add_sheet("fixture")
    records = []
    for i, key in enumerate(["20588308", *[str(n) for n in range(11)]]):
        patient = "fake" + str(i // 3)
        view = "FB" if i == 1 else ("MLO" if i % 3 != 2 else "CC")
        raster(root / "Inbreast_png" / (key + ".png"), 200 + i)
        records.append(
            dict(
                image_id=key,
                patient_id=patient,
                original_dicom_filename=f"{key}_{patient}_MG_L_{view}_anon.dcm",
                laterality="L",
                view=view,
                academic_laterality="L" if i else "R",
                academic_view=view,
                verification_status="verified",
            )
        )
        for j, val in enumerate([key + ".0", "L", view, "4a" if i else "3", "4", "200902"]):
            sheet.write(i + 1, j, val)
    for j, k in enumerate(["File Name", "Laterality", "View", "Bi-Rads", "ACR", "Acquisition date"]):
        sheet.write(0, j, k)
    sheet.write(13, 0, "notes")
    sheet.write(14, 0, "total")
    book.save(str(root / "INbreast.xls"))
    pd.DataFrame(records).to_csv(root / "INbreast_patient_crosswalk.csv", index=False)


@pytest.fixture
def releases(tmp_path):
    cfg = configuration(ROOT)
    for name, make in zip(cfg["enabled_sources"], [cbis, cmmd, inbreast]):
        source = cfg["sources"][name]
        root = tmp_path / name
        source["root"] = str(root)
        make(root, source)
    return cfg


def test_linkage_and_scopes(releases, tmp_path):
    out = tmp_path / "audit"
    result = audit_sources(releases, TASKS, out, set())
    c = result["CBIS-DDSM"]
    assert len(c["images"]) == 14
    assert not any(s["patient_id"].endswith("/FAKE0") for s in c["samples"])
    assert sum(s["split"] == "official_test" for s in c["samples"]) == 7
    mixed = next(s for s in c["samples"] if s["patient_id"].endswith("/FAKE1"))
    assert not mixed["tasks"]["pathology"][0]["mask"]
    assert mixed["tasks"]["finding"][0]["mask"] == [False, True]
    assert all("derivative" not in row["image_path"] for row in c["images"].values())
    assert load_json(out / "CBIS-DDSM/linkage.json")["statistics"]["case_uid_matches"] == {"directory": 17}
    cm = result["CMMD"]
    assert list(cm["tasks"]) == ["pathology"]
    bilateral = [s for s in cm["samples"] if s["patient_id"].endswith("/FAKE0")]
    assert len(bilateral) == 2 and all(all(s["view_mask"]) for s in bilateral)
    assert [s["tasks"]["pathology"][0]["y"] for s in bilateral] == [0, 1]
    assert len({s["split"] for s in bilateral}) == 1
    assert sum(s["projections"] == ["UNKNOWN", None] for s in cm["samples"]) == 2
    assert all(i["quarantine"] for i in cm["file_inventory"].values() if i["patient"] in SIDE_REVIEW | {"FAKE7"})
    assert sum(r["reason"] == "laterality discrepancy" for r in load_json(out / "CMMD/linkage.json")["events"]) == 6
    assert set(pd.read_csv(out / "CMMD/duplicate_candidates.csv").kind) == {"sha256", "decoded_sha256", "difference_hash"}
    i = result["INbreast"]
    assert len(i["samples"]) == 12 and all(s["study_id"] is None and sum(s["view_mask"]) == 1 for s in i["samples"])
    assert len({s["patient_id"] for s in i["samples"]}) == 4
    assert i["images"]["INbreast/20588308"]["view_position"] == "MLO"
    assert any("FB" in s["projections"] for s in i["samples"])
    assert any(v["y"] == 5 for s in i["samples"] for v in s["tasks"]["birads"])
    events = load_json(out / "INbreast/linkage.json")["events"]
    assert len(events) == 3 and events[0]["academic"] == "R"


@pytest.mark.parametrize("problem", ["no_links", "count", "hash", "ambiguous", "missing", "duplicate_id", "bad_label", "corrupt"])
def test_blocked_audit_retains_evidence(releases, tmp_path, problem):
    sources = releases["sources"]
    name = "CMMD"
    c = sources[name]
    root = tmp_path / name
    if problem == "no_links":
        c["correspondence"] = None
    elif problem == "count":
        path = root / c["annotations"][2]["path"]
        df = pd.read_excel(path)
        df.loc[1, "Image Count"] = 3
        df.to_excel(path, index=False)
    elif problem == "hash":
        path = root / "mapping.csv"
        df = pd.read_csv(path)
        df.loc[0, "sha256"] = "a" * 64
        df.to_csv(path, index=False)
    elif problem == "ambiguous":
        name = "CBIS-DDSM"
        path = tmp_path / name / "csv/dicom_info.csv"
        df = pd.read_csv(path)
        df.loc[3, "SeriesInstanceUID"] = "1.2.1"
        df.to_csv(path, index=False)
    elif problem in {"duplicate_id", "bad_label"}:
        name = "INbreast"
        path = tmp_path / name / "INbreast_patient_crosswalk.csv"
        df = pd.read_csv(path)
        if problem == "duplicate_id":
            df.loc[1, "image_id"] = df.loc[0, "image_id"]
        else:
            df.loc[3, "view"] = "FB"
        df.to_csv(path, index=False)
    elif problem == "corrupt":
        (root / "cmmd_png/FAKE7/1-1.png").write_bytes(b"broken")
    else:
        (root / "cmmd_png/FAKE7/1-1.png").unlink()
    releases["enabled_sources"] = [name]
    out = tmp_path / "audit"
    with pytest.raises(ValueError, match="integrity gate"):
        audit_sources(releases, TASKS, out, set())
    assert load_json(out / "critical_issues.json") and (out / "report.md").is_file()
    if problem == "no_links":
        assert len(pd.read_csv(out / name / "file_integrity.csv")) == 32
        assert load_json(out / name / "audit_summary.json")["accepted"] == 0


def test_verified_alias_and_optional_supervision(releases, tmp_path):
    cfg = releases["sources"]["CMMD"]
    cfg.update(aliases="aliases.csv", enable_tasks=["tompei_density", "tompei_birads"])
    pd.DataFrame([dict(patient_id="FAKE1", canonical_id="FAKE0", evidence="synthetic")]).to_csv(
        tmp_path / "CMMD/aliases.csv", index=False
    )
    data = build_source("CMMD", cfg, TASKS["CMMD"], tmp_path / "reports", 42, 0.25)
    assert set(data["tasks"]) == set(TASKS["CMMD"])
    rows = [s for s in data["samples"] if s["patient_id"].endswith("/FAKE0")]
    assert len(rows) == 4 and len({s["split"] for s in rows}) == 1
    unknown = next(s for s in rows if "UNKNOWN" in s["projections"])
    assert unknown["tasks"]["pathology"][0]["y"] == 1
    pre = dict(interpolation="bilinear", antialias=True, pad_value=0, imagenet_mean=[0.5] * 3, imagenet_std=[0.5] * 3)
    ds = SourceDataset(data, tmp_path / "CMMD", unknown["split"], 32, pre, {"enabled": False}, None)
    batch = ds[ds.rows.index(unknown)]
    assert batch["projections"] == ["UNKNOWN", "PAD"] and batch["view_mask"].tolist() == [True, False]
    backbone = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
    backbone.feature_dim = 3
    seen = []
    backbone.register_forward_pre_hook(lambda m, args: seen.append(len(args[0])))
    model = SourceModel(backbone, {"CMMD": data["tasks"]})
    logits = model(batch["images"][None], batch["view_mask"][None], "CMMD")
    loss, _ = masked_loss(logits, {k: v[None] for k, v in batch.items() if torch.is_tensor(v)}, data["tasks"], {})
    loss.backward()
    assert seen == [1] and torch.isfinite(loss)
    with pytest.raises(ValueError, match="Invalid unmasked"):
        masked_loss(
            logits,
            {"pathology": torch.tensor([-1]), "pathology_mask": torch.tensor([True])},
            {"pathology": TASKS["CMMD"]["pathology"]},
            {},
        )


@pytest.mark.parametrize("suffix", ["png", "jpg"])
def test_raster_range_cache_and_geometry(tmp_path, suffix):
    path = raster(tmp_path / ("gray." + suffix), 1)
    x, info = pixels(path)
    assert info["bit_depth"] == 8
    np.testing.assert_allclose(x, np.asarray(Image.open(path)) / 255)
    cfg = dict(interpolation="bilinear", antialias=True, pad_value=0)
    digest = sha256_file(path)
    out = preprocess(path, digest, 32, cfg, tmp_path)
    assert out.shape == (1, 32, 32) and not out[:, :, :6].any()
    preprocess(path, digest, 32, dict(cfg, pad_value=1), tmp_path)
    assert len(list(tmp_path.glob("*.npz"))) == 2
    Image.new("L", (32, 32), 3).save(path)
    with pytest.raises(ValueError, match="changed"):
        preprocess(path, digest, 32, cfg, tmp_path)
    with pytest.raises(ValueError, match="Constant"):
        pixels(path)
    Image.new("RGB", (32, 32), "red").save(path)
    with pytest.raises(ValueError, match="grayscale"):
        pixels(path)


@pytest.mark.parametrize("conflicted", ["distinct_ids"], indirect=True)
def test_audit_review_across_sessions(releases, tmp_path, conflicted):
    from sanvia.stage2.pipeline import Benchmark

    releases.update(conflicted)
    review = Benchmark(ROOT, releases, "cpu")
    summary = review.target.review["summary"]
    assert summary["decisions"]["sha256"] == summary["decisions"]["decoded_sha256"] == {"retain_distinct_ids": 6}
    assert summary["decisions"]["difference_hash"]["screened_cross_split_similarity"] == 1
    assert summary["retained"]["train"]["samples"] == 42
    assert summary["retained"]["validation"]["samples"] == 6
    with pytest.raises(ValueError, match="accepted_target"):
        review.execute("audit")
    assert not review.audit_dir.exists()
    releases["accepted_target"] = review.target.review["target_id"]
    audit = Benchmark(ROOT, releases, "cpu")
    audit.execute("audit")
    with pytest.raises(ValueError, match="AUDIT"):
        audit.execute("run-all")
    for mode in ("pilot", "full"):
        cfg = dict(releases, mode=mode)
        with pytest.raises(ValueError, match="AUDIT first"):
            Benchmark(ROOT, cfg, "cpu").execute("run-all")
        with pytest.raises(ValueError, match="identity changed"):
            Benchmark(ROOT, dict(cfg, accepted_audit="wrong"), "cpu").execute("run-all")
        bench = Benchmark(ROOT, dict(cfg, accepted_audit=audit.audit_id), "cpu")
        with pytest.raises(ValueError, match="GPU runtime"):
            bench.execute("run-all")
        assert bench.audit_dir == audit.audit_dir and bench.data == audit.data
        assert [r["trainable_updates"] for r in bench.budget_review()[:3]] == ([2] * 3 if mode == "pilot" else [96, 72, 24])
    raster(tmp_path / "CMMD/cmmd_png/FAKE7/1-1.png", 10000)
    with pytest.raises(ValueError, match="Source image changed"):
        Benchmark(ROOT, cfg, "cpu").execute("prepare")


def test_decoded_collision_and_alias_evidence(releases, tmp_path):
    source = releases["sources"]["CMMD"]
    root = tmp_path / "CMMD"
    path = root / "cmmd_png/FAKE7/1-1.png"
    other = tmp_path / "INbreast/Inbreast_png/1.png"
    with Image.open(other) as image:
        image.save(path, compress_level=0)
    assert sha256_file(path) != sha256_file(other)
    out = tmp_path / "audit"
    with pytest.raises(ValueError, match="cross-dataset"):
        audit_sources(releases, TASKS, out, set())
    assert "decoded_sha256" in set(pd.read_csv(out / "duplicate_candidates.csv").kind)
    source["aliases"] = "aliases.csv"
    pd.DataFrame([dict(patient_id="FAKE2", canonical_id="FAKE3", evidence="")]).to_csv(root / "aliases.csv", index=False)
    with pytest.raises(ValueError, match="alias"):
        adapter_for("CMMD", source).records()


def test_initial_tensor_identity(tmp_path):
    from sanvia.stage2.export import verify_initialization

    model = torch.nn.Linear(2, 3)
    key = {"weights_identifier": "synthetic"}
    verify_initialization(model, key, tmp_path)
    verify_initialization(model, key, tmp_path)
    with torch.no_grad():
        model.bias.add_(1)
    with pytest.raises(ValueError, match="initialization differs"):
        verify_initialization(model, key, tmp_path)


def test_raster_both_arms_and_reentry(releases, tmp_path, monkeypatch):
    import torchvision

    from sanvia.stage2.cli import smoke_config
    from sanvia.stage2.pipeline import Benchmark
    from sanvia.utils.io import save_json
    from stage2.test_integration import FixtureNetwork

    monkeypatch.setattr(torchvision.models, "mobilenet_v3_large", lambda weights: FixtureNetwork(960))
    monkeypatch.setattr(torchvision.models, "densenet121", lambda weights: FixtureNetwork(1024))
    cfg = smoke_config(tmp_path / "private")
    cfg.update(cache=str(tmp_path / "cache"))
    save_json(releases["sources"], tmp_path / "private/smoke/synthetic-fixture/sources.json")
    bench = Benchmark(ROOT, cfg)
    out = bench.execute("run-all")
    reopened = Benchmark(ROOT, cfg)
    assert reopened.execute("run-all") == out
    results = [load_json(p) for p in out.glob("*/*/*/target/target_summary.json")]
    assert len(results) == 6
    assert all(r["identity"]["sources"] == {s: d["fingerprint"] for s, d in bench.data.items()} for r in results)


def missing_series_fixture(releases, problem=None):
    cfg = releases["sources"]["CBIS-DDSM"]
    root = Path(cfg["root"])
    path = root / "csv/dicom_info.csv"
    info = pd.read_csv(path, dtype=str, keep_default_na=False)
    info.loc[0, ["SeriesDescription", "SeriesInstanceUID", "PatientID", "Modality"]] = ["", "1.2.0", "FAKE0_LEFT_CC.dcm", "MG"]
    cases = root / cfg["annotations"][0]["path"]
    cases.write_text(cases.read_text().replace("/study/1.2.0/", "/1.5.0/1.2.0/"))
    series = dict(
        SeriesInstanceUID="1.2.0",
        StudyInstanceUID="1.5.0",
        Modality="MG",
        SeriesDescription="full mammogram images",
        ImageCount="1",
    )
    entries = [series]
    for j in range(2):
        file = raster(root / "jpeg" / "1.3.0" / f"derived{j}.jpg", 41 + j)
        info.loc[len(info)] = dict(
            SeriesDescription="", SeriesInstanceUID="1.3.0", StudyInstanceUID="1.5.0", Modality="MG", image_path=str(file)
        )
    entries.append(dict(series, SeriesInstanceUID="1.3.0", SeriesDescription="ROI mask images", ImageCount="2"))
    if problem == "duplicate":
        entries.append(series.copy())
    elif problem == "count":
        series["ImageCount"] = "2"
    elif problem == "study":
        series["StudyInstanceUID"] = "1.6.0"
    elif problem == "series":
        series["SeriesInstanceUID"] = "1.7.0"
    elif problem == "case_study":
        cases.write_text(cases.read_text().replace("/1.5.0/", "/1.6.0/"))
    elif problem == "patient":
        info.loc[0, "PatientID"] = "FAKE0_RIGHT_CC.dcm"
    elif problem == "description":
        info.loc[0, "SeriesDescription"] = "ambiguous"
    elif problem == "modality":
        info.loc[0, "Modality"] = "SEG"
    elif problem == "release":
        cfg["version"] = "other"
    elif problem == "extra":
        raster(root / "jpeg" / "1.2.0" / "other.jpg", 500)
    info.to_csv(path, index=False)
    pd.DataFrame(entries).to_csv(root / "csv/meta.csv", index=False)
    return adapter_for("CBIS-DDSM", cfg)


def test_blank_cbis_description_requires_corroboration(releases, tmp_path):
    adapter = missing_series_fixture(releases)
    rows = adapter.records()
    adapter.report(tmp_path, rows)
    assert not adapter.errors and len(rows) == 17
    assert adapter.stats["meta_resolutions"] == {"full": 1, "derivative": 2}
    assert adapter.stats["unmatched"] == 0
    assert all("derived" not in row["path"] for row in rows)
    assert sum(e.get("role") == "full" for e in adapter.events) == 1


@pytest.mark.parametrize(
    "problem", ["duplicate", "count", "study", "series", "case_study", "patient", "description", "modality", "release", "extra"]
)
def test_unproven_cbis_full_image_blocks(releases, problem):
    adapter = missing_series_fixture(releases, problem)
    rows = adapter.records()
    assert adapter.errors
    assert all(row["series"] != "1.2.0" for row in rows)


def ml_filename_fixture(releases, problem=None):
    cfg = releases["sources"]["INbreast"]
    path = Path(cfg["root"]) / "INbreast_patient_crosswalk.csv"
    frame = pd.read_csv(path, dtype=str)
    for i in (0, 3):
        frame.loc[i, "original_dicom_filename"] = frame.loc[i, "original_dicom_filename"].replace("_MLO_", "_ML_")
        frame.loc[i, "verification_status"] = "patient_side_view_match" if i else "patient_match_side_conflict"
    if problem == "view":
        frame.loc[3, "academic_view"] = ""
    elif problem == "side":
        frame.loc[3, "academic_laterality"] = "R"
    elif problem == "status":
        frame.loc[3, "verification_status"] = "unverified"
    elif problem == "patient":
        frame.loc[3, "patient_id"] = "other"
    elif problem == "release":
        cfg["version"] = "other"
    elif problem == "exception":
        frame.loc[0, "verification_status"] = "patient_side_view_match"
    elif problem == "cc":
        frame.loc[2, "original_dicom_filename"] = frame.loc[2, "original_dicom_filename"].replace("_CC_", "_ML_")
        frame.loc[2, "verification_status"] = "patient_side_view_match"
    frame.to_csv(path, index=False)
    return len(frame)


def test_release_rules_in_full_source_audit(releases, tmp_path):
    # Audit progress labels differ from the version identifiers used by direct readers.
    missing_series_fixture(releases)
    ml_filename_fixture(releases)
    out = tmp_path / "release-audit"
    audit_sources(releases, TASKS, out, set())
    cbis = load_json(out / "CBIS-DDSM/linkage.json")["statistics"]
    inbreast = load_json(out / "INbreast/linkage.json")["statistics"]
    assert cbis["meta_resolutions"] == {"full": 1, "derivative": 2}
    assert inbreast["ml_resolutions"] == 2
    assert cbis["unmatched"] == inbreast["unmatched"] == 0
    assert (cbis["linked"], inbreast["linked"]) == (16, 12)


@pytest.mark.parametrize("problem", [None, "view", "side", "status", "patient", "release", "exception", "cc"])
def test_inbreast_ml_requires_release_and_independent_view_agreement(releases, problem):
    expected_rows = ml_filename_fixture(releases, problem)
    cfg = releases["sources"]["INbreast"]
    adapter = adapter_for("INbreast", cfg)
    rows = adapter.records()
    if problem:
        assert adapter.errors and len(rows) < expected_rows
    else:
        assert not adapter.errors and len(rows) == expected_rows
        assert adapter.stats["ml_resolutions"] == 2
        assert rows[0]["view"] == rows[3]["view"] == "MLO"
        assert rows[0]["side"] == "L" and rows[0]["crosswalk"]["academic_laterality"] == "R"


@pytest.mark.parametrize(
    "invalid",
    [
        {"source_verification": "skip"},
        {"mode": "full"},
        {"mode": "audit"},
        {"reviewed_source_sha256": None},
        {"verified_source_audit": None},
        {"verified_source_code": None},
        {"scope_audit": "another"},
        {"training_scope": None},
        {"source_review_id": None},
    ],
)
def test_on_access_requires_pinned_scope(invalid):
    cfg = dict(
        source_verification="on_access",
        mode="pilot",
        clean_archive="archive",
        accepted_target="reviewed",
        accepted_audit="current",
        scope_audit="current",
        training_scope="pilot",
        source_review_id="sealed",
        reviewed_source_sha256="pin",
        verified_source_code="previous",
        verified_source_audit="verified",
    )
    configuration(ROOT, cfg)
    configuration(ROOT, dict(cfg, mode="full", training_scope="full"))
    with pytest.raises(ValueError, match="source verification|On-access"):
        configuration(ROOT, dict(cfg, **invalid))


@pytest.mark.parametrize("conflicted", ["distinct_ids"], indirect=True)
def test_pinned_pilot_reads_only_used_images_and_forces_recheck_on_change(releases, tmp_path, conflicted, monkeypatch):
    from sanvia.stage2 import pipeline
    from sanvia.stage2.preprocessing import SourceIntegrityError
    from sanvia.utils.config import config_hash

    releases.update(conflicted)
    releases["accepted_target"] = pipeline.Benchmark(ROOT, releases, "cpu").target.review["target_id"]
    original = pipeline.Benchmark(ROOT, releases, "cpu")
    original.execute("audit")
    # Match the release to a simulated historical record. Exercise real manifests and live annotations.
    monkeypatch.setattr(pipeline, "check_archive", lambda *args: {"reference": True})
    monkeypatch.setattr(pipeline, "reviewed_directory", lambda *args: original.audit_dir)
    monkeypatch.setattr(pipeline, "load_votes", lambda cfg: {})
    base = dict(
        releases,
        mode="pilot",
        clean_archive=str(tmp_path / "archive"),
        source_review_id="sealed",
        reviewed_source_sha256="pin",
        training_scope="pilot",
        verified_source_code="previous",
    )
    current = pipeline.Benchmark(ROOT, base, "cpu")
    review = config_hash(dict(policy=current.policy_key, prior=original.audit_id, record="pin"), 64)
    cfg = dict(base, source_verification="on_access", accepted_audit=review, scope_audit=review, verified_source_audit="wrong")
    first = pipeline.Benchmark(ROOT, cfg, "cpu")
    with pytest.raises(SourceIntegrityError, match="policy or review changed"):
        first.execute("prepare")
    cfg["verified_source_audit"] = config_hash(dict(policy=first.verified_policy_key, prior=original.audit_id, record="pin"), 64)
    bench = pipeline.Benchmark(ROOT, cfg, "cpu")
    with monkeypatch.context() as mp:
        mp.setattr(pipeline.Raster, "discover", lambda *args: pytest.fail("Unexpected recursive listing"))
        mp.setattr(pipeline, "verify_source", lambda *args: pytest.fail("Unexpected inventory read"))
        bench.execute("prepare")
        assert bench.data == original.data and bench.audit_id == review
        assert load_json(bench.out / "reproducibility_report.json")["source_verification"] == "on_access"
        ann = tmp_path / "CBIS-DDSM/csv/meta.csv"
        saved = ann.read_bytes()
        ann.write_bytes(saved + b"\n")
        with pytest.raises(SourceIntegrityError, match="annotations changed"):
            bench.execute("prepare")
        ann.write_bytes(saved)
    marker = bench.out / "source_recheck.json"
    assert load_json(marker)["required"]
    calls = []
    verify = pipeline.verify_source

    def counted(name, *args):
        calls.append(name)
        verify(name, *args)

    monkeypatch.setattr(pipeline, "verify_source", counted)
    bench.execute("prepare")
    assert calls == cfg["enabled_sources"] and not load_json(marker)["required"]
    calls.clear()
    pre = dict(interpolation="bilinear", antialias=True, pad_value=0, imagenet_mean=[0.5] * 3, imagenet_std=[0.5] * 3)
    ds = SourceDataset(bench.data["CMMD"], tmp_path / "CMMD", "train", 32, pre, {"enabled": False}, tmp_path / "cache")
    view = next(v for v in ds.rows[0]["views"] if v)
    path = ds.root / ds.index[view]["image_path"]
    original_bytes = path.read_bytes()
    expected = ds[0]["images"]
    path.write_bytes(original_bytes + b"changed")
    with pytest.raises(SourceIntegrityError, match="Source changed"), bench._source_guard():
        ds[0]
    assert load_json(marker)["required"]
    retry = pipeline.Benchmark(ROOT, cfg, "cpu")
    with pytest.raises(SourceIntegrityError, match="Source image changed"):
        retry.execute("prepare")
    assert load_json(marker)["required"]
    path.write_bytes(original_bytes)
    calls.clear()
    retry.execute("prepare")
    assert calls == cfg["enabled_sources"] and torch.equal(ds[0]["images"], expected)
    calls.clear()
    pipeline.Benchmark(ROOT, cfg, "cpu").execute("prepare")
    assert calls == []
