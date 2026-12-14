"""Synthetic scans only. No network access."""

import io
import zipfile
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from pydicom import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage

from sanvia.stage2 import cmmd_replay as m

SERIES = dict(
    PatientID="synthetic", StudyInstanceUID="1.2.3", SeriesInstanceUID="1.2.4", ImageCount=2, Modality="MG", Collection="CMMD"
)


def images():
    rng = np.random.default_rng(42)
    return [rng.integers(0, 200, (256, 224), dtype=np.uint8) for _ in range(2)]


def archive(**changes):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for i, pixel in enumerate(images()):
            meta = FileMetaDataset()
            meta.TransferSyntaxUID = ExplicitVRLittleEndian
            meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
            meta.MediaStorageSOPInstanceUID = "1.2.5." + str(i)
            ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
            for k in ("PatientID", "StudyInstanceUID", "SeriesInstanceUID", "Modality"):
                setattr(ds, k, SERIES[k])
            ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
            ds.SOPClassUID = meta.MediaStorageSOPClassUID
            ds.ImageLaterality = "R"
            code = Dataset()
            code.CodeValue = list(m.VIEWS)[i]
            code.CodingSchemeDesignator = "SCT"
            ds.ViewCodeSequence = [code]
            ds.Rows, ds.Columns = pixel.shape
            ds.PixelRepresentation = 0
            ds.SamplesPerPixel = 1
            ds.BitsAllocated = ds.BitsStored = 8
            ds.HighBit = 7
            ds.PhotometricInterpretation = "MONOCHROME2"
            ds.PixelData = pixel.tobytes()
            if i:
                for k, v in changes.items():
                    setattr(ds, k, v)
            buf = io.BytesIO()
            ds.save_as(buf, enforce_file_format=True)
            z.writestr(f"{1 - i}.dcm", buf.getvalue())
    return out.getvalue()


def rows():
    return [
        dict(image=str(i), sha256=str(i), partition="unspecified", bit_depth=8, image_format="PNG", original_patient="synthetic")
        for i in range(2)
    ]


def test_integer_crop_exact_and_one_pixel_failure():
    raw = images()[0]
    crop = raw[5:-5, 5:-5]
    png = cv2.resize((crop.astype(float) / crop.max() * 255).astype("uint8"), raw.shape[::-1], interpolation=cv2.INTER_AREA)
    hit = m._match(rows()[:1], [png], [(raw, dict(sop_uid="a"))])
    assert hit[0]["hits"][0]["xywh"] == [5, 5, 214, 246]
    png[51, 40] ^= 1
    assert not m._match(rows()[:1], [png], [(raw, {})])[0]["hits"]


def test_periodic_resize_proposals():
    raw = np.random.default_rng(44).integers(0, 220, (512, 480), dtype=np.uint8)
    png = cv2.resize(raw[:429, :217], (480, 512), interpolation=cv2.INTER_AREA)
    assert 217 in m._sizes(png)
    assert 429 in m._sizes(png.T)


def test_shuffled_views_and_no_forced_assignment():
    originals = m._originals(archive(), SERIES)
    result = m._match(rows(), images()[::-1], originals)
    assert m._unique(result)
    assert [r["hits"][0]["view"] for r in result] == ["MLO", "CC"]
    assert not m._unique([result[0], result[0]])
    assert not m._unique([result[1], dict(hits=[])])
    assert not m._unique(m._match(rows(), images(), originals + [originals[0]]))


@pytest.mark.parametrize(
    "change",
    [
        {"PatientID": "other"},
        {"SeriesInstanceUID": "1.3.10"},
        {"ImageLaterality": "L"},
        {"Laterality": "L"},
        {"ViewPosition": "CC"},
        {"SOPInstanceUID": "1.2.5.0"},
        {"ViewCodeSequence": []},
        {"ImageLaterality": ""},
    ],
)
def test_conflicts_block(change):
    with pytest.raises(ValueError):
        m._originals(archive(**change), SERIES)


def test_resume_rechecks_png_and_cache(tmp_path):
    calls = []

    def fetch(*args, **kwargs):
        calls.append(1)
        return SimpleNamespace(content=archive(), raise_for_status=lambda: None)

    session = SimpleNamespace(get=fetch)
    pngs = images()

    def read(row):
        assert row["dataset"] == "CMMD"
        return pngs[int(row["image"])].astype(np.float32) / 255

    review = SimpleNamespace(_pixels=read)

    def run():
        return m._study(review, session, tmp_path, SERIES, rows())

    assert not run()[1]
    assert run()[1] and len(calls) == 1
    pngs[0][4, 4] ^= 1
    with pytest.raises(ValueError, match="damaged"):
        run()
    pngs[0][4, 4] ^= 1
    path = next(tmp_path.glob("*.json"))
    path.write_text(path.read_text().replace('"MLO"', '"CC"'))
    with pytest.raises(ValueError, match="damaged"):
        run()


def test_test_partition_and_mode_guards():
    review = SimpleNamespace(sources={"CMMD": {"0": dict(rows()[0], partition="test")}}, cfg={"mode": "full"})
    with pytest.raises(ValueError, match="partition"):
        m._inventory(review, [], [])
    with pytest.raises(ValueError, match="AUDIT"):
        m.run_cmmd_replay(review, "invalid")


def test_held_patients_never_downloaded_and_series_checked():
    files, series, digest = {}, [], []
    for i in range(1775):
        n = 2 if i < 949 else 4
        p = str(i)
        series.append(dict(SERIES, PatientID=p, StudyInstanceUID=p, SeriesInstanceUID=p, ImageCount=n))
        digest.append({"Patient ID": p, "Study Instance UID": p, "Series Instance UID": p, "Image Count": str(n)})
        for j in range(n):
            image = f"{i}/{j}"
            files[image] = dict(rows()[0], image=image, original_patient=p, study=p, quarantine="unverified breast side")
    files["4/0"]["quarantine"] = "clinical side requires adjudication"
    points = [dict(dataset="CMMD", original_patient=str(i), sha256=str(i), decoded_sha256=str(i // 2)) for i in range(5)]
    pairs = {"exact": points[:2], "hold": [points[1], points[2]]}
    review = SimpleNamespace(sources={"CMMD": files}, pairs=pairs, votes={"hold": {"decision": "quarantine"}})
    tasks = m._inventory(review, series, digest)
    assert {s["PatientID"] for s, _ in tasks} == set(map(str, range(1775))) - {"0", "1", "2", "4"}
    assert [len(rs) for _, rs in tasks[:8]] == [2, 4] * 4
    digest[0]["Series Instance UID"] = "wrong"
    with pytest.raises(ValueError, match="digest"):
        m._inventory(review, series, digest)


def test_sealed_review_to_private_replay_no_auto_mapping(tmp_path, monkeypatch):
    from sanvia.stage2.source_pairs import METHOD

    pair = [dict(sha256=str(i), decoded_sha256=str(i)) for i in range(2)]
    key = m.config_hash(pair, 64)
    context = dict(method=METHOD, target_id="target", manifests={"CMMD": "synthetic"}, base_audit="audit")
    votes = {key: dict(pair=pair, decision="quarantine", reason="hold", reviewer="reviewer", time="time")}
    sealed = dict(**context, votes=votes)
    pin = m.config_hash(sealed, 64)
    m.save_json(sealed, m.decision_file(tmp_path, pin))
    cfg = dict(output=tmp_path, mode="audit", accepted_target="target", sources={"CMMD": {}})
    review = SimpleNamespace(
        context=context,
        folder=tmp_path,
        cfg=cfg,
        votes=votes,
        pairs={key: pair},
        _pixels=lambda r: images()[int(r["image"])].astype(np.float32) / 255,
    )
    monkeypatch.setattr(m, "CMMDPNG", lambda _: SimpleNamespace(rows=lambda *args: []))
    monkeypatch.setattr(m, "_inventory", lambda *args: [(SERIES, rows())])
    calls = []

    def get(session, url, **kwargs):
        calls.append(url)
        return SimpleNamespace(content=archive(), raise_for_status=lambda: None, json=lambda: [])

    monkeypatch.setattr(m.requests.Session, "get", get)
    assert m.run_cmmd_replay(review, pin)["candidate_images"] == 2
    assert m.run_cmmd_replay(review, pin, limit=None)["cached_studies"] == 1
    assert calls.count(m.API + "getImage") == 1
    assert not any(p.suffix in {".csv", ".dcm", ".png", ".zip"} for p in tmp_path.rglob("*"))
    review.votes = {}
    with pytest.raises(ValueError, match="stale"):
        m.run_cmmd_replay(review, pin)
    assert len(calls) == 3
