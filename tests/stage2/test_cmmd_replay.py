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


def archive(*, wide=False, **changes):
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
            if wide:
                ds.BitsAllocated = ds.BitsStored = 16
                ds.HighBit = 15
                pixel = pixel.astype(np.uint16) * 251 + 37
                pixel[0, 0] = 65535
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
    content = archive()
    raw = images()[0]
    crop = raw[5:-5, 5:-5]
    converted = cv2.resize(
        (crop.astype(float) / crop.max() * 255).astype(np.uint8), raw.shape[::-1], interpolation=cv2.INTER_AREA
    )
    review._pixels = lambda r: (converted if r["image"] == "0" else images()[1]).astype(np.float32) / 255

    def get(session, url, **kwargs):
        calls.append(url)
        return SimpleNamespace(content=content, raise_for_status=lambda: None, json=lambda: [])

    monkeypatch.setattr(m.requests.Session, "get", get)
    assert m.run_cmmd_replay(review, pin)["candidate_images"] == 2
    assert m.run_cmmd_replay(review, pin, limit=None)["cached_studies"] == 1
    # Move this synthetic 8-bit result to the previous implementation's
    # protocol. The new run must still check the sealed votes and PNG bytes.
    root = tmp_path / "cmmd_replay"
    (current,) = root.glob("*/protocol.json")
    prior = dict(m.load_json(current), code=m.BOUNDED_CODE, fallback=m.BOUNDED)
    dest = root / m.config_hash(prior, 64)
    m.save_json(prior, dest / "protocol.json")
    (study,) = (p for p in current.parent.glob("*.json") if p != current)
    record = dict(m.load_json(study)["record"], run=dest.name)
    m.save_json(dict(record=record, checksum=m.config_hash(record, 64)), dest / study.name)
    study.unlink()
    assert m.run_cmmd_replay(review, pin, limit=None, require_cached=1)["cached_studies"] == 1
    (dest / study.name).unlink()
    with pytest.raises(ValueError, match="before series download"):
        m.run_cmmd_replay(review, pin, limit=None, require_cached=1)
    assert calls.count(m.API + "getImage") == 1
    with pytest.raises(ValueError, match="No prior"):
        m.run_cmmd_replay(review, pin, limit=None, retry_indices=[1])
    assert calls.count(m.API + "getImage") == 1
    wide = dict(prior, code=m.WIDE_CODE)
    folder = root / m.config_hash(wide, 64)
    m.save_json(wide, folder / "protocol.json")
    record["run"] = folder.name
    old = folder / study.name
    m.save_json(dict(record=record, checksum=m.config_hash(record, 64)), old)
    with pytest.raises(ValueError, match="no cached miss"):
        m.run_cmmd_replay(review, pin, limit=None, retry_indices=[1])
    record["results"][0]["hits"] = []
    m.save_json(dict(record=record, checksum=m.config_hash(record, 64)), old)
    before = old.read_bytes()
    assert m.run_cmmd_replay(review, pin, limit=None, retry_indices=[1])["candidate_images"] == 2
    assert m.run_cmmd_replay(review, pin, limit=None, retry_indices=[1])["cached_studies"] == 1
    assert m.run_cmmd_replay(review, pin, limit=None, require_cached=1)["candidate_images"] == 2
    assert old.read_bytes() == before
    with pytest.raises(ValueError, match="outside"):
        m.run_cmmd_replay(review, pin, limit=None, retry_indices=[2])
    assert not any(p.suffix in {".csv", ".dcm", ".png", ".zip"} for p in tmp_path.rglob("*"))
    review.votes = {}
    with pytest.raises(ValueError, match="stale"):
        m.run_cmmd_replay(review, pin)
    assert calls.count(m.API + "getImage") == 2


def retry_fixture():
    """The maximum is outside the crop in the first original only."""
    originals = m._originals(archive(), SERIES)
    raw = originals[0][0].copy()
    raw[0, 0] = 246
    originals[0] = (raw, originals[0][1])
    normalized = (raw.astype(np.float64) / raw.max() * 255).astype(np.uint8)
    png = cv2.resize(normalized[5:-5, 5:-5], raw.shape[::-1], interpolation=cv2.INTER_AREA)
    pngs = [png, originals[1][0]]
    base = dict(results=m._match(rows(), pngs, originals), originals=[v for _, v in originals])
    assert [len(r["hits"]) for r in base["results"]] == [0, 1]
    return originals, pngs, base


def test_frame_peak_retry_exact_and_no_elimination():
    originals, pngs, base = retry_fixture()
    hits = m._retry(base, {0: pngs[0]}, originals[::-1])
    assert len(hits) == len(hits[0]) == 1
    hit = hits[0][0]
    assert hit["transform"] == m.FULL_PEAK and hit["peak"] == 246 and hit["crop_peak"] == 199
    updated = m._merge_retry(base, hits)
    assert m._unique(updated["results"]) and not m._unique(base["results"])
    assert updated["results"][1] == base["results"][1]
    pngs[0][51, 33] ^= 1
    with pytest.raises(ValueError, match="PNG changed"):
        m._retry(base, pngs, originals)
    changed = dict(base, results=m._match(rows(), pngs, originals))
    assert m._retry(changed, pngs, originals) == [[]]


def test_retry_checks_every_sop_and_does_not_break_ties():
    originals, pngs, base = retry_fixture()
    extra = (originals[0][0], dict(originals[0][1], sop_uid="another"))
    more = dict(base, originals=[*base["originals"], extra[1]])
    hits = m._retry(more, pngs, [*originals, extra])
    assert len(hits[0]) == 2
    assert not m._unique(m._merge_retry(more, hits)["results"])
    assert m._retry(m._merge_retry(more, hits), {}, [*originals, extra]) == []
    with pytest.raises(ValueError, match="originals changed"):
        m._retry(base, pngs, [originals[0], extra])
    with pytest.raises(ValueError, match="Invalid CMMD retry"):
        m._merge_retry(base, hits)


def test_legacy_retry_is_additive_and_resume_does_not_download(tmp_path, monkeypatch):
    originals, pngs, base = retry_fixture()
    prior = tmp_path / "before"
    now = tmp_path / "after"
    current = rows()
    context = dict(
        series_uid=SERIES["SeriesInstanceUID"],
        study_uid=SERIES["StudyInstanceUID"],
        patient_id=SERIES["PatientID"],
        images=[[r["image"], r["sha256"]] for r in current],
    )
    base.update(context=context, run=prior.name)
    path = prior / (m.config_hash(context, 64) + ".json")
    m.save_json(dict(record=base, checksum=m.config_hash(base, 64)), path)
    before = path.read_bytes()
    review = SimpleNamespace(_pixels=lambda r: pngs[int(r["image"])].astype(np.float32) / 255)
    calls = []

    def get(session, series):
        calls.append(series)
        return originals

    monkeypatch.setattr(m, "_fetch", get)

    def run():
        return m._study(review, None, now, SERIES, current, previous=prior)

    updated, reused = run()
    assert not reused and m._unique(updated["results"])
    assert run() == (updated, True) and calls == [SERIES]
    assert before == path.read_bytes()
    (supplement,) = prior.glob("*.frame-peak.json")
    cached = m.load_json(supplement)
    cached["retry"]["parent"] = "changed"
    cached["checksum"] = m.config_hash(cached["retry"], 64)
    m.save_json(cached, supplement)
    with pytest.raises(ValueError, match="damaged"):
        run()
    assert calls == [SERIES] and path.read_bytes() == before


def test_new_study_reuses_in_memory_originals(tmp_path, monkeypatch):
    originals, pngs, _ = retry_fixture()
    calls = []
    monkeypatch.setattr(m, "_fetch", lambda *args: calls.append(1) or originals)
    review = SimpleNamespace(_pixels=lambda r: pngs[int(r["image"])].astype(np.float32) / 255)
    result, reused = m._study(review, None, tmp_path, SERIES, rows())
    assert not reused and m._unique(result["results"])
    assert result["results"][0]["hits"][0]["transform"] == m.FULL_PEAK
    assert m._study(review, None, tmp_path, SERIES, rows()) == (result, True)
    assert calls == [1]


def test_intermediate_divisor_reconstruction_must_be_byte_exact():
    raw = images()[0]
    raw[0, 0] = 250
    crop = raw[5:-5, 5:-5]

    def convert(d):
        return cv2.resize((crop.astype(np.float64) / d * 255).astype(np.uint8), raw.shape[::-1], interpolation=cv2.INTER_AREA)

    png = convert(217)
    assert not np.array_equal(convert(199), png) and not np.array_equal(convert(250), png)
    assert not m._match(rows()[:1], [png], [(raw, {})])[0]["hits"]
    result = m._match(rows()[:1], [png], [(raw, {"sop_uid": "a"})], extended=True)
    (hit,) = result[0]["hits"]
    assert (hit["transform"], hit["peak"], hit["crop_peak"], hit["frame_peak"]) == (m.BOUNDED, 217, 199, 250)
    png[22, 24] ^= 1
    assert not m._match(rows()[:1], [png], [(raw, {})], extended=True)[0]["hits"]


def test_narrow_crop_proposal_survives_harmonic_alias():
    a = np.random.default_rng(123).integers(0, 220, (480, 101), dtype=np.uint8)
    b = cv2.resize(a, (660, 500), interpolation=cv2.INTER_AREA)
    assert 101 < 660 // 6 and 101 not in m._sizes(b)
    assert 101 in m._sizes(b, extended=True)


def test_reuse_prior_peak_sidecar_and_no_download(tmp_path):
    originals, pngs, record = retry_fixture()
    hits = m._retry(record, pngs, originals)
    path = tmp_path / "original.json"
    payload = dict(parent=m.config_hash(record, 64), method=m.FULL_PEAK, code=m.PEAK_CODE, hits=hits)
    old = path.with_suffix(f".{m.PEAK_CODE}.frame-peak.json")
    m.save_json(dict(retry=payload, checksum=m.config_hash(payload, 64)), old)
    before = old.read_bytes()
    result, reused = m._supplement(path, record, pngs, lambda: pytest.fail("repeat fetch"))
    assert reused and m._unique(result["results"]) and old.read_bytes() == before
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_uint16_replay_preserves_samples_and_requires_all_output_pixels():
    originals = m._originals(archive(wide=True), SERIES)
    assert all(meta["source_bits"] == 16 and raw.dtype == np.uint16 for raw, meta in originals)
    pngs = []
    for i, (raw, _) in enumerate(originals):
        crop = raw[5:-5, 5:-5]
        peak = raw.max() if i else crop.max()
        pngs.append(
            cv2.resize((crop.astype(np.float64) / peak * 255).astype(np.uint8), raw.shape[::-1], interpolation=cv2.INTER_AREA)
        )
    first = m._match(rows(), pngs, originals[::-1])
    assert first[0]["hits"][0]["peak"] > 255 and not first[1]["hits"]
    record = dict(results=first, originals=[meta for _, meta in originals])
    matches = m._merge_retry(record, m._retry(record, pngs, originals))
    assert m._unique(matches["results"])
    assert matches["results"][1]["hits"][0]["peak"] == 65535
    pngs[1][15, 14] ^= 1
    assert not m._match(rows(), pngs, originals, extended=True)[1]["hits"]


@pytest.mark.parametrize(
    "change",
    [
        {"BitsStored": 12},
        {"HighBit": 7},
        {"PixelRepresentation": 1},
        {"NumberOfFrames": 2},
        {"PhotometricInterpretation": "MONOCHROME1"},
        {"SamplesPerPixel": 3},
        {"ViewPosition": "CC"},
    ],
)
def test_uint16_rejects_unsupported_pixels_or_conflicting_projection(change):
    with pytest.raises(ValueError, match="Unsupported"):
        m._originals(archive(wide=True, **change), SERIES)


def test_bounded_cache_including_misses_and_supplements_resumes_without_fetch(tmp_path):
    originals, pngs, base = retry_fixture()
    prior, now = tmp_path / "bounded", tmp_path / "new"
    current = rows()
    context = dict(
        series_uid=SERIES["SeriesInstanceUID"],
        study_uid=SERIES["StudyInstanceUID"],
        patient_id=SERIES["PatientID"],
        images=[[r["image"], r["sha256"]] for r in current],
    )
    base.update(context=context, run=prior.name)
    path = prior / (m.config_hash(context, 64) + ".json")
    review = SimpleNamespace(_pixels=lambda r: pngs[int(r["image"])].astype(np.float32) / 255)

    def resume(completed):
        return m._study(review, None, now, SERIES, current, previous=(prior,), completed=completed, cache_only=True)

    with pytest.raises(ValueError, match="before series download"):
        resume(prior)
    m.save_json(dict(record=base, checksum=m.config_hash(base, 64)), path)
    assert resume(prior) == (base, True)
    with pytest.raises(ValueError, match="before series download"):
        resume(None)
    hits = m._retry(base, pngs, originals)
    data = dict(parent=m.config_hash(base, 64), code=m.BOUNDED_CODE, method=m.BOUNDED, hits=hits)
    supplement = path.with_suffix(f".{m.BOUNDED_CODE}.frame-peak.json")
    m.save_json(dict(retry=data, checksum=m.config_hash(data, 64)), supplement)
    assert resume(None) == (m._merge_retry(base, hits), True)


@pytest.mark.parametrize("indices", [[], [0], [-1], [1, 1], [True], [1.5]])
def test_invalid_retry_selection(indices):
    with pytest.raises(ValueError, match="one-based"):
        m.run_cmmd_replay(None, None, limit=None, retry_indices=indices)


@pytest.mark.parametrize("w", [160, 128])
def test_simple_ratio_resize_only_exact_after_full_replay(w):
    a = np.random.default_rng(52).integers(0, 245, size=(288, 320), dtype=np.uint8)
    a = cv2.GaussianBlur(a, (9, 9), 1.8)
    crop = a[:, 4 : 4 + w]
    b = cv2.resize((crop.astype(float) / crop.max() * 255).astype(np.uint8), a.shape[::-1], interpolation=cv2.INTER_AREA)
    assert w in m._fractions(320)
    meta = dict(sop_uid="a")
    entry = dict(image="x", sha256="file", hits=[], pixels_sha256=m.hashlib.sha256(b).hexdigest())
    if w == 160:
        assert w not in m._sizes(b, extended=True)
        assert not m._match([entry], [b], [(a, meta)], extended=True)[0]["hits"]
    record = dict(originals=[meta], results=[entry])
    hits = m._retry(record, [b], [(a, meta)])
    assert hits[0][0]["xywh"] == [4, 0, w, 288]
    b[42, 23] ^= 1
    entry["pixels_sha256"] = m.hashlib.sha256(b).hexdigest()
    assert m._retry(record, [b], [(a, meta)]) == [[]]
