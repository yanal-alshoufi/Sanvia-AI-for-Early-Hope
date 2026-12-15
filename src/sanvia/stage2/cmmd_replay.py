"""Private CMMD pixel replay from public TCIA originals. Evidence only, never labels."""

import hashlib
import io
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pydicom
import requests
from filelock import FileLock
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from sanvia.stage2.cmmd import CMMDPNG, DUPLICATE_GROUPS
from sanvia.stage2.raster import numeric
from sanvia.stage2.source_pairs import decision_file, exact, load_votes
from sanvia.stage2.stage1_artifacts import require
from sanvia.utils.config import config_hash
from sanvia.utils.io import load_json, save_json

API = "https://nbia.cancerimagingarchive.net/nbia-api/services/v1/"
METHOD = "cmmd-integer-crop-peak-u8-area-v1"
# Immutable initial replay implementation (634c85a). Read its evidence in place.
BASE_CODE = "624e8358f3f710846a8d99315cdbfb470ae5a894bbeb7f8bc70212fc1050e940"
FULL_PEAK = "cmmd-frame-peak-integer-crop-u8-area-v1"
VIEWS = {"399162004": "CC", "399368009": "MLO"}


def _sizes(image):
    """Interpolation creates a periodic signal in mean absolute second differences.
    Search its strongest harmonic family and its reflection. This only proposes sizes.
    """
    n = image.shape[1]
    line = np.abs(np.diff(image[::4].astype(np.float32), n=2, axis=1)).mean(axis=0)
    power = np.abs(np.fft.fft(line, n=n))
    power[:3] = power[-2:] = 0
    freq = np.arange(n // 6, n)
    strength = sum(power[(k * freq) % n] for k in range(1, 5))
    result = {n, n - 10}
    for f in freq[np.argsort(-strength)[:2]]:
        result.update((int(f), n - int(f)))
    return sorted(v for v in result if v >= max(32, n // 6))


def _replay(raw, png, sizes, *, frame_peak=False):
    """Correlation locates a crop. Only full-resolution byte equality supplies evidence."""
    if np.array_equal(raw, png):
        return dict(transform="identity")
    if raw.shape != png.shape:
        return None
    # Propose offsets inexpensively. A missed box leaves the study unresolved.
    maximum = int(raw.max()) if frame_peak else None
    small = cv2.resize(raw, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    for w, h, probe in sizes:
        # A fixed five-pixel border has a known offset even for high-frequency
        # synthetic inputs where quarter-scale template scores are unreliable.
        if (w, h) == (raw.shape[1] - 10, raw.shape[0] - 10):
            x = y = 5
        else:
            if cv2.minMaxLoc(cv2.matchTemplate(small, probe, cv2.TM_CCOEFF_NORMED))[1] < 0.85:
                continue
            template = cv2.resize(png, (w, h), interpolation=cv2.INTER_AREA)
            _, peak, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(raw, template, cv2.TM_CCOEFF_NORMED))
            if peak < 0.9:
                continue
        crop = raw[y : y + h, x : x + w]
        crop_peak = int(crop.max())
        if frame_peak and maximum == crop_peak:
            continue  # Identical arithmetic to the first pass
        high = maximum if frame_peak else crop_peak
        if high == 0:
            continue
        scaled = (crop.astype(np.float64) / high * 255).astype(np.uint8)
        result = cv2.resize(scaled, png.shape[::-1], interpolation=cv2.INTER_AREA)
        if np.array_equal(result, png):
            if frame_peak:
                return dict(transform=FULL_PEAK, xywh=[x, y, w, h], peak=high, crop_peak=crop_peak)
            return dict(transform=METHOD, xywh=[x, y, w, h], peak=high)
    return None


def _originals(content, series):
    images = []
    seen = set()
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        files = [entry for entry in archive.infolist() if entry.filename.lower().endswith(".dcm")]
        require(len(files) == int(series["ImageCount"]) and len(files) in (2, 4), "Incomplete TCIA study")
        for entry in files:
            require(entry.file_size <= 32 * 1024**2, "Unexpected DICOM size")
            data = archive.read(entry)
            d = pydicom.dcmread(io.BytesIO(data))
            fields = ("PatientID", "StudyInstanceUID", "SeriesInstanceUID", "Modality")
            sop = str(d.get("SOPInstanceUID", ""))
            side = d.get("ImageLaterality")
            require(
                all(d.get(k) == series[k] for k in fields)
                and d.Modality == "MG"
                and sop
                and sop not in seen
                and sop == d.file_meta.get("MediaStorageSOPInstanceUID")
                and side in ("L", "R")
                and d.get("Laterality", "") in ("", side)
                and len(d.get("ViewCodeSequence", [])) == 1,
                "Missing, conflicting or repeated DICOM identity or tags",
            )
            seen.add(sop)
            code = d.ViewCodeSequence[0]
            view = VIEWS.get(code.get("CodeValue"))
            require(
                code.get("CodingSchemeDesignator") == "SCT"
                and view
                and d.get("ViewPosition", "") in ("", view)
                and d.get("PhotometricInterpretation") == "MONOCHROME2"
                and d.get("BitsAllocated") == 8
                and d.get("BitsStored") == 8
                and int(d.get("NumberOfFrames", 1)) == 1,
                "Unsupported projection or pixel format",
            )
            raw = d.pixel_array
            require(raw.ndim == 2 and raw.dtype == np.uint8 and raw.max() > raw.min(), "Unexpected DICOM pixels")
            images.append((raw, dict(sop_uid=sop, laterality=side, view=view, dicom_sha256=hashlib.sha256(data).hexdigest())))
    tags = {(m["laterality"], m["view"]) for _, m in images}
    require(
        len(tags) == len(images) and all({(s, "CC"), (s, "MLO")} <= tags for s, _ in tags), "Incomplete or repeated breast views"
    )
    return images


def _match(rows, pngs, originals, *, frame_peak=False):
    results = []
    for row, png in zip(rows, pngs, strict=True):
        widths, heights = _sizes(png), _sizes(png.T)
        sizes = [(w, h, cv2.resize(png, (w // 4, h // 4), interpolation=cv2.INTER_AREA)) for w in widths for h in heights]
        hits = []
        for raw, meta in originals:
            evidence = _replay(raw, png, sizes, frame_peak=frame_peak)
            if evidence:
                hits.append(dict(**meta, **evidence))
        results.append(dict(image=row["image"], sha256=row["sha256"], pixels_sha256=hashlib.sha256(png).hexdigest(), hits=hits))
    return results


def _unique(results):
    return all(len(r["hits"]) == 1 for r in results) and len({r["hits"][0]["sop_uid"] for r in results}) == len(results)


def _inventory(review, series, digest):
    groups = defaultdict(list)
    for key, r in review.sources["CMMD"].items():
        require(
            r["partition"] == "unspecified" and r["image"] == key and r["bit_depth"] == 8 and r["image_format"] == "PNG",
            "Unexpected CMMD partition or format",
        )
        groups[r["original_patient"]].append(r)
    lookup = {r["Patient ID"]: r for r in digest}
    require(
        len(groups) == len(series) == len(digest) == len(lookup) == 1775
        and Counter(map(len, groups.values())) == {2: 949, 4: 826},
        "Unexpected CMMD inventory",
    )
    for field in ("PatientID", "StudyInstanceUID", "SeriesInstanceUID"):
        require(len({s[field] for s in series if s[field]}) == len(series), "Repeated or missing TCIA identifier")
    tasks = []
    excluded = {p for group in DUPLICATE_GROUPS for p in group}
    # The original manifest predates visual decisions. Carry patient-level
    # holds forward even when its only recorded reason was unverified side.
    excluded.update(
        ref["original_patient"]
        for key, pair in review.pairs.items()
        if exact(pair) or review.votes[key]["decision"] == "quarantine"
        for ref in pair
        if ref["dataset"] == "CMMD"
    )
    for s in series:
        p = s["PatientID"]
        d = lookup.get(p)
        require(
            p in groups
            and d
            and s["Collection"] == "CMMD"
            and s["Modality"] == "MG"
            and s["StudyInstanceUID"] == d["Study Instance UID"]
            and s["SeriesInstanceUID"] == d["Series Instance UID"]
            and all(r["study"] == s["StudyInstanceUID"] for r in groups[p])
            and len(groups[p]) == int(s["ImageCount"]) == int(numeric(d["Image Count"])),
            "CMMD digest disagreement",
        )
        if p not in excluded and all(r["quarantine"] == "unverified breast side" for r in groups[p]):
            tasks.append((s, sorted(groups[p], key=lambda r: r["image"])))
    # Interleave study sizes. Never select using clinical outcomes or file order.
    ordered = sorted(tasks, key=lambda task: config_hash(task[0]["SeriesInstanceUID"], 64))
    halves = [[t for t in ordered if len(t[1]) == n] for n in (2, 4)]
    return [t for i in range(max(map(len, halves))) for part in halves for t in part[i : i + 1]]


def _fetch(session, series):
    response = session.get(API + "getImage", params={"SeriesInstanceUID": series["SeriesInstanceUID"]}, timeout=(15, 120))
    response.raise_for_status()
    return _originals(response.content, series)


def _retry(record, pngs, originals):
    """Only zero-hit PNGs enter the second pass, each against every original."""
    require(
        sorted((v for _, v in originals), key=lambda v: v["sop_uid"]) == sorted(record["originals"], key=lambda v: v["sop_uid"]),
        "TCIA originals changed since first pass",
    )
    missed = [i for i, r in enumerate(record["results"]) if not r["hits"]]
    pending = [record["results"][i] for i in missed]
    retry = _match(pending, [pngs[i] for i in missed], originals, frame_peak=True)
    require(all(a["pixels_sha256"] == b["pixels_sha256"] for a, b in zip(pending, retry, strict=True)), "Retry PNG changed")
    return [r["hits"] for r in retry]


def _merge_retry(record, hits):
    previous = record["results"]
    require(len(hits) == sum(not r["hits"] for r in previous), "Incomplete CMMD retry")
    originals = {m["sop_uid"]: m for m in record["originals"]}
    for group in hits:
        for hit in group:
            source = originals.get(hit["sop_uid"])
            require(
                source
                and all(hit.get(k) == v for k, v in source.items())
                and hit["transform"] == FULL_PEAK
                and 0 < hit["crop_peak"] < hit["peak"] <= 255,
                "Invalid CMMD retry evidence",
            )
    pending = iter(hits)
    return dict(record, results=[r if r["hits"] else dict(r, hits=next(pending)) for r in previous])


def _supplement(path, record, pngs, fetch):
    """Bind the extra pass to this immutable base record and this implementation."""
    code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    sidecar = path.with_suffix(f".{code}.frame-peak.json")
    parent = config_hash(record, 64)
    if sidecar.exists():
        saved = load_json(sidecar)
        data = saved["retry"]
        require(
            saved["checksum"] == config_hash(data, 64)
            and data["parent"] == parent
            and data["code"] == code
            and data["method"] == FULL_PEAK,
            "Stale or damaged CMMD retry evidence",
        )
        return _merge_retry(record, data["hits"]), True
    hits = _retry(record, pngs, fetch())
    updated = _merge_retry(record, hits)
    data = dict(parent=parent, code=code, method=FULL_PEAK, hits=hits)
    save_json(dict(retry=data, checksum=config_hash(data, 64)), sidecar)
    return updated, False


def _study(review, session, folder, series, rows, previous=None):
    context = dict(
        series_uid=series["SeriesInstanceUID"],
        study_uid=series["StudyInstanceUID"],
        patient_id=series["PatientID"],
        images=[[r["image"], r["sha256"]] for r in rows],
    )
    path = folder / (config_hash(context, 64) + ".json")
    legacy = previous is not None and (previous / path.name).is_file() and not path.exists()
    if legacy:
        path = previous / path.name
    pngs = []
    for r in rows:
        pixels = review._pixels(dict(r, dataset="CMMD"))
        png = np.ascontiguousarray(np.rint(pixels * 255).astype(np.uint8))
        require(np.array_equal(png.astype(np.float32) / 255, pixels), "Non-8-bit PNG")
        pngs.append(png)
    if path.exists():
        cached = load_json(path)
        record = cached["record"]
        require(
            config_hash(record, 64) == cached["checksum"]
            and config_hash(record["context"], 64) == path.stem
            and record["run"] == path.parent.name
            and [[r["image"], r["sha256"]] for r in record["results"]] == context["images"]
            and [r["pixels_sha256"] for r in record["results"]] == [hashlib.sha256(p).hexdigest() for p in pngs],
            "Stale or damaged CMMD evidence",
        )
        if legacy and any(not r["hits"] for r in record["results"]):
            return _supplement(path, record, pngs, lambda: _fetch(session, series))
        return record, True
    originals = _fetch(session, series)
    record = dict(
        context=context, run=folder.name, originals=[meta for _, meta in originals], results=_match(rows, pngs, originals)
    )
    if any(not r["hits"] for r in record["results"]):
        record = _merge_retry(record, _retry(record, pngs, originals))
    save_json(dict(record=record, checksum=config_hash(record, 64)), path)
    return record, False


def run_cmmd_replay(review, pin, limit=8):
    """Run on an existing verified SourceReview. A full pass requires explicit limit=None."""
    require(limit is None or (type(limit) is int and limit > 0), "Use a positive study count or None")
    cfg = review.cfg
    require(cfg["mode"] == "audit" and not cfg.get("synthetic") and not cfg.get("accepted_audit"), "Unaccepted AUDIT only")
    votes = load_votes(dict(cfg, source_review_id=pin))
    sealed = load_json(decision_file(cfg["output"], pin))
    require(
        sealed == dict(**review.context, votes=review.votes)
        and votes == review.votes
        and votes.keys() == {key for key, pair in review.pairs.items() if not exact(pair)}
        and all(v["pair"] == review.pairs[k] for k, v in votes.items()),
        "Incomplete or stale source review",
    )
    digest = CMMDPNG(cfg["sources"]["CMMD"]).rows(
        "digest", {"Patient ID", "Study Instance UID", "Series Instance UID", "Image Count"}
    )
    protocol = dict(
        method=METHOD,
        api=API,
        review=pin,
        opencv=cv2.__version__,
        numpy=np.__version__,
        pydicom=pydicom.__version__,
        code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    root = review.folder / "cmmd_replay"
    base = dict(protocol, code=BASE_CODE)
    previous = root / config_hash(base, 64)
    require(previous.resolve() == previous, "Unsafe CMMD base folder")
    if previous.exists():
        require(load_json(previous / "protocol.json") == base, "Stale CMMD base protocol")
    protocol["fallback"] = FULL_PEAK
    folder = root / config_hash(protocol, 64)
    require(folder.resolve() == folder, "Unsafe CMMD evidence path")
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(folder / ".lock", timeout=0), requests.Session() as session:
        session.mount(API, HTTPAdapter(max_retries=Retry(total=2, backoff_factor=2, status_forcelist=[429, 502, 503, 504])))
        response = session.get(API + "getSeries?Collection=CMMD&format=json", timeout=(15, 60))
        response.raise_for_status()
        tasks = _inventory(review, response.json(), digest)
        require(tasks, "No eligible studies for replay")
        save_json(protocol, folder / "protocol.json")
        chosen = tasks[:limit]
        print("CMMD replay | selected", len(chosen), "of", len(tasks), "| prior holds", 1775 - len(tasks), flush=True)
        seen = set()
        counts = Counter()
        for i, (series, rows) in enumerate(chosen, 1):
            record, reused = _study(review, session, folder, series, rows, previous)
            counts["frame_peak_images"] += sum(
                len(r["hits"]) == 1 and r["hits"][0]["transform"] == FULL_PEAK for r in record["results"]
            )
            for m in record["originals"]:
                require(m["sop_uid"] not in seen, "SOP reused across studies. Stop.")
                seen.add(m["sop_uid"])
            ok = _unique(record["results"])
            counts["cached_studies"] += int(reused)
            counts["exact_candidate_studies"] += int(ok)
            counts["held_studies"] += int(not ok)
            counts["candidate_images"] += len(rows) if ok else 0
            counts["held_images"] += 0 if ok else len(rows)
            if i <= 8 or i % 10 == 0 or i == len(chosen):
                print(
                    f"{i}/{len(chosen)} | candidates {counts['candidate_images']} images | held {counts['held_images']} images | reused {counts['cached_studies']} studies",
                    flush=True,
                )
        print("Private evidence only. No correspondence CSV, audit approval or training.")
        return dict(counts)
