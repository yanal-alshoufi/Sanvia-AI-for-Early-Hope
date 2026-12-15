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
# Read the immutable first two passes produced by 5d327a7.
PEAK_CODE = "7b32b08ddf14664614bd0103a2f37d1874e378d4d6e094a320f59301227702ae"
BOUNDED = "cmmd-bounded-divisor-area-v1"
# 51b2d45 already ran the bounded retry on fresh studies and saved separate
# supplements for earlier studies. Neither needs another 8-bit search.
BOUNDED_CODE = "c87195347148ea25fecb86b39a61b9fd358f8240ea907d88ca6233473c96f959"
# 4c73fe6 verified unsigned 16-bit sources and stored immutable study evidence.
WIDE_CODE = "4000bf14664f27083a39c1b141e0f17cf0ff5c2caa5121c1be08740ebc157e70"
FRACTIONS = "cmmd-small-denominator-crops-v1"
VIEWS = {"399162004": "CC", "399368009": "MLO"}


def _sizes(image, *, extended=False):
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
    if extended:
        # Harmonics can outrank the fundamental, especially for narrow crops.
        # Add the strongest individual peaks and their reflected periods.
        for f in np.argsort(-power[: n // 2 + 1])[:3]:
            result.update((int(f), n - int(f)))
    return sorted(v for v in result if v >= max(32, n // (10 if extended else 6)))


def _exact_scale(crop, png, maximum, extended):
    """Test a single global integer divisor, always checking the complete output."""
    low = int(crop.max())
    if low == 0:
        return None
    # A positive area average cannot exceed the largest scaled input.
    # Allow one gray level of rounding in this proposal filter only.
    high = min(maximum, low * 255 // max(1, int(png.max()) - 1)) if extended else low
    # Index the original uint16 samples without truncating the low byte. For
    # this wider domain test just crop and frame peaks, never 65k full resizes.
    wide = crop.dtype == np.uint16
    values = np.arange(low + 1 if wide else 256, dtype=np.float64)
    divisors = range(low, high + 1)
    if wide:
        divisors = [low, maximum] if extended and low < maximum <= high else [low]
    for divisor in divisors:
        lut = np.minimum(values / divisor * 255, 255).astype(np.uint8)
        scaled = lut[crop] if wide else cv2.LUT(crop, lut)
        result = cv2.resize(scaled, png.shape[::-1], interpolation=cv2.INTER_AREA)
        if np.array_equal(result, png):
            if divisor == low:
                return dict(transform=METHOD, peak=low)
            evidence = dict(transform=FULL_PEAK if divisor == maximum else BOUNDED, peak=divisor, crop_peak=low)
            if divisor != maximum:
                evidence["frame_peak"] = maximum
            return evidence
    return None


def _replay(raw, png, sizes, *, extended=False):
    """Correlation locates a crop. Only full-resolution byte equality supplies evidence."""
    if np.array_equal(raw, png):
        return dict(transform="identity")
    if raw.shape != png.shape:
        return None
    # Propose offsets inexpensively. A missed box leaves the study unresolved.
    maximum = int(raw.max()) if extended else None
    # OpenCV template matching requires equal uint8 or float32 input types.
    # Use float32 for localization only. Exact replay still uses the raw crop.
    search = raw.astype(np.float32) if raw.dtype == np.uint16 else raw
    small = cv2.resize(search, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    for w, h, probe in sizes:
        # A fixed five-pixel border has a known offset even for high-frequency
        # synthetic inputs where quarter-scale template scores are unreliable.
        if (w, h) == (raw.shape[1] - 10, raw.shape[0] - 10):
            x = y = 5
        else:
            if cv2.minMaxLoc(cv2.matchTemplate(small, probe.astype(search.dtype, copy=False), cv2.TM_CCOEFF_NORMED))[1] < 0.85:
                continue
            template = cv2.resize(png, (w, h), interpolation=cv2.INTER_AREA)
            _, peak, _, (x, y) = cv2.minMaxLoc(
                cv2.matchTemplate(search, template.astype(search.dtype, copy=False), cv2.TM_CCOEFF_NORMED)
            )
            if peak < 0.9:
                continue
        crop = raw[y : y + h, x : x + w]
        evidence = _exact_scale(crop, png, maximum, extended)
        if evidence:
            return dict(**evidence, xywh=[x, y, w, h])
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
                code.get("CodingSchemeDesignator") == "SCT" and view and d.get("ViewPosition", "") in ("", view),
                "Unsupported or conflicting CMMD projection",
            )
            bits = d.get("BitsAllocated")
            require(
                bits in (8, 16)
                and d.get("BitsStored") == bits
                and d.get("HighBit") == bits - 1
                and d.get("PixelRepresentation") == 0
                and d.get("SamplesPerPixel") == 1
                and d.get("PhotometricInterpretation") == "MONOCHROME2"
                and int(d.get("NumberOfFrames", 1)) == 1,
                "Unsupported CMMD pixel format. Expected unsigned single-frame MONOCHROME2, 8/8 or 16/16 bits",
            )
            raw = d.pixel_array
            require(
                raw.ndim == 2 and raw.dtype == (np.uint16 if bits == 16 else np.uint8) and raw.max() > raw.min(),
                "Unexpected DICOM pixels",
            )
            meta = dict(sop_uid=sop, laterality=side, view=view, dicom_sha256=hashlib.sha256(data).hexdigest())
            if bits == 16:
                meta["source_bits"] = 16
            images.append((raw, meta))
    tags = {(m["laterality"], m["view"]) for _, m in images}
    require(
        len(tags) == len(images) and all({(s, "CC"), (s, "MLO")} <= tags for s, _ in tags), "Incomplete or repeated breast views"
    )
    return images


def _fractions(n):
    """Small integer resize ratios can have weak or aliased spectral peaks."""
    return {round(n * k / d) for d in range(2, 6) for k in range(1, d) if round(n * k / d) >= 32}


def _match(rows, pngs, originals, *, extended=False, fractions=False):
    results = []
    for row, png in zip(rows, pngs, strict=True):
        widths, heights = _sizes(png, extended=extended), _sizes(png.T, extended=extended)
        boxes = [(w, h) for w in widths for h in heights]
        if fractions:
            # Existing proposals already failed on every original. Only try new boxes.
            ws = set(widths) | _fractions(png.shape[1])
            hs = set(heights) | _fractions(png.shape[0])
            boxes = sorted({(w, h) for w in ws for h in hs}.difference(boxes))
        sizes = [(w, h, cv2.resize(png, (w // 4, h // 4), interpolation=cv2.INTER_AREA)) for w, h in boxes]
        hits = []
        for raw, meta in originals:
            evidence = _replay(raw, png, sizes, extended=extended)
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
    retry = _match(pending, [pngs[i] for i in missed], originals, extended=True)
    for j, i in enumerate(missed):
        if not retry[j]["hits"]:
            (retry[j],) = _match([pending[j]], [pngs[i]], originals, extended=True, fractions=True)
    require(all(a["pixels_sha256"] == b["pixels_sha256"] for a, b in zip(pending, retry, strict=True)), "Retry PNG changed")
    return [r["hits"] for r in retry]


def _merge_retry(record, hits):
    previous = record["results"]
    require(len(hits) == sum(not r["hits"] for r in previous), "Incomplete CMMD retry")
    originals = {m["sop_uid"]: m for m in record["originals"]}
    for group in hits:
        for hit in group:
            source = originals.get(hit["sop_uid"])
            limit = 65535 if source and source.get("source_bits") == 16 else 255
            require(
                source
                and all(hit.get(k) == v for k, v in source.items())
                and (
                    (hit["transform"] == FULL_PEAK and 0 < hit["crop_peak"] < hit["peak"] <= limit)
                    or (
                        limit == 255
                        and hit["transform"] == BOUNDED
                        and 0 < hit["crop_peak"] < hit["peak"] < hit["frame_peak"] <= 255
                    )
                    or (hit["transform"] == METHOD and 0 < hit["peak"] <= limit)
                ),
                "Invalid CMMD retry evidence",
            )
    pending = iter(hits)
    return dict(record, results=[r if r["hits"] else dict(r, hits=next(pending)) for r in previous])


def _supplement(path, record, pngs, fetch):
    """Bind the extra pass to this immutable base record and this implementation."""
    code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for implementation, method in [(PEAK_CODE, FULL_PEAK), (BOUNDED_CODE, BOUNDED), (WIDE_CODE, BOUNDED), (code, FRACTIONS)]:
        sidecar = path.with_suffix(f".{implementation}.frame-peak.json")
        parent = config_hash(record, 64)
        if sidecar.exists():
            saved = load_json(sidecar)
            data = saved["retry"]
            require(
                saved["checksum"] == config_hash(data, 64)
                and data["parent"] == parent
                and data["code"] == implementation
                and data["method"] == method,
                "Stale or damaged CMMD retry evidence",
            )
            record = _merge_retry(record, data["hits"])
            if implementation == code or all(r["hits"] for r in record["results"]):
                return record, True
    hits = _retry(record, pngs, fetch())
    updated = _merge_retry(record, hits)
    data = dict(parent=parent, code=code, method=FRACTIONS, hits=hits)
    save_json(dict(retry=data, checksum=config_hash(data, 64)), sidecar)
    return updated, False


def _study(review, session, folder, series, rows, previous=None, *, completed=None, cache_only=False, retry_only=False):
    def fetch():
        require(not cache_only, "Required CMMD cache missing or incompatible. Stopped before series download.")
        return _fetch(session, series)

    context = dict(
        series_uid=series["SeriesInstanceUID"],
        study_uid=series["StudyInstanceUID"],
        patient_id=series["PatientID"],
        images=[[r["image"], r["sha256"]] for r in rows],
    )
    path = folder / (config_hash(context, 64) + ".json")
    legacy = False
    if not path.exists() and previous is not None:
        for root in previous if isinstance(previous, tuple) else (previous,):
            if (root / path.name).is_file():
                path = root / path.name
                legacy = True
                break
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
        if retry_only:
            require(any(not r["hits"] for r in record["results"]), "Selected CMMD study has no cached miss")
        if legacy and path.parent != completed and any(not r["hits"] for r in record["results"]):
            return _supplement(path, record, pngs, fetch)
        return record, True
    require(not retry_only, "No prior CMMD study evidence. Retry stopped before download.")
    originals = fetch()
    record = dict(
        context=context, run=folder.name, originals=[meta for _, meta in originals], results=_match(rows, pngs, originals)
    )
    if any(not r["hits"] for r in record["results"]):
        record = _merge_retry(record, _retry(record, pngs, originals))
    save_json(dict(record=record, checksum=config_hash(record, 64)), path)
    return record, False


def run_cmmd_replay(review, pin, limit=8, *, require_cached=0, retry_indices=None):
    """Run on an existing verified SourceReview. A full pass requires explicit limit=None."""
    require(limit is None or (type(limit) is int and limit > 0), "Use a positive study count or None")
    require(type(require_cached) is int and require_cached >= 0, "Invalid CMMD cached prefix")
    if retry_indices is not None:
        require(
            limit is None
            and require_cached == 0
            and isinstance(retry_indices, (list, tuple))
            and retry_indices
            and all(type(i) is int and i > 0 for i in retry_indices)
            and len(set(retry_indices)) == len(retry_indices),
            "Select distinct one-based CMMD retry indices with limit=None and no cached prefix",
        )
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
    previous = []
    bounded = dict(protocol, code=BOUNDED_CODE, fallback=BOUNDED)
    completed = root / config_hash(bounded, 64)
    for earlier in (
        dict(protocol, code=WIDE_CODE, fallback=BOUNDED),
        bounded,
        dict(protocol, code=PEAK_CODE, fallback=FULL_PEAK),
        dict(protocol, code=BASE_CODE),
    ):
        prior = root / config_hash(earlier, 64)
        require(prior.resolve() == prior, "Unsafe CMMD base folder")
        if prior.exists():
            require(load_json(prior / "protocol.json") == earlier, "Stale CMMD base protocol")
            previous.append(prior)
    protocol["fallback"] = FRACTIONS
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
        if retry_indices is not None:
            require(max(retry_indices) <= len(tasks), "CMMD retry index outside the eligible queue")
            chosen = [tasks[i - 1] for i in sorted(retry_indices)]
            print("Selected retry studies only. Counts below are for this subset.", flush=True)
        print("CMMD replay | selected", len(chosen), "of", len(tasks), "| prior holds", 1775 - len(tasks), flush=True)
        require(require_cached <= len(chosen), "Required CMMD cache exceeds selected studies")
        seen = set()
        counts = Counter()
        for i, (series, rows) in enumerate(chosen, 1):
            record, reused = _study(
                review,
                session,
                folder,
                series,
                rows,
                tuple(previous),
                completed=completed,
                cache_only=i <= require_cached,
                retry_only=retry_indices is not None,
            )
            counts["uint16_originals"] += sum(meta.get("source_bits") == 16 for meta in record["originals"])
            counts["frame_peak_images"] += sum(
                len(r["hits"]) == 1 and r["hits"][0]["transform"] == FULL_PEAK for r in record["results"]
            )
            counts["bounded_scale_images"] += sum(
                len(r["hits"]) == 1 and r["hits"][0]["transform"] == BOUNDED for r in record["results"]
            )
            counts["no_hit_images"] += sum(not r["hits"] for r in record["results"])
            counts["ambiguous_images"] += sum(len(r["hits"]) > 1 for r in record["results"])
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
