"""Development-only source matching. Arithmetic consistency never authorizes supervision."""

import csv
import hashlib
import io
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from sanvia.stage2.stage1_artifacts import require
from sanvia.utils.io import load_json, save_json, sha256_file

from .annotations import COORD, annotation_rows, image_id
from .config import digest
from .geometry import transform

VERSION = "vindr-mammo-clip-v1"
REVISION = "0d68563352c06784400080e140ae3d447e779283"
SHA = "4ee88b1a61c19bc12d12cf259a6b79a478d84f933aba0cb6824d0939fef45f29"
URL = f"https://raw.githubusercontent.com/batmanlab/Mammo-CLIP/{REVISION}/src/codebase/data_csv/vindr_detection_v1_folds.csv"
PNG = (912, 1520)
TOL = 0.01


def coordinates(row, prefix=""):
    try:
        return [float(row[prefix + k]) for k in COORD]
    except (ValueError, TypeError):
        return None


def inside(b, wh):
    return bool(b and 0 <= b[0] < b[2] <= wh[0] and 0 <= b[1] < b[3] <= wh[1])


def read_reference(allowed, local=None):
    if local:
        content = Path(local).read_bytes()
    else:
        with urlopen(URL, timeout=90) as stream:
            content = stream.read()
    require(hashlib.sha256(content).hexdigest() == SHA, "Mammo-CLIP CSV checksum mismatch")
    refs = defaultdict(list)
    for r in csv.DictReader(io.StringIO(content.decode("utf-8-sig"))):
        key = image_id(r["image_id"])
        if key in allowed and r["split"] == "training" and any(r[k] for k in COORD):
            refs[key].append(r)
    return refs


def matrix(bounds):
    x, y, u, v = bounds
    a, b = PNG[0] / (u - x), PNG[1] / (v - y)
    return np.array([[a, 0, -a * x], [0, b, -b * y], [0, 0, 1.0]])


def valid_crop(bounds, wh):
    return inside(bounds, (wh[0] - 5, wh[1] - 5)) and min(bounds[:2]) >= 5 and all(type(i) is int for i in bounds)


def infer(src, box, wh):
    scale = (np.subtract(box[2:], box[:2])) / np.subtract(src[2:], src[:2])
    start = src[:2] - np.array(box[:2]) / scale
    extent = PNG / scale
    p = np.r_[start, extent]
    x, y, w, h = map(int, p.round())
    bounds = [x, y, x + w, y + h]
    if np.max(abs(p - p.round())) < TOL and valid_crop(bounds, wh) and np.max(abs(transform(src, matrix(bounds)) - box)) < TOL:
        return bounds
    return None


def lesion(r, refs, wh):
    src = coordinates(r)
    item = dict(
        source=src,
        source_text=[r[k] for k in COORD],
        category=r["finding_categories"],
        reference=None,
        corrected=None,
        crop=None,
        status="invalid_source",
    )
    if not inside(src, wh):
        return item
    matches = []
    for candidate in refs:
        coords = coordinates(candidate)
        if (
            candidate["patient_id"] == r["study_id"]
            and candidate["series_id"] == r["series_id"]
            and candidate["laterality"] == r["laterality"]
            and candidate["view"] == r["view_position"]
            and (int(candidate["width"]), int(candidate["height"])) == wh
            and coords
            and np.max(np.abs(np.subtract(coords, src))) <= TOL
        ):
            matches.append(candidate)
    if len(matches) != 1:
        return dict(item, status="ambiguous" if matches else "unmatched")
    box = coordinates(matches[0], "resized_")
    item.update(reference=box, status="outside_or_invalid_png")
    if inside(box, PNG):
        crop = infer(src, box, wh)
        item.update(crop=crop, corrected=box, status="candidate_only" if crop else "inconsistent_crop")
    return item


def resolve(items, wh, evidence=None):
    # First reproduce the independent queue, then separately check a shared crop.
    crops = {tuple(i["crop"]) for i in items if i["crop"]}
    complete = len(crops) == 1 and all(i["crop"] for i in items)
    for i in items:
        if i["crop"] and not complete:
            i["status"] = "review_whole_image"
        if i["crop"]:
            m = matrix(i["crop"])
            i.update(matrix=m, inverse=np.linalg.inv(m), error=float(np.max(abs(transform(i["source"], m) - i["reference"]))))
    bounds = evidence["bounds"] if evidence else list(next(iter(crops))) if len(crops) == 1 else None
    if not valid_crop(bounds, wh):
        return False, None, "missing_or_conflicting_crop"
    m = matrix(bounds)
    for i in items:
        if i["status"] in ("invalid_source", "ambiguous", "unmatched", "duplicate", "missing_coordinates"):
            return False, None, i["status"]
        box = transform(i["source"], m).tolist()
        if not inside(box, PNG):
            return False, None, "outside_shared_crop"
        error = float(np.max(abs(np.subtract(box, i["reference"])))) if inside(i["reference"], PNG) else None
        i.update(shared_projection=box, reference_error=error)
        if not evidence and (error is None or error >= TOL):
            return False, None, "reference_disagreement"
        if np.max(abs(transform(box, np.linalg.inv(m)) - i["source"])) >= TOL:
            return False, None, "inverse_error"
    if not evidence:
        return False, bounds, "no_independent_provenance"
    if len({tuple(i["shared_projection"]) for i in items}) != len(items):
        return False, None, "duplicate"
    for i in items:
        i["corrected"] = i["shared_projection"]
    return True, bounds, None


def corrected(td, allowed, dims, breast, findings, *, private, local=None, records=None, records_sha=None, dicoms=None):
    require(findings.is_file(), "Missing original findings")
    if td.extras.get("protocol", {}).get("target_id") == "b7d2febe7325cddcf3de5e394dd0ae0620f9ac9dec0ee7cec2927abb01df318b":
        require(
            sha256_file(findings) == "59cae3a856026b8b5822ed545e5150efce43f8f2f8aca991ce69d1fd221e4cbc"
            and sha256_file(breast) == "8e5369dbd5cbd52a0fa9a4567a27cd04658611a55387dd751dc01473d5723f41",
            "Reviewed annotation files changed",
        )
    refs = read_reference(allowed, local)
    evidence = {}
    if records:
        require(sha256_file(records) == records_sha, "Supply the trusted conversion ledger SHA-256")
        evidence = load_json(records)
        require(set(evidence) <= set(allowed), "Conversion records outside V2 development")
    paths = {
        r[v + "_image_id"]: str(r[v + "_image_path"])
        for df in (td.train_df, td.val_df)
        for r in df.to_dict("records")
        for v in ("cc", "mlo")
    }
    groups = defaultdict(list)
    for key, r in annotation_rows(findings, allowed, True):
        require(dims[key] == (int(r["width"]), int(r["height"])) and tuple(allowed[key][4]) == PNG, "Unexpected source/PNG size")
        if not any(r[k].strip() for k in COORD):
            if "No Finding" not in r["finding_categories"]:
                groups[key].append(dict(lesion(r, [], dims[key]), status="missing_coordinates"))
            continue
        groups[key].append(lesion(r, refs[key], dims[key]))
    images, boxes, projections = {}, {}, {}
    counts, recovered, reasons = Counter(), Counter(), Counter()
    displacement = []
    direct_hits = 0
    coverage = defaultdict(Counter)
    for key, items in groups.items():
        study, series, side, view, _, _, split = allowed[key]
        wh = dims[key]
        sha = td.extras["verified_png_hashes"][paths[key]]
        record = evidence.get(key)
        if dicoms:
            from .conversion import replay

            replayed = replay(Path(dicoms), study, key, wh, Path(paths[key]), sha)
            if replayed:
                require(not record or record["bounds"] == replayed["bounds"], "Conversion evidence disagrees")
                record = replayed
            elif (Path(dicoms) / study / (key + ".dicom")).exists():
                record = None
        if record is not None:
            require(
                record["png_sha256"] == sha
                and record["source_wh"] == list(wh)
                and record["provenance"].strip()
                and valid_crop(record["bounds"], wh),
                "Invalid conversion evidence",
            )
        for i, a in enumerate(items):
            if inside(a["source"], wh) and any(
                inside(b["source"], wh) and np.max(abs(np.subtract(a["source"], b["source"]))) <= TOL for b in items[:i]
            ):
                a.update(status="duplicate", crop=None)
        verified, bounds, reason = resolve(items, wh, record)
        m = matrix(bounds) if bounds else None
        if bounds:
            projections[key] = m.tolist()
        images[key] = dict(
            study=study,
            series=series,
            side=side,
            view=view,
            split=split,
            source_wh=wh,
            png_wh=PNG,
            png_sha256=sha,
            bounds=bounds,
            matrix=m,
            inverse=np.linalg.inv(m) if bounds else None,
            verified=verified,
            evidence=record,
            rejection=reason,
            lesions=items,
        )
        group = coverage[f"{split}/{side}/{view}"]
        if verified:
            boxes[key] = [i["corrected"] for i in items]
            group["verified_images"] += 1
        else:
            reasons[reason] += len(items)
        group["candidate_images"] += int(all(i["status"] == "candidate_only" for i in items))
        for item in items:
            status = item["status"]
            counts[status] += 1
            if verified:
                recovered[status] += 1
            if status == "candidate_only":
                group["candidate_boxes"] += 1
                b = item["reference"]
                center = np.reshape(item["source"], (2, 2)).mean(0) * PNG / wh
                displacement.append(np.linalg.norm(center - np.reshape(b, (2, 2)).mean(0)))
                direct_hits += int(np.all(center >= b[:2]) and np.all(center <= b[2:]))
    manifest = dict(
        version=VERSION,
        dataset=td.dataset_manifest_hash,
        split_id=td.split_id,
        reference_revision=REVISION,
        reference_sha256=SHA,
        breast_sha256=sha256_file(breast),
        findings_sha256=sha256_file(findings),
        evidence_sha256=records_sha if records else None,
        images=images,
    )
    fingerprint = digest(manifest)
    path = Path(private) / VERSION / fingerprint / "manifest.json"
    save_json(manifest, path)
    require(digest(load_json(path)) == fingerprint, "Private manifest verification failed")
    td.extras.update(spatial=images, projections=projections)
    return boxes, dict(
        version=VERSION,
        fingerprint=fingerprint,
        counts=counts,
        coverage=coverage,
        verified_images=len(boxes),
        median_displacement=np.median(displacement) if displacement else None,
        direct_hits=direct_hits,
        verified={k: recovered[k] for k in counts},
        excluded={k: v - recovered[k] for k, v in counts.items()},
        reasons=reasons,
    )
