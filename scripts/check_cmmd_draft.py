"""Read-only second implementation of CMMD draft checks. No clinical sign-off or image I/O."""

import csv
import hashlib
import io
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from sanvia.stage2 import cmmd_replay as replay
from sanvia.stage2.cmmd import CMMDPNG, DUPLICATE_GROUPS
from sanvia.stage2.source_pairs import decision_file, exact, load_votes
from sanvia.stage2.stage1_artifacts import require
from sanvia.utils.config import config_hash
from sanvia.utils.io import load_json, sha256_file

CODE = "24b998b5777eb503babfe63c1382e6a3d07ac8198fee84d34fbaab6565578bc0"
SCHEMA = "patient_id,file,sha256,laterality,view,candidate_reference,study_uid,series_uid,sop_uid".split(",")
RETRIES = (
    (replay.PEAK_CODE, replay.FULL_PEAK),
    (replay.BOUNDED_CODE, replay.BOUNDED),
    (replay.WIDE_CODE, replay.BOUNDED),
    (CODE, replay.FRACTIONS),
)


def digest(obj):
    return config_hash(obj, 64)


def _hash(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def _inputs(review, pin):
    cfg = review.cfg
    src = cfg["sources"]["CMMD"]
    require(
        cfg["mode"] == "audit"
        and not cfg.get("synthetic")
        and not cfg.get("accepted_audit")
        and not src.get("correspondence")
        and not src.get("aliases")
        and _hash(pin)
        and cfg["source_review_id"] == pin,
        "Reopen the original unmapped, sealed AUDIT",
    )
    root = Path(cfg["output"]).resolve()
    require(
        review.folder == root / "source_reviews" / digest(review.context) and review.folder.resolve() == review.folder,
        "Review directory mismatch",
    )
    votes = load_votes(cfg)
    require(
        load_json(decision_file(root, pin)) == dict(review.context, votes=votes)
        and votes == review.votes
        and all(digest(pair) == k for k, pair in review.pairs.items())
        and votes.keys() == {k for k, pair in review.pairs.items() if not exact(pair)}
        and all(v["pair"] == review.pairs[k] for k, v in votes.items()),
        "Source decisions changed",
    )
    base = root / "audits" / review.context["base_audit"] / "CMMD"
    manifest = load_json(base / "candidate_manifest.json")
    mark = manifest.pop("fingerprint")
    require(
        mark == digest(manifest) == review.context["manifests"]["CMMD"]
        and manifest["version"] == src["version"]
        and manifest["dataset"] == "CMMD"
        and manifest["file_inventory"] == review.sources["CMMD"],
        "CMMD inventory changed",
    )
    adapter = CMMDPNG(src)
    paths = {}
    for role in ("clinical", "digest", "tompei"):
        (entry,) = [e for e in adapter.annotations if e.get("role") == role]
        paths[role] = adapter.annotation_path(entry)
        require(sha256_file(paths[role]) in manifest["annotation_hashes"], "Workbook fingerprint mismatch")
    studies, clinical, imaging, _ = adapter.metadata()
    lesions = pd.read_excel(paths["tompei"], sheet_name="Lesion Details Sheet", dtype=str, keep_default_na=False)
    require(lesions.iloc[1, :3].tolist() == ["ID1", "LeftRight", "classification"], "Unexpected TOMPEI columns")
    notes = lesions.loc[lesions["Notes"].str.strip().ne("")]
    require(notes["Notes"].str.strip().str.lower().eq("reversed left and right").all(), "Unexpected TOMPEI note")
    blocked = set().union(*DUPLICATE_GROUPS)
    for key, pair in review.pairs.items():
        if exact(pair) or votes[key]["decision"] == "quarantine":
            blocked.update(ref["original_patient"] for ref in pair if ref["dataset"] == "CMMD")
    return manifest["file_inventory"], studies, clinical, imaging, set(notes.iloc[:, 0]), blocked


def _bundle(folder, draft_id, csv_sha256, pin, context):
    require(_hash(draft_id) and _hash(csv_sha256), "Provide the two original draft fingerprints")
    base = folder / "cmmd_drafts" / draft_id
    info = base / "review.json"
    csv_path = base / "correspondence.draft.csv"
    require(info.resolve() == info and csv_path.resolve() == csv_path, "Unsafe review path")
    meta = load_json(info)
    data = csv_path.read_bytes()
    require(
        digest(meta) == draft_id and hashlib.sha256(data).hexdigest() == meta["csv_sha256"] == csv_sha256,
        "Draft or CSV fingerprint changed",
    )
    require(
        meta["source_review_id"] == pin
        and meta["target_id"] == context["target_id"]
        and meta["source_manifest"] == context["manifests"]["CMMD"]
        and meta["replay_code"] == CODE
        and meta["policy"] == "cmmd-whole-study-clinical-holds-v1"
        and meta["status"] == "draft_pending_independent_review",
        "Incorrect CMMD lineage or status",
    )
    return meta, data


def _index(root, pin):
    require(sha256_file(Path(replay.__file__)) == CODE, "Replay implementation changed")
    found = {}
    for code, method in [(replay.BASE_CODE, None), *RETRIES]:
        expected = dict(
            method=replay.METHOD, api=replay.API, review=pin, opencv="4.14.0", numpy="2.4.6", pydicom="3.0.2", code=code
        )
        if method:
            expected["fallback"] = method
        folder = root / digest(expected)
        if not folder.exists():
            continue
        require(folder.resolve() == folder and load_json(folder / "protocol.json") == expected, "Invalid CMMD protocol")
        for path in folder.glob("*.json"):
            if _hash(path.stem):
                require(path.stem not in found and not path.is_symlink(), "Duplicate or unsafe study evidence")
                found[path.stem] = path
    return found


def _resolve(path, expected):
    """Rebuild the supplement chain directly from its parent hashes without calling replay or the draft writer."""
    base = load_json(path)
    rec = base["record"]
    require(
        digest(rec) == base["checksum"] and digest(rec["context"]) == path.stem and rec["run"] == path.parent.name,
        "Broken study record",
    )
    for code, method in RETRIES:
        pending = [r for r in rec["results"] if not r["hits"]]
        if not pending:
            break
        extra = path.with_suffix(f".{code}.frame-peak.json")
        if not extra.exists():
            continue
        require(not extra.is_symlink(), "Unsafe CMMD supplement")
        doc = load_json(extra)
        retry = doc["retry"]
        require(
            digest(retry) == doc["checksum"]
            and retry["parent"] == digest(rec)
            and retry["code"] == code
            and retry["method"] == method
            and len(retry["hits"]) == len(pending),
            "Broken retry chain",
        )
        for row, hits in zip(pending, retry["hits"], strict=True):
            row["hits"] = hits
    require(digest(rec) == expected and all(len(r["hits"]) == 1 for r in rec["results"]), "Missing or changed final evidence")
    return rec


def _check_transform(hit, source):
    kind = hit["transform"]
    if kind == "identity":
        return kind
    x, y, w, h = kind_box = hit["xywh"]
    require(
        all(type(n) is int for n in kind_box)
        and min(x, y) >= 0
        and min(w, h) > 0
        and x + w <= source["width"]
        and y + h <= source["height"],
        "Invalid crop",
    )
    bits = hit.get("source_bits", 8)
    limit = (1 << 16) - 1 if bits == 16 else 255
    peak = hit["peak"]
    require(
        bits in (8, 16)
        and 0 < peak <= limit
        and (
            kind == replay.METHOD
            or (kind == replay.FULL_PEAK and 0 < hit["crop_peak"] < peak)
            or (kind == replay.BOUNDED and bits == 8 and 0 < hit["crop_peak"] < peak < hit["frame_peak"] <= 255)
        ),
        "Invalid scale or pixel depth",
    )
    return kind


def _membership(inventory, studies, blocked, meta):
    groups = defaultdict(dict)
    for key, r in inventory.items():
        p = r["original_patient"]
        require(
            key == r["image"]
            and key.startswith(p + "/")
            and len(key.split("/")) == 2
            and key.endswith(".png")
            and _hash(r["sha256"])
            and r["study"] == studies[p]["Study Instance UID"],
            "Inventory identity mismatch",
        )
        groups[p][key] = r
        if r["quarantine"] != "unverified breast side":
            blocked.add(p)
    require(
        groups.keys() == studies.keys()
        and all(len(rows) == int(float(studies[p]["Image Count"])) in (2, 4) for p, rows in groups.items()),
        "Incomplete study inventory",
    )
    prior = blocked & groups.keys()
    require(
        sorted(prior) == meta["prior_holds"] and groups.keys() - prior == meta["merged_record_hashes"].keys(),
        "Incorrect previous holds or replay coverage",
    )
    return {p: rows for p, rows in groups.items() if p not in prior}


def _evidence(groups, studies, paths, checks):
    matches = {}
    sops = set()
    projections = Counter()
    transforms = Counter()
    for i, (p, rows) in enumerate(sorted(groups.items()), 1):
        study = studies[p]["Study Instance UID"]
        series = studies[p]["Series Instance UID"]
        key = digest(
            dict(patient_id=p, study_uid=study, series_uid=series, images=[[k, rows[k]["sha256"]] for k in sorted(rows)])
        )
        require(key in paths, "Missing cached study")
        path = paths[key]
        rec = _resolve(path, checks[p])
        originals = {o["sop_uid"]: o for o in rec["originals"]}
        require(len(rec["results"]) == len(rows) == len(rec["originals"]) == len(originals), "Study cardinality mismatch")
        for result in rec["results"]:
            name = result["image"]
            (hit,) = result["hits"]
            uid = hit["sop_uid"]
            require(
                name in rows
                and name not in matches
                and result["sha256"] == rows[name]["sha256"]
                and _hash(result["pixels_sha256"])
                and _hash(hit["dicom_sha256"])
                and uid
                and uid not in sops
                and uid in originals
                and all(hit[k] == v for k, v in originals[uid].items()),
                "Unverified image or SOP",
            )
            sops.add(uid)
            transforms[_check_transform(hit, rows[name])] += 1
            side = originals[uid]["laterality"]
            view = originals[uid]["view"]
            require(side in {"L", "R"} and view in {"CC", "MLO"}, "Unsupported projection")
            projections[p, side, view] += 1
            matches[name] = (p, Path(name).name, result["sha256"], side, view, rec["run"] + "/" + path.name, study, series, uid)
        if i % 250 == 0 or i == len(groups):
            print(f"Independent CMMD checks {i}/{len(groups)}", flush=True)
    keys = {(p, s) for p, s, _ in projections}
    require(projections == Counter((p, s, v) for p, s in keys for v in ("CC", "MLO")), "Repeated or missing projection")
    return matches, keys, transforms


def _clinical_holds(keys, patients, clinical, imaging, notes):
    reasons = defaultdict(set)
    for p in patients & notes:
        reasons[p].add("reversal note")
    for key in keys | clinical.keys() | imaging.keys():
        p, _ = key
        if p not in patients:
            continue
        if key not in keys or key not in imaging:
            reasons[p].add("side coverage")
        label = imaging.get(key, {}).get("classification")
        dx = clinical.get(key, {}).get("classification")
        if label == "Exclusion":
            reasons[p].add("TOMPEI Exclusion")
        if (dx, label) in {("Malignant", "Normal"), ("Malignant", "Benign"), ("Benign", "Malignant"), ("Benign", "Invisible")}:
            reasons[p].add("class discordance")
        if dx is None and label in {"Invisible", "Benign", "Malignant"}:
            reasons[p].add("finding without clinical row")
    return {p: sorted(v) for p, v in reasons.items()}


def _reconcile(data, matches, keep):
    rows = csv.reader(io.StringIO(data.decode("utf-8"), newline=""), strict=True)
    require(next(rows, None) == SCHEMA, "Wrong CSV schema")
    expected = {name for name, row in matches.items() if row[0] in keep}
    n = len(expected)
    for row in rows:
        require(len(row) == len(SCHEMA), "Invalid CSV row")
        key = row[0] + "/" + row[1]
        require(key in expected and tuple(row) == matches[key], "Held, repeated or inconsistent CSV row")
        expected.remove(key)
    require(not expected, "Missing CSV rows")
    return n


def _checked_records(review, pin, draft_id, csv_sha256):
    inventory, studies, clinical, imaging, notes, blocked = _inputs(review, pin)
    meta, data = _bundle(review.folder, draft_id, csv_sha256, pin, review.context)
    groups = _membership(inventory, studies, blocked, meta)
    paths = _index(review.folder / "cmmd_replay", pin)
    matches, keys, transforms = _evidence(groups, studies, paths, meta["merged_record_hashes"])
    holds = _clinical_holds(keys, groups.keys(), clinical, imaging, notes)
    require(holds == meta["clinical_holds"], "Wrong whole-study exclusions")
    keep = groups.keys() - holds.keys()
    n = _reconcile(data, matches, keep)
    retained = {k for k in keys if k[0] in keep}
    labeled = retained & clinical.keys()
    require(digest(sorted(labeled)) == meta["pathology_keys_hash"], "Clinical membership mismatch")
    labels = Counter(clinical[k]["classification"] for k in labeled)
    counts = dict(
        prior_holds=len(studies) - len(groups),
        clinical_holds=len(holds),
        held_images=len(matches) - n,
        studies=len(keep),
        images=n,
        breasts=len(retained),
        unlabeled=len(retained) - len(labeled),
        pathology_eligible=len(labeled),
        benign=labels["Benign"],
        malignant=labels["Malignant"],
    )
    require(
        n == 2 * len(retained) and len(labeled) == labels["Benign"] + labels["Malignant"] and counts == meta["counts"],
        "Draft totals do not match evidence",
    )
    report = dict(
        status="technical_checks_passed_pending_human_review",
        draft_id=draft_id,
        csv_sha256=csv_sha256,
        counts=counts,
        replayed_evidence=len(matches),
        transforms=dict(transforms),
    )

    return report, inventory, matches, clinical, imaging, holds


def check_cmmd_draft(review, pin, draft_id, csv_sha256):
    return _checked_records(review, pin, draft_id, csv_sha256)[0]
