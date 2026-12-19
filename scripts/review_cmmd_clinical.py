"""Clinical review and optional private correspondence draft. No image access."""

import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from sanvia.stage2 import cmmd_replay as replay
from sanvia.stage2.source_review import _read_manifest
from sanvia.stage2.stage1_artifacts import require
from sanvia.utils.config import config_hash
from sanvia.utils.io import load_json

CODE = "24b998b5777eb503babfe63c1382e6a3d07ac8198fee84d34fbaab6565578bc0"


def _tables(review, pin):
    cfg = review.cfg
    require(
        cfg["mode"] == "audit"
        and not cfg.get("synthetic")
        and not cfg.get("accepted_audit")
        and pin
        and cfg.get("source_review_id") == pin,
        "Reopen the sealed review in unaccepted AUDIT",
    )
    votes = replay.load_votes(cfg)
    require(
        load_json(replay.decision_file(cfg["output"], pin)) == dict(**review.context, votes=review.votes)
        and votes == review.votes
        and votes.keys() == {k for k, pair in review.pairs.items() if not replay.exact(pair)}
        and all(v["pair"] == review.pairs[k] for k, v in votes.items())
        and all(config_hash(pair, 64) == k for k, pair in review.pairs.items()),
        "Stale source review",
    )
    adapter = replay.CMMDPNG(cfg["sources"]["CMMD"])
    folder = Path(cfg["output"]) / "audits" / review.context["base_audit"] / "CMMD"
    inventory, fingerprint = _read_manifest(folder, "CMMD", adapter.cfg["version"])
    require(fingerprint == review.context["manifests"]["CMMD"] and inventory == review.sources["CMMD"], "CMMD inventory changed")
    manifest = load_json(next(p for p in [folder / "candidate_manifest.json", folder / "dataset_manifest.json"] if p.is_file()))
    paths = {}
    for role in ("clinical", "digest", "tompei"):
        (entry,) = [e for e in adapter.annotations if e.get("role") == role]
        paths[role] = adapter.annotation_path(entry)
        require(hashlib.sha256(paths[role].read_bytes()).hexdigest() in manifest["annotation_hashes"], "CMMD workbook changed")
    studies, clinical, imaging, _ = adapter.metadata()
    lesions = pd.read_excel(paths["tompei"], sheet_name="Lesion Details Sheet", dtype=str, keep_default_na=False)
    require(
        lesions.iloc[1, :3].tolist() == ["ID1", "LeftRight", "classification"] and "Notes" in lesions, "Unknown TOMPEI layout"
    )
    notes = set()
    keys = set()
    for patient, side, label, note in lesions.iloc[2:, [0, 1, 2, lesions.columns.get_loc("Notes")]].itertuples(
        index=False, name=None
    ):
        if not (patient or side or label or note):
            continue
        key = (patient.strip(), side.strip())
        require(key in imaging and imaging[key]["classification"] == label.strip(), "TOMPEI lesion and imaging tables disagree")
        keys.add(key)
        if note.strip():
            require(note.strip().lower() == "reversed left and right", "Review unknown TOMPEI note")
            notes.add(key[0])
    require(keys == imaging.keys(), "Incomplete TOMPEI lesion keys")
    return studies, clinical, imaging, notes


def _eligible(review, studies):
    blocked = {p for group in replay.DUPLICATE_GROUPS for p in group}
    blocked.update(
        r["original_patient"]
        for k, pair in review.pairs.items()
        if replay.exact(pair) or review.votes[k]["decision"] == "quarantine"
        for r in pair
        if r["dataset"] == "CMMD"
    )
    groups = defaultdict(list)
    for row in review.sources["CMMD"].values():
        p = row["original_patient"]
        require(p in studies and row["study"] == studies[p]["Study Instance UID"], "CMMD patient or study mismatch")
        groups[p].append(row)
    require(
        groups.keys() == studies.keys()
        and len(groups) == 1775
        and all(len(rows) == int(replay.numeric(studies[p]["Image Count"])) in (2, 4) for p, rows in groups.items()),
        "CMMD inventory incomplete",
    )
    return {
        p: sorted(rows, key=lambda r: r["image"])
        for p, rows in groups.items()
        if p not in blocked and all(r["quarantine"] == "unverified breast side" for r in rows)
    }


def _paths(root, pin):
    require(hashlib.sha256(Path(replay.__file__).read_bytes()).hexdigest() == CODE, "Unexpected CMMD replay implementation")
    paths = {}
    for code, method in [
        (replay.BASE_CODE, None),
        (replay.PEAK_CODE, replay.FULL_PEAK),
        (replay.BOUNDED_CODE, replay.BOUNDED),
        (replay.WIDE_CODE, replay.BOUNDED),
        (CODE, replay.FRACTIONS),
    ]:
        protocol = dict(
            method=replay.METHOD, api=replay.API, review=pin, opencv="4.14.0", numpy="2.4.6", pydicom="3.0.2", code=code
        )
        if method:
            protocol["fallback"] = method
        folder = root / config_hash(protocol, 64)
        if not folder.exists():
            continue
        require(folder.resolve() == folder and load_json(folder / "protocol.json") == protocol, "Invalid CMMD protocol")
        for path in folder.glob("*.json"):
            if len(path.stem) == 64:
                require(path.stem not in paths and not path.is_symlink(), "Ambiguous CMMD cache path")
                paths[path.stem] = path
    return paths


def _no_download():
    raise ValueError("Missing CMMD supplement. No DICOM download allowed")


def _views(paths, context, seen, records=None):
    path = paths.get(config_hash(context, 64))
    require(path is not None, "Missing eligible CMMD record")
    saved = load_json(path)
    record = saved["record"]
    require(
        config_hash(record, 64) == saved["checksum"]
        and record["context"] == context
        and record["run"] == path.parent.name
        and [[r["image"], r["sha256"]] for r in record["results"]] == context["images"],
        "Stale CMMD cache",
    )
    if any(not r["hits"] for r in record["results"]):
        record, _ = replay._supplement(path, record, [], _no_download)
    originals = {r["sop_uid"]: r for r in record["originals"]}
    require(
        replay._unique(record["results"]) and len(originals) == len(record["originals"]) == len(context["images"]),
        "Ambiguous CMMD image match",
    )
    tags = Counter()
    for row in record["results"]:
        (hit,) = row["hits"]
        sop = hit["sop_uid"]
        require(
            sop and sop not in seen and sop in originals and all(hit[k] == v for k, v in originals[sop].items()),
            "Repeated SOP or inconsistent DICOM evidence",
        )
        seen.add(sop)
        tags[hit["laterality"], hit["view"]] += 1
    sides = {s for s, v in tags}
    require(
        sides and sides <= {"L", "R"} and tags == Counter((s, v) for s in sides for v in ("CC", "MLO")),
        "Invalid or incomplete DICOM views",
    )
    if records is not None:
        records[context["patient_id"]] = record
    return sides


def _summary(sides, clinical, imaging, notes):
    rows = []
    for patient in sorted(sides):
        actual = sides[patient]
        expected = {s for s in ("L", "R") if (patient, s) in imaging}
        issues = []
        if actual != expected or any((patient, s) in clinical and s not in actual for s in ("L", "R")):
            issues.append("side coverage")
        if patient in notes:
            issues.append("reversal note")
        breasts = []
        for s in sorted(actual | expected | {s for s in ("L", "R") if (patient, s) in clinical}):
            key = patient, s
            original = clinical.get(key, {}).get("classification", "missing")
            label = imaging.get(key, {}).get("classification", "missing")
            require(
                original in {"missing", "Benign", "Malignant"}
                and label in {"missing", "Benign", "Malignant", "Invisible", "Normal", "Exclusion"},
                "Unexpected clinical or imaging class",
            )
            if (original == "Malignant" and label in {"Normal", "Benign"}) or (
                original == "Benign" and label in {"Malignant", "Invisible"}
            ):
                issues.append("class discordance")
            if original == "missing" and label in {"Benign", "Malignant", "Invisible"}:
                issues.append("finding without clinical row")
            breasts.append(dict(patient=patient, side=s, views=2 if s in actual else 0, clinical=original, tompei=label))
        for breast in breasts:
            rows.append(dict(**breast, review=" / ".join(dict.fromkeys(issues))))
    df = pd.DataFrame(rows)
    flagged = df.review.ne("")
    exclusion = df.tompei.eq("Exclusion")
    return dict(
        counts=dict(
            studies=len(sides),
            images=int(df.views.sum()),
            breasts=int(df.views.gt(0).sum()),
            clinical_rows=int(df.clinical.ne("missing").sum()),
            no_clinical_row=int((df.views.gt(0) & df.clinical.eq("missing")).sum()),
            reversal_notes=len(notes & sides.keys()),
            review_studies=df[flagged].patient.nunique(),
            review_images=int(df[flagged].views.sum()),
            tompei_exclusion_breasts=int(exclusion.sum()),
            tompei_exclusion_studies=df[exclusion].patient.nunique(),
        ),
        cross_table=pd.crosstab(df.clinical, df.tompei),
        impact=pd.crosstab(df.clinical, flagged.rename("study_needs_review"), margins=True),
        issues=df[flagged | exclusion].copy(),
    )


def _collect(review, pin, verified, records=None):
    studies, clinical, imaging, notes = _tables(review, pin)
    queue = _eligible(review, studies)
    required = dict(
        cached_studies=len(queue),
        exact_candidate_studies=len(queue),
        candidate_images=sum(map(len, queue.values())),
        held_studies=0,
        held_images=0,
        no_hit_images=0,
        ambiguous_images=0,
    )
    require(
        queue and verified and all(verified.get(k) == v for k, v in required.items()),
        "Complete section 6F for the full eligible queue",
    )
    paths = _paths(review.folder / "cmmd_replay", pin)
    sides = {}
    seen = set()
    for i, (p, rows) in enumerate(queue.items(), 1):
        context = dict(
            series_uid=studies[p]["Series Instance UID"],
            study_uid=studies[p]["Study Instance UID"],
            patient_id=p,
            images=[[r["image"], r["sha256"]] for r in rows],
        )
        sides[p] = _views(paths, context, seen, records)
        if i % 200 == 0 or i == len(queue):
            print(f"CMMD evidence {i}/{len(queue)}", flush=True)
    return _summary(sides, clinical, imaging, notes), studies, clinical, queue


def review_clinical(review, pin, verified):
    return _collect(review, pin, verified)[0]


# Deliberately omit the production "evidence" column. Review cannot authorize a mapping.
FIELDS = ("patient_id", "file", "sha256", "laterality", "view", "candidate_reference", "study_uid", "series_uid", "sop_uid")
POLICY = "cmmd-whole-study-clinical-holds-v1"


def _holds(report):
    issues = report["issues"]
    reasons = defaultdict(set)
    for row in issues.itertuples():
        if row.review:
            reasons[row.patient].update(row.review.split(" / "))
        if row.tompei == "Exclusion":
            reasons[row.patient].add("TOMPEI Exclusion")
    return {p: sorted(v) for p, v in reasons.items()}


def _candidate_csv(records, keep):
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(FIELDS)
    for p in sorted(keep):
        record = records[p]
        ctx = record["context"]
        reference = f"{record['run']}/{config_hash(ctx, 64)}.json"
        for row in record["results"]:
            (hit,) = row["hits"]
            writer.writerow(
                [
                    p,
                    Path(row["image"]).name,
                    row["sha256"],
                    hit["laterality"],
                    hit["view"],
                    reference,
                    ctx["study_uid"],
                    ctx["series_uid"],
                    hit["sop_uid"],
                ]
            )
    return out.getvalue().encode("utf-8")


def _check_csv(data, records, queue, keep, studies, clinical):
    """Reconcile the serialized rows by SOP, independently of CSV order and file numbering."""
    reader = csv.DictReader(io.StringIO(data.decode("utf-8"), newline=""))
    require(reader.fieldnames == list(FIELDS), "Unexpected CMMD draft schema")
    expected = {r["image"]: (p, r["sha256"]) for p in keep for r in queue[p]}
    by_sop = {}
    for p in keep:
        rec = records[p]
        originals = {o["sop_uid"]: o for o in rec["originals"]}
        reference = rec["run"] + "/" + config_hash(rec["context"], 64) + ".json"
        for result in rec["results"]:
            (hit,) = result["hits"]
            uid = hit["sop_uid"]
            require(uid and uid not in by_sop and uid in originals, "Invalid draft SOP")
            by_sop[uid] = (p, result["image"], originals[uid], reference)
    require(len(by_sop) == len(expected) == sum(len(queue[p]) for p in keep), "Ambiguous retained inventory")
    views = defaultdict(Counter)
    for row in reader:
        p = row["patient_id"]
        name = row["file"]
        key = f"{p}/{name}"
        require(
            None not in row
            and p in keep
            and re.fullmatch(r"[A-Za-z0-9_-]+", p)
            and name
            and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\.png", name)
            and expected.pop(key, None) == (p, row["sha256"]),
            "Unexpected, missing or repeated draft image",
        )
        match = by_sop.pop(row["sop_uid"], None)
        require(match and match[:2] == (p, key), "Wrong SOP for draft image")
        original, ref = match[2:]
        require(
            row["study_uid"] == studies[p]["Study Instance UID"]
            and row["series_uid"] == studies[p]["Series Instance UID"]
            and row["laterality"] == original["laterality"]
            and row["view"] == original["view"]
            and row["candidate_reference"] == ref,
            "Draft tag or evidence disagreement",
        )
        views[p, row["laterality"]][row["view"]] += 1
    require(not expected and not by_sop and all(v == {"CC": 1, "MLO": 1} for v in views.values()), "Incomplete draft membership")
    labeled = {k for k in clinical if k[0] in keep}
    require(labeled <= views.keys(), "Retained clinical side lacks a complete pair")
    classes = Counter(clinical[k]["classification"] for k in labeled)
    require(set(classes) <= {"Benign", "Malignant"}, "Unknown pathology class")
    return dict(
        studies=len(keep),
        images=2 * len(views),
        breasts=len(views),
        unlabeled=len(views) - len(labeled),
        pathology_eligible=len(labeled),
        benign=classes["Benign"],
        malignant=classes["Malignant"],
    ), labeled


def _save_draft(root, manifest, data):
    """Publish one immutable directory on the private output filesystem. Verify on every reuse."""
    require(root.resolve() == root, "Unsafe private CMMD draft folder")
    root.mkdir(parents=True, exist_ok=True)
    draft_id = config_hash(manifest, 64)
    dest = root / draft_id
    require(dest.resolve() == dest, "Unsafe CMMD draft destination")
    if not dest.exists():
        with TemporaryDirectory(dir=root, prefix=".pending-") as tmp:
            pending = Path(tmp) / "draft"
            pending.mkdir()
            (pending / "correspondence.draft.csv").write_bytes(data)
            (pending / "review.json").write_text(json.dumps(manifest, sort_keys=True, indent=2), encoding="utf-8")
            pending.rename(dest)
    csv_path = dest / "correspondence.draft.csv"
    info = dest / "review.json"
    require(
        csv_path.resolve() == csv_path
        and info.resolve() == info
        and load_json(info) == manifest
        and csv_path.read_bytes() == data,
        "Existing private draft changed. Preserve it and investigate",
    )
    return draft_id


def draft_correspondence(review, pin, verified, reviewed, *, plan=None):
    """Create review evidence only, never an input to the training or audit configuration."""
    require(
        not review.cfg["sources"]["CMMD"].get("correspondence") and not review.cfg["sources"]["CMMD"].get("aliases"),
        "Use the original unmapped review",
    )
    require(
        review.folder == Path(review.cfg["output"]).resolve() / "source_reviews" / config_hash(review.context, 64),
        "Wrong source review directory",
    )
    records = {}
    report, studies, clinical, queue = _collect(review, pin, verified, records)
    require(
        reviewed
        and report["counts"] == reviewed["counts"]
        and all(report[k].equals(reviewed[k]) for k in ("cross_table", "impact", "issues")),
        "Clinical review changed. Recheck section 6G",
    )
    holds = _holds(report)
    keep = queue.keys() - holds.keys()
    require(keep and records.keys() == queue.keys() and holds.keys() <= queue.keys(), "Review membership changed")
    data = _candidate_csv(records, keep)
    counts, labeled = _check_csv(data, records, queue, keep, studies, clinical)
    if plan is not None:
        require(
            plan["review"] == pin and plan["held"] == holds.keys() and plan["eligible_pathology"] == labeled,
            "Draft does not match the reviewed exclusion plan",
        )
    counts.update(prior_holds=len(studies) - len(queue), clinical_holds=len(holds), held_images=sum(len(queue[p]) for p in holds))
    manifest = dict(
        policy=POLICY,
        status="draft_pending_independent_review",
        source_review_id=pin,
        target_id=review.context["target_id"],
        source_manifest=review.context["manifests"]["CMMD"],
        replay_code=CODE,
        counts=counts,
        prior_holds=sorted(studies.keys() - queue.keys()),
        clinical_holds=holds,
        merged_record_hashes={p: config_hash(record, 64) for p, record in records.items()},
        pathology_keys_hash=config_hash(sorted(labeled), 64),
        csv_sha256=hashlib.sha256(data).hexdigest(),
    )
    draft_id = _save_draft(review.folder / "cmmd_drafts", manifest, data)
    return dict(draft_id=draft_id, counts=counts, csv_sha256=manifest["csv_sha256"], status=manifest["status"])
