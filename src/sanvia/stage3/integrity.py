"""Read the sealed VinDr V2 bundle without opening source datasets or writing historical folders."""

import csv
from pathlib import Path

import pandas as pd

from sanvia.clean_stage1.protocol import development_files
from sanvia.stage2.stage1_artifacts import fit_target, require
from sanvia.stage2.target_integrity import V2_LABEL_CODE, VERSION, _fitted, _identity, pinned_review
from sanvia.stage2.target_labels import reconcile
from sanvia.utils.config import load_config
from sanvia.utils.io import load_json

from .config import ROOT, digest

PROTOCOL = "f05903e9a84456df0252b2259d9a1c7adb1c1f70ff80a2e72cfcbf057e6fcc8a"
VIEWS = ("cc", "mlo")


def validate(td):
    jobs = development_files(td)
    frame = pd.concat([td.train_df, td.val_df])
    require(
        frame.sample_id.is_unique
        and not frame.duplicated(["study_id", "laterality"]).any()
        and frame.laterality.isin(["L", "R"]).all(),
        "Invalid breast pairing",
    )
    ids = pd.concat([frame[v + "_image_id"] for v in VIEWS])
    require(
        ids.is_unique and ids.notna().all() and (ids != "").all() and len(jobs) == len(set(jobs.values())) == len(ids),
        "Duplicate or missing image",
    )
    if "patient_id" in frame:
        patients = frame[frame.patient_id.notna() & frame.patient_id.ne("")]
        require(patients.groupby("patient_id").final_split.nunique().le(1).all(), "Patient crosses splits")
    return jobs


def reviewed(drive):
    drive = Path(drive)
    cfg = load_config(ROOT / "configs")
    paths = cfg["data"]["paths"]
    root = drive / Path(paths["data_dir"]).name
    p = load_json(drive / "SANVIA_Stage1_Clean_Expanded" / PROTOCOL / "protocol.json")
    require(digest(p) == PROTOCOL and p["official_test_used"] is False, "Unrecognized Stage 1 protocol")
    base = drive / "SANVIA_Stage2_Outputs" / "target_integrity" / VERSION
    matches = [d for d in base.glob("*/label_review.json") if load_json(d).get("target_id") == p["target_id"]]
    require(len(matches) == 1, "Expected exactly one accepted VinDr V2 review")
    review = load_json(matches[0])
    require(_identity(review) == p["target_id"] and review["label_code"] == V2_LABEL_CODE, "V2 decisions changed")
    folder, _ = pinned_review(base, review["scan_id"], V2_LABEL_CODE)
    require(
        folder == matches[0].parent
        and review["dataset_manifest_hash"] == p["manifest"]
        and review["split_id"] == p["split"]
        and review["dataset_id"] == p["dataset"],
        "Review identity mismatch",
    )
    entries = load_json(folder / "development_integrity.json")
    assignments = load_json(folder / "assignments.json")
    dev = []
    locked = set()
    with (folder / "final_sample_manifest.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            part = assignments[r["study_id"]]
            require(r["final_split"] == part, "Study assignment changed")
            if part == "official_test":
                require(r["official_split"] == "test", "Official assignment mismatch")
                locked.add((r["study_id"], r["laterality"]))
                continue
            require(part in ("train", "validation") and r["official_split"] == "training", "Unexpected development split")
            dev.append(r)
    require(len(locked) == 2000 and len({s for s, _ in locked}) == 1000, "Unexpected locked inventory")
    fitted = p["fitted"]
    rows, decisions = reconcile(dev, entries, fitted["age_enabled"])
    require(digest(decisions) == review["decisions_hash"] and decisions == review["decisions"], "Duplicate decisions changed")
    images = root / paths["images_dir"]
    mapping = {}
    for r in rows:
        for v in VIEWS:
            rel = r[v + "_image_relpath"]
            require(rel in entries and ".." not in Path(rel).parts and not Path(rel).is_absolute(), "Unknown image")
            mapping[rel] = str(images / rel)
    td = fit_target(
        cfg,
        review,
        rows,
        mapping,
        dict(enabled=fitted["age_enabled"], reason=fitted["age_reason"]),
        reviewed_window=fitted["normalizer"],
    )
    td.extras["verified_png_hashes"] = {path: entries[rel]["sha256"] for rel, path in mapping.items()}
    require(_fitted(td) == fitted == review["fitted"], "Train-only statistics changed")
    require(
        (td.train_df.study_id.nunique(), len(td.train_df), td.val_df.study_id.nunique(), len(td.val_df), len(validate(td)))
        == (3159, 6316, 786, 1571, 15774),
        "Wrong development inventory",
    )
    td.extras.update(protocol=p, dimensions={k: (v["width"], v["height"]) for k, v in entries.items()}, root=root, paths=paths)
    return td
