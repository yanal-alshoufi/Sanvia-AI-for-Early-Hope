"""Replay immutable Stage 1 and Stage 2 evidence without creating new splits."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
import torchvision
import yaml

from sanvia.clean_stage1.protocol import development_files, load_target, protocol_record, source_digest
from sanvia.models.backbone_factory import get_backbone_spec
from sanvia.stage2.adapters import adapter_for
from sanvia.stage2.archived_audit import reviewed_directory, reviewed_inputs
from sanvia.stage2.pipeline import configuration
from sanvia.stage2.references import PIN, PIN_CODE, check_archive, clean_snapshot, validate_predictions
from sanvia.stage2.source_pairs import load_votes
from sanvia.stage2.source_scan import verify_source
from sanvia.stage2.stage1_artifacts import require
from sanvia.stage2.target import target_protocol
from sanvia.utils.config import config_hash
from sanvia.utils.io import load_json, sha256_file

from .cache import LocalSource
from .config import NAMES, ROOT

BASE_CODE = "4e20c5642a95c06856469bece88deb90a93bf3caace1029ee47c10913d4ca4ef"
OLD_CODE = "9dc973cbbdb33f56d749c6543b89fb96263e0371e11caa2c14f579cb37b00922"
RELEASE = "9ec698db7671c845575a5a55745e1aeb2b4f38901b808efac81ebd4a31420044"
SCOPES = "aaae508ac99589129751d78330d7833519983733845134ebcb92ee79254f0eb0"
HISTORICAL = "9b3ed870bd40109d511114408da33814bc5600bf"


def discover(drive):
    output = drive / "SANVIA_Stage2_Outputs"
    choices = []
    for p in (drive / "SANVIA_Stage1_Clean_Expanded").glob("*/protocol.json"):
        if load_json(p).get("commit") != PIN or not (p.parent / "selection.json").exists():
            continue
        selection = sha256_file(p.parent / "selection.json")
        for pin in output.glob("CMMD_Audit_*/SANVIA_ACCEPTED_AUDIT_*.json"):
            if config_hash(dict(selection=selection, evidence=sha256_file(pin)), 64) == RELEASE:
                choices.append((p.parent, selection, pin))
    require(len(choices) == 1, "Expected one pinned Stage 1 selection and CMMD acceptance record in MyDrive")
    return choices[0]


def checked_sources(output, pin, td, full):
    prior = load_json(pin)
    digest = sha256_file(pin)
    cfg = configuration(ROOT, dict(reviewed_inputs(output, digest), output=str(output), accepted_target=prior["target_id"]))
    registry = yaml.safe_load((ROOT / "configs/stage2/tasks.yaml").read_text())
    folder = reviewed_directory(cfg, td, registry)
    load_votes(cfg)

    def scope(code):
        policy = config_hash(
            dict(
                code=code,
                registry=registry,
                sources=cfg["sources"],
                order=cfg["enabled_sources"],
                seed=cfg["split_seed"],
                fraction=cfg["validation_fraction"],
                target=td.dataset_manifest_hash,
                accepted_target=prior["target_id"],
                source_review_id=cfg["source_review_id"],
            ),
            64,
        )
        return config_hash(dict(policy=policy, prior=prior["audit_id"], record=digest), 64)

    require(
        config_hash(dict(verified=scope(OLD_CODE), current=scope(BASE_CODE)), 64) == SCOPES, "Archived source policy mismatch"
    )
    require(not load_json(folder / "critical_issues.json"), "Unresolved source audit")
    records = {}
    for n, count in zip(NAMES, (3103, 5202, 410)):
        data = load_json(folder / n / "dataset_manifest.json")
        fp = data.pop("fingerprint")
        require(fp == config_hash(data, 64) and not load_json(folder / n / "critical_issues.json"), "Source manifest changed")
        data["fingerprint"] = fp
        adapter = adapter_for(n, cfg["sources"][n])
        require(
            len(data["file_inventory"]) == count
            and data["annotation_hashes"] == [sha256_file(adapter.annotation_path(a)) for a in adapter.annotations],
            "Annotation or inventory mismatch",
        )
        groups = {}
        for split in ("train", "validation"):
            rows = [r for r in data["samples"] if r["eligible"] and r["split"] == split]
            require(
                len(rows) == prior["source_counts"][n][split] and len(rows) == len({r["sample_id"] for r in rows}),
                "Source eligibility changed",
            )
            for row in rows:
                require(
                    row["official_split"] != "test" and groups.setdefault(row["patient_id"], split) == split, "Patient leakage"
                )
                for k in filter(None, row["views"]):
                    v = data["images"][k]
                    require(
                        v["final_split"] == split
                        and v["patient_id"] == row["patient_id"]
                        and v["study_id"] == row["study_id"]
                        and v["image_type"] == "full"
                        and v["official_split"] != "test",
                        "Projection mismatch",
                    )
        if full:
            adapter.source_name, adapter.workers = n, 3
            adapter.discover()
            require(config_hash(sorted(adapter.files), 64) == data["discovery_hash"], "New or missing source files")
            verify_source(n, adapter.root, data["file_inventory"], 3)
        records[n] = data
    return cfg, records, scope(source_digest(ROOT))


@dataclass
class Evidence:
    snapshot: object
    archive: Path
    references: dict
    records: dict
    train: dict
    val: dict
    audit: str
    code: str
    commit: str

    def summary(self):
        td = self.snapshot.data
        return dict(
            training=len(td.train_df),
            validation=len(td.val_df),
            manifest=td.dataset_manifest_hash,
            split=td.split_id,
            sources={
                n: dict(train=len(self.train[n]), validation=len(self.val[n]), fingerprint=self.records[n]["fingerprint"])
                for n in NAMES
            },
        )

    def baseline(self, name):
        r = self.references[name]
        path = self.archive / name / "42" / "predictions.csv"
        require(sha256_file(path) == r["predictions_sha256"], "A0 predictions changed")
        validate_predictions(self.snapshot.data, path, r["validation"])
        candidates = [path.with_name("best.pt"), Path("/content/sanvia_clean_work") / self.archive.name / name / "42" / "best.pt"]
        weights = any(p.is_file() and sha256_file(p) == r["best_local_sha256"] for p in candidates)
        return path, dict(
            best_epoch=r["best_epoch"],
            gap=r["train_val_f1_gap"],
            eval_gap=None,
            seconds=r["training_time_s"],
            predictions=True,
            weights=weights,
            deployable=False,
        )


def load(drive, commit, full=False, rebuild=False, metadata_only=False):
    archive, selection, pin = discover(drive)
    output = drive / "SANVIA_Stage2_Outputs"
    code = source_digest(ROOT)
    target = load_target(ROOT, output, pin, code, commit)
    snapshot = clean_snapshot(target)
    td = snapshot.data
    jobs = development_files(td)
    require(
        (td.train_df.study_id.nunique(), len(td.train_df), td.val_df.study_id.nunique(), len(td.val_df), len(jobs))
        == (3159, 6316, 786, 1571, 15774),
        "Unexpected reviewed development counts",
    )
    cfg, records, audit = checked_sources(output, pin, td, full)
    old = load_json(archive / "protocol.json")
    expected = protocol_record(target, snapshot.config, PIN_CODE, PIN)
    require(
        config_hash(old, 64) == archive.name == load_json(archive / "selection.json")["protocol"]
        and dict(expected, torch=old["torch"], torchvision=old["torchvision"]) == old,
        "Target protocol mismatch",
    )
    if rebuild or (metadata_only and old != expected):
        refs = {}
        if rebuild:
            print("Archive metadata verified. Historical predictions excluded. Use a fresh matched A0.")
        else:
            print("A0 predictions NOT verified. Archive requires", old["torch"], old["torchvision"])
    else:
        require(
            old == expected,
            f"Matching A0 requires torch {old['torch']} / torchvision {old['torchvision']}. Current {torch.__version__} / {torchvision.__version__}.",
        )
        refs = check_archive(target, snapshot, archive, selection)

    def datasets(split):
        d = snapshot.config["data"]
        return {
            n: LocalSource(records[n], Path(cfg["sources"][n]["root"]), split, 384, d["preprocessing"], d["augmentation"], None)
            for n in NAMES
        }

    return Evidence(snapshot, archive, refs, records, datasets("train"), datasets("validation"), audit, code, commit)


def frame(path, td):
    df = pd.read_csv(path, dtype={"sample_id": str, "study_id": str}, float_precision="round_trip", keep_default_na=False)
    if "patient_id" in td.val_df:
        mapping = td.val_df.set_index("sample_id").patient_id
        if mapping.notna().all() and (mapping != "").all():
            require(not set(mapping) & set(td.train_df.patient_id), "Target patient overlap")
            df["patient_id"] = df.sample_id.map(mapping)
    return df


def historical(folder, digest, ev, name, strategy):
    """Accept a pinned, completed historical Stage 2 target only for paired analysis."""
    marker = folder / "target_complete.json"
    require(sha256_file(marker) == digest, "Expected independently recorded historical receipt SHA256")
    receipt = load_json(marker)
    path = folder / "target_summary.json"
    require(sha256_file(path) == receipt["summary_sha256"], "Historical summary changed")
    row = load_json(path)
    i = receipt["identity"]
    td = ev.snapshot.data
    spec = get_backbone_spec(ev.snapshot.config, name)
    require(
        i == row["identity"]
        and i["commit"] == HISTORICAL
        and i["code"] == BASE_CODE
        and i["mode"] == "full"
        and i["backbone"] == name
        and i["strategy"] == strategy
        and i["seed"] == 42
        and i["target_manifest"] == td.dataset_manifest_hash
        and i["target_split"] == td.split_id
        and i["sources"] == {n: r["fingerprint"] for n, r in ev.records.items()}
        and i["imagenet"] == ev.references[name]["identity"]["initialization"]
        and row["protocol"] == target_protocol(ev.snapshot.config, spec, td, 42, BASE_CODE),
        "Incompatible historical protocol",
    )
    source = folder.parent / "source"
    meta = load_json(source / "source_adapted_backbone_metadata.json")
    exposure = load_json(source / "actual_budget.json")
    require(
        meta["identity"] == i
        and meta["sha256"] == row["initial_sha256"]
        and meta["selected_by"] == "stage_end"
        and load_json(source / "completed.json") == dict(identity=i, backbone_sha256=meta["sha256"])
        and {n: r["updates"] for n, r in exposure.items()} == dict(zip(NAMES, [104, 80, 32]))
        and all(r["samples"] == r["updates"] * 16 for r in exposure.values()),
        "Unverified historical source budget",
    )
    pred = folder / "validation_predictions.csv"
    hist = folder / "training_history.csv"
    require(
        sha256_file(pred) == row["predictions_sha256"] and sha256_file(hist) == row["history_sha256"], "Historical files changed"
    )
    history = pd.read_csv(hist)
    require(history.loc[history.val_macro_f1_mean.idxmax(), "epoch"] == row["best_epoch"], "Historical best epoch mismatch")
    validate_predictions(td, pred, row["validation"])
    return frame(pred, td)
