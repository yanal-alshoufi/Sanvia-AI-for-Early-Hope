"""Resumable clean-target benchmark. Real data are opt-in and never used by the test fixture."""

from __future__ import annotations

import gc
import shutil
from pathlib import Path

import pandas as pd
import torch
from filelock import FileLock

from sanvia.clean_stage1.protocol import (
    NAMES,
    cache_images,
    development_files,
    expand,
    load_target,
    protocol_record,
    source_digest,
)
from sanvia.clean_stage1.selection import SEEDS, compare
from sanvia.clean_stage1.training import clear_resume, train_one
from sanvia.mlops.git_metadata import get_git_metadata
from sanvia.stage2.preflight import preflight
from sanvia.stage2.stage1_artifacts import require
from sanvia.utils.config import config_hash
from sanvia.utils.io import load_json, save_json, sha256_file


def read_completed(folder, key, name, seed):
    marker = load_json(folder / "complete.json")
    require(
        marker["protocol"] == key
        and set(marker["files"]) == {"metrics.json", "history.csv", "predictions.csv", "imagenet_initialization.json"},
        "Mixed or incomplete run",
    )
    for file, digest in marker["files"].items():
        require(sha256_file(folder / file) == digest, "Completed result changed")
    r = load_json(folder / "metrics.json")
    require(
        (r["protocol"], r["backbone"], r["seed"]) == (key, name, seed)
        and r["official_test_used"] is False
        and r["identity"]["initialization"] == load_json(folder / "imagenet_initialization.json"),
        "Mismatched completed result",
    )
    return r


def summarize(root, td, key, names=NAMES):
    records = []
    frames = {}
    for name in names:
        for seed in SEEDS:
            folder = root / name / str(seed)
            r = read_completed(folder, key, name, seed)
            require(
                r["identity"]["split_id"] == td.split_id and r["identity"]["dataset_manifest_hash"] == td.dataset_manifest_hash,
                "Target changed",
            )
            frames[name, seed] = pd.read_csv(
                folder / "predictions.csv", dtype={"sample_id": str, "study_id": str}, keep_default_na=False
            )
            records.append(r)
    report = compare(records, td.val_df, frames, names)
    report.update(
        protocol=key,
        split=td.split_id,
        manifest=td.dataset_manifest_hash,
        official_test_used=False,
        runs=[
            dict(
                model=r["backbone"],
                seed=r["seed"],
                completion_sha256=sha256_file(root / r["backbone"] / str(r["seed"]) / "complete.json"),
            )
            for r in records
        ],
    )
    metrics = []
    for r in records:
        v = r["validation"]
        metrics.append(
            {
                **{
                    k: r[k]
                    for k in (
                        "backbone",
                        "seed",
                        "birads",
                        "density",
                        "best_epoch",
                        "gap",
                        "peak_gpu_mb",
                        "training_time_s",
                        "inference_ms_per_batch",
                        "device",
                    )
                },
                "score": v["selection_score"],
                "birads_qwk": v["birads"]["qwk"],
                "density_qwk": v["density"]["qwk"],
                "birads4_recall": v["birads"]["per_class"]["recall"][3],
                "birads5_recall": v["birads"]["per_class"]["recall"][4],
            }
        )
    pd.DataFrame(metrics).to_csv(root / "runs.csv", index=False)
    pd.DataFrame(report["ranking"]).to_csv(root / "ranking.csv", index=False)
    save_json(report, root / "selection.json")
    return report


class CleanBenchmark:
    """Use a fresh output root, separate from both historical stages."""

    def __init__(self, repo: Path, drive: Path, local: Path):
        self.repo = repo.resolve()
        git = get_git_metadata(self.repo)
        require(git["available"] and not git["dirty"], "Start from the clean expanded checkout")
        stage2 = drive / "SANVIA_Stage2_Outputs"
        pins = list(stage2.glob("CMMD_Audit_*/SANVIA_ACCEPTED_AUDIT_*.json"))
        require(len(pins) == 1, "Expected exactly one private audit record identifying the approved target")
        self.code = source_digest(self.repo)
        self.target = load_target(self.repo, stage2, pins[0], self.code, git["commit"])
        self.cfg = expand(self.target.snapshot.config)
        self.data = self.target.snapshot.data
        development_files(self.data)
        self.record = protocol_record(self.target, self.cfg, self.code, git["commit"])
        self.key = config_hash(self.record, 64)
        self.root = drive / "SANVIA_Stage1_Clean_Expanded" / self.key
        self.local = local.resolve() / self.key
        require(self.root.resolve() == self.root and not self.local.is_relative_to(drive.resolve()), "Unsafe output path")
        self.root.mkdir(parents=True, exist_ok=True)
        self.local.mkdir(parents=True, exist_ok=True)
        self.lock = FileLock(self.root / ".writer.lock", timeout=0)
        self.plan = [(n, s) for s in SEEDS for n in NAMES]
        with self.lock:
            file = self.root / "protocol.json"
            if file.exists():
                require(load_json(file) == self.record, "Stored protocol changed")
            else:
                save_json(self.record, file)
        self.checked = False

    def pending(self):
        waiting = []
        for name, seed in self.plan:
            folder = self.root / name / str(seed)
            if (folder / "complete.json").exists():
                row = read_completed(folder, self.key, name, seed)
                require(
                    row["identity"]["initialization"] == load_json(folder.parent / "imagenet_initialization.json")
                    and row["identity"]["initialization"]["weights"] != "synthetic_random",
                    "ImageNet provenance mismatch",
                )
            else:
                waiting.append((name, seed))
        return waiting

    def verify(self):
        require(
            source_digest(self.repo) == self.code
            and load_json(self.root / "protocol.json") == self.record
            and self.cfg == expand(self.target.snapshot.config)
            and config_hash(self.record, 64) == self.key,
            "Code or settings changed",
        )
        self.target.verify(self.record["target_id"])

    def prepare(self, cache=True, *, reuse_verified=False):
        self.checked = False
        with self.lock:
            self.verify()
            if self.pending():
                require(torch.cuda.is_available(), "Choose a GPU runtime")
                preflight(self.repo, self.root, self.code)
                td = self.target.snapshot.data
                self.data = cache_images(td, self.local / "png", reuse_verified=reuse_verified) if cache else td
            self.checked = True

    def run(self, confirmation, limit=None):
        require(confirmation == "TRAIN CLEAN STAGE 1", "Explicit start required")
        require(self.checked, "Setup missing for this benchmark. Run section 4, then section 5.")
        require(limit is None or (type(limit) is int and limit > 0), "Use a positive run count")
        with self.lock:
            self.verify()
            todo = self.pending()
            for name, seed in self.plan:
                if (name, seed) not in todo:
                    clear_resume(self.root / name / str(seed))
            if todo:
                require(torch.cuda.is_available(), "GPU required")
                torch.set_float32_matmul_precision("highest")
                torch.backends.cudnn.allow_tf32 = False
            for name, seed in todo[:limit]:
                self.verify()
                for path in (self.root, self.local):
                    require(shutil.disk_usage(path).free >= int(1.15 * 2**30), "Less than 1.15 GiB free for checkpoint rotation")
                folder = self.root / name / str(seed)
                print(f"{self.plan.index((name, seed)) + 1}/{len(self.plan)} | {name} | seed {seed}", flush=True)
                train_one(
                    self.cfg,
                    self.data,
                    name,
                    seed,
                    self.key,
                    folder,
                    self.local / name / str(seed),
                    torch.device("cuda"),
                    pretrained=True,
                )
                r = read_completed(folder, self.key, name, seed)
                clear_resume(folder)
                print("Verified", name, seed, "validation score", round(r["best_score"], 5), flush=True)
                gc.collect()
                torch.cuda.empty_cache()
            left = self.pending()
            if left:
                print(len(left), "remaining. No ranking until all runs pass.")
                return None
            return summarize(self.root, self.data, self.key)
