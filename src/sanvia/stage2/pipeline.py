"""One local, content-identified benchmark shared by the CLI and notebook."""

from __future__ import annotations

import gc
import logging
import platform
import shutil
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import yaml
from filelock import FileLock

from sanvia.mlops.git_metadata import get_git_metadata
from sanvia.models.backbone_factory import get_backbone_spec, weights_metadata
from sanvia.stage2.adapters import ADAPTERS, adapter_for
from sanvia.stage2.archived_audit import reviewed_directory
from sanvia.stage2.audit import audit_sources
from sanvia.stage2.comparison import compare, handoff
from sanvia.stage2.portable import handoff_classifiers, verify_target
from sanvia.stage2.preprocessing import SourceIntegrityError, pixels, preprocess
from sanvia.stage2.publication import CompletedStore
from sanvia.stage2.raster import Raster
from sanvia.stage2.references import ARMS, BACKBONES, check_archive, clean_snapshot, reference_row, validate_predictions
from sanvia.stage2.source_pairs import load_votes
from sanvia.stage2.source_scan import LOG as SCAN_LOG
from sanvia.stage2.source_scan import check_workers, verify_source
from sanvia.stage2.source_training import train_source
from sanvia.stage2.stage1_artifacts import require
from sanvia.stage2.target import train_target
from sanvia.stage2.target_integrity import check_output, review_target
from sanvia.stage2.tracking import register_handoff, stage_dvc, tracked
from sanvia.utils.config import config_hash, deep_update
from sanvia.utils.io import load_json, save_json, sha256_file

PRIMARY = ("CBIS-DDSM", "CMMD", "INbreast")
LOG = logging.getLogger(__name__)


def configuration(repo: Path, overrides: dict | None = None) -> dict:
    base = yaml.safe_load((repo / "configs/stage2/default.yaml").read_text())
    for name, source in (overrides or {}).get("sources", {}).items():
        if "annotations" in source and "layout" not in source and name in base["sources"]:
            # Preserve original private DICOM override files.
            base["sources"][name].update(layout="dicom")
    cfg = deep_update(base, overrides or {})
    cfg["mode"] = cfg["mode"].lower()
    check_workers(cfg["source_workers"])
    verification = cfg.get("source_verification", "full")
    require(verification in ("full", "on_access"), "Unknown source verification mode")
    if verification == "on_access":
        require(
            cfg["mode"] in ("pilot", "full")
            and cfg["mode"] == cfg["training_scope"]
            and cfg["accepted_audit"]
            and cfg["scope_audit"] == cfg["accepted_audit"]
            and cfg.get("reviewed_source_sha256")
            and cfg.get("source_review_id")
            and cfg.get("verified_source_code")
            and cfg.get("verified_source_audit")
            and cfg["clean_archive"]
            and cfg["accepted_target"]
            and not cfg["preview_images"],
            "On-access verification requires a pinned, fully audited source release and matching training scope",
        )
    require(cfg["mode"] != "smoke" or cfg.get("synthetic"), "Use smoke-test for synthetic smoke mode")
    require(cfg["seeds"] == [42] and type(cfg["seeds"][0]) is int, "Training seed must be 42")
    require(cfg["backbones"] == list(BACKBONES) and not cfg["pair_override"], "Fixed three-backbone design required")
    if cfg["mode"] in {"full", "pilot"} or cfg.get("clean_archive"):
        require(
            cfg["strategies"] == list(ARMS[1:])
            and cfg["enabled_sources"] == list(PRIMARY)
            and not cfg["reduced_sources"]
            and cfg["selection"]["bootstrap_iterations"] >= 2000,
            "Invalid clean transfer matrix or bootstrap budget",
        )
    if cfg["mode"] == "smoke":
        cfg["source_training"]["quotas"] = {}
    if cfg["mode"] == "pilot":
        cfg["source_training"].update(warmup_updates=1, train_updates=2, quotas={}, eval_every=3, checkpoint_every=1)
    require(
        cfg["mode"] in {"audit", "smoke", "pilot", "full"} and (cfg["mode"] == "smoke" or cfg["pretrained"] is True),
        "Real experiments require ImageNet initialization",
    )
    names = cfg["enabled_sources"]
    require(bool(names) and len(set(names)) == len(names) and set(names) <= set(ADAPTERS), "Invalid enabled sources")
    require(
        set(PRIMARY) <= set(names) or (cfg["reduced_sources"] and cfg["name"] != "primary"),
        "Missing primary sources require a separately named reduced-source experiment",
    )
    require(
        cfg["strategies"]
        and set(cfg["strategies"]) <= {"multi-dataset", "sequential"}
        and len(set(cfg["strategies"])) == len(cfg["strategies"]),
        "Invalid strategies",
    )
    require(
        cfg["seeds"] and len(set(cfg["seeds"])) == len(cfg["seeds"]) and all(type(n) is int and n >= 0 for n in cfg["seeds"]),
        "Invalid seeds",
    )
    require(not cfg["pair_override"] or cfg["name"] != "primary", "Backbone overrides require a named controlled experiment")
    require(not cfg.get("synthetic") or cfg["mode"] == "smoke", "Synthetic fixtures require smoke mode")
    require(0 < cfg["validation_fraction"] < 1, "Invalid source validation fraction")
    t = cfg["source_training"]
    require(t["transfer_checkpoint"] == "stage_end", "Source transfer requires the completed stage")
    if cfg["mode"] == "full":
        require(
            t["quotas"] == {"CBIS-DDSM": 96, "CMMD": 72, "INbreast": 24}
            and t["warmup_updates"] == 8
            and t["batch_size"] == 8
            and t["accumulation"] == 2
            and t["eval_every"] == 16
            and t["checkpoint_every"] == 8
            and t["train_updates"] is None
            and not t["batch_by_backbone"]
            and not t["amp"],
            "FULL requires 104/80/32 source updates with FP32 batch 8 x 2",
        )
    require(type(t["checkpoint_every"]) is int and 1 <= t["checkpoint_every"] <= 8, "Source checkpoint interval must be 1 to 8")
    require(
        all(type(t[k]) is int and t[k] > 0 for k in ("batch_size", "accumulation", "eval_every"))
        and type(t["warmup_updates"]) is int
        and t["warmup_updates"] >= 0
        and all(type(q) is int and q > 0 for q in (t["quotas"].get(s, t["train_updates"]) for s in names))
        and t["workers"] >= 0
        and t["l2sp"] >= 0
        and 0 <= t["replay_fraction"] <= 1,
        "Invalid source training budget",
    )
    require(not t["replay_fraction"] or cfg["strategies"] == ["sequential"], "Replay requires a separate sequential experiment")
    require(
        isinstance(cfg["name"], str) and cfg["name"] and Path(cfg["name"]).name == cfg["name"] and cfg["name"] not in {".", ".."},
        "Invalid experiment name",
    )
    require(
        cfg["selection"]["min_gain"] >= 0
        and all(
            cfg["selection"][k] >= 0
            for k in (
                "max_task_regression",
                "max_qwk_regression",
                "max_minority_recall_regression",
                "max_overfit_gap",
                "bootstrap_iterations",
            )
        ),
        "Invalid preregistered selection thresholds",
    )
    require(cfg["probe_epochs"] > 0, "Linear-probe duration must be positive")
    return cfg


class Benchmark:
    def __init__(self, repo: Path, cfg: dict, device=None):
        self.repo = repo.resolve()
        self.cfg = cfg = configuration(self.repo, cfg)
        output = Path(cfg["output"]).resolve()
        self.mode = cfg["mode"]
        self.git = get_git_metadata(self.repo)
        self.git.pop("remote", None)
        self.code = config_hash(
            {str(p.relative_to(self.repo)): sha256_file(p) for p in sorted((self.repo / "src/sanvia").rglob("*.py"))}, 64
        )
        self.target = None
        if not cfg.get("synthetic"):
            check_output(cfg)
        self.references = {}
        self.inputs = None
        self.compute = {}
        self.archive = Path(cfg["clean_archive"]).resolve() if cfg.get("clean_archive") else None
        work = Path(cfg["work_root"]).resolve() if cfg.get("work_root") else output
        if not cfg.get("synthetic"):
            check_output(dict(cfg, output=str(work)))
            if self.archive:
                for root in [output, work, *([Path(cfg["cache"]).resolve()] if cfg.get("cache") else [])]:
                    require(not root.is_relative_to(self.archive), "Output inside archived results")
        self.base = work / self.mode
        self.base.mkdir(parents=True, exist_ok=True)
        self.lock = FileLock(output / ".stage2-writer.lock", timeout=0)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() and not cfg.get("synthetic") else "cpu"))
        if self.mode == "audit":
            self.device = torch.device("cpu")
        require(
            self.device.type != "cuda" or torch.cuda.is_available(),
            "No CUDA device available. Use a GPU runtime or AUDIT on CPU.",
        )
        self.verified_stage1 = {}
        self.development = {} if self.mode == "audit" else None
        if cfg.get("synthetic"):
            from sanvia.stage2.synthetic import smoke_inputs

            with self.lock:
                self.snapshot = smoke_inputs(self.base / "synthetic-fixture", self.repo, cfg)
        else:
            self.target = review_target(self.repo, cfg, self.code, self.git["commit"])
            self.snapshot = self.target.snapshot
            if self.archive:
                require(cfg["accepted_target"] and "scan_id" in self.target.review, "Accepted V2 label review is required")
                self.snapshot = clean_snapshot(self.target)
                self.references = check_archive(self.target, self.snapshot, self.archive, cfg["selection_sha256"])
            self.verified_stage1 = self.target.historical
            self.development = self.target.development
        self.registry = yaml.safe_load((self.repo / "configs/stage2/tasks.yaml").read_text())
        self.environment = dict(
            python=platform.python_version(),
            packages={
                n: version(n)
                for n in (
                    "sanvia",
                    "torch",
                    "torchvision",
                    "numpy",
                    "pandas",
                    "scikit-learn",
                    "pydicom",
                    "openpyxl",
                    "xlrd",
                    "Pillow",
                    "mlflow",
                    "dvc",
                )
            },
            device=str(self.device),
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None,
        )
        self.key = config_hash(
            dict(
                config=cfg,
                registry=self.registry,
                helpers={p.name: sha256_file(p) for p in (self.repo / "scripts").glob("clean_stage1_*.py")},
                code=self.code,
                stage1=self.snapshot.report,
                version=self.environment,
                git=self.git["commit"],
                dataset=self.snapshot.data.dataset_manifest_hash,
                target=self.snapshot.config,
            ),
            24,
        )
        self.out = self.base / cfg["name"] / self.key
        self.out.mkdir(parents=True, exist_ok=True)
        if cfg["cache"]:
            Path(cfg["cache"]).mkdir(parents=True, exist_ok=True)
        self.store = None
        if cfg.get("private_backup"):
            require(
                cfg["private_backup"] is True
                and cfg.get("work_root")
                and not work.is_relative_to(output)
                and self.mode in ("pilot", "full", "smoke"),
                "Private recovery requires separate roots and training mode",
            )
            self.store = CompletedStore(output / "clean_verified" / self.mode / self.key, self.out)
        self.storage = {
            str(path): shutil.disk_usage(path).free for path in [self.out, *([Path(cfg["cache"])] if cfg["cache"] else [])]
        }
        for path, free in self.storage.items():
            require(
                free >= cfg.get("minimum_free_gib", 0) * 2**30,
                f"Insufficient free space in {path}: {free / 2**30:.2f} GiB available",
            )

        # CPU audit and GPU training share assignments regardless of runtime or arm.
        policy = dict(
            code=self.code,
            registry=self.registry,
            sources=cfg["sources"],
            order=cfg["enabled_sources"],
            seed=cfg["split_seed"],
            fraction=cfg["validation_fraction"],
            target=self.snapshot.data.dataset_manifest_hash,
            accepted_target=cfg.get("accepted_target"),
            source_review_id=cfg.get("source_review_id"),
        )
        self.audit_dir = self.out / "audit" if cfg.get("synthetic") else output / "audits" / config_hash(policy, 24)
        self.policy_key = config_hash(policy, 64)
        self.source_verification = cfg.get("source_verification", "full")
        if self.source_verification == "on_access":
            # Only the implementation revision may differ from the completed full inventory check.
            self.verified_policy_key = config_hash(dict(policy, code=cfg["verified_source_code"]), 64)
        if cfg.get("reviewed_source_sha256"):
            require(
                self.references and not cfg.get("preview_images"), "Read-only replay requires the clean target without previews"
            )
            self.audit_dir = reviewed_directory(cfg, self.snapshot.data, self.registry)
        self.audit_id = None
        self.data = None

    def provenance(self):
        return dict(
            config=self.cfg,
            historical_stage1_runs=self.snapshot.baselines,
            target_review=self.target.review if self.target else None,
            target_verification=(
                "pinned evidence + retained SHA-256 at use"
                if self.cfg.get("accepted_target") or self.cfg.get("target_scan_id")
                else "development scan"
            )
            if self.target
            else None,
            target_directory=self.target.directory if self.target else None,
            verified_stage1=self.verified_stage1,
            source_verification=self.source_verification,
            audit_directory=self.audit_dir,
            audit_id=self.audit_id,
            target_configuration=self.snapshot.config,
            selected=self.snapshot.selected,
            git=self.git,
            code=self.code,
            environment=self.environment,
            free_bytes_at_start=self.storage,
            stage1_commit=self.snapshot.report["git"].get("commit"),
            target_dataset=self.snapshot.data.dataset_id,
            target_split=self.snapshot.data.split_id,
            target_manifest=self.snapshot.data.dataset_manifest_hash,
            experiment=self.key,
            mode=self.mode,
            sources={
                s: dict(version=d["version"], fingerprint=d["fingerprint"], split_id=d["split_id"])
                for s, d in (self.data or {}).items()
            },
            official_test_used=False,
        )

    @contextmanager
    def _source_guard(self):
        """Keep a failed integrity check blocking local resume until a full recheck passes."""
        if self.source_verification != "on_access":
            yield
            return
        marker = self.out / "source_recheck.json"
        self.force_inventory = marker.exists() and load_json(marker)["required"]
        if self.force_inventory:
            self.data = self.audit_id = None
            SCAN_LOG.warning("Previous source mismatch. Rechecking the complete inventory before resume.")
        try:
            yield
        except SourceIntegrityError:
            save_json(dict(required=True), marker)
            raise

    def _prepare(self):
        load_votes(self.cfg)  # Recheck the pinned private artifact on accepted replay as well.
        if self.target:
            SCAN_LOG.info("Checking reviewed VinDr evidence before source access")
            self.target.verify(self.cfg.get("accepted_target"))
        if self.data is not None:
            for name, record in self.data.items():
                adapter = adapter_for(name, self.cfg["sources"][name])
                require(
                    record["annotation_hashes"] == [sha256_file(adapter.annotation_path(e)) for e in adapter.annotations],
                    "Source annotations changed during this session. Restart and audit a new version.",
                )
            return self.data
        if not self.cfg.get("synthetic") and "CBIS-DDSM" in self.cfg["enabled_sources"]:
            entries = self.cfg["sources"]["CBIS-DDSM"]["annotations"]
            require(
                {entry["official_split"] for entry in entries if "official_split" in entry} == {"train", "test"},
                "Configure the official CBIS training and test case descriptions before auditing",
            )
        marker = self.audit_dir / "accepted.json"
        if self.cfg.get("reviewed_source_sha256"):
            require(
                self.audit_dir == reviewed_directory(self.cfg, self.snapshot.data, self.registry) and marker.is_file(),
                "Archived source evidence changed",
            )
        if marker.exists():
            accepted = load_json(marker)
            if self.source_verification == "on_access":
                prior = config_hash(dict(directory=self.audit_dir.name, manifest=accepted), 64)
                record = self.cfg["reviewed_source_sha256"]
                require(
                    self.cfg["verified_source_audit"]
                    == config_hash(dict(policy=self.verified_policy_key, prior=prior, record=record), 64)
                    and self.cfg["accepted_audit"] == config_hash(dict(policy=self.policy_key, prior=prior, record=record), 64),
                    "Source policy or review changed. Run a full source audit before training.",
                )
                if not self.force_inventory:
                    SCAN_LOG.info("Pinned source manifests | no live inventory scan | SHA-256 at image use")
            data = {}
            for index, s in enumerate(self.cfg["enabled_sources"], 1):
                SCAN_LOG.info("[%d/%d] %s | verifying saved audit", index, len(self.cfg["enabled_sources"]), s)
                folder = self.audit_dir / s
                require(
                    not load_json(self.audit_dir / "critical_issues.json") and not load_json(folder / "critical_issues.json"),
                    "Critical audit issues are unresolved",
                )
                record = load_json(folder / "dataset_manifest.json")
                fingerprint = record.pop("fingerprint")
                require(
                    config_hash(record, 64) == fingerprint == accepted[s],
                    "Prepared manifest changed. Restore the audited snapshot.",
                )
                record["fingerprint"] = fingerprint
                adapter = adapter_for(s, self.cfg["sources"][s])
                require(
                    record["annotation_hashes"] == [sha256_file(adapter.annotation_path(e)) for e in adapter.annotations],
                    "Source annotations changed. Configure a new source version and audit.",
                )
                if self.source_verification == "on_access" and not self.force_inventory:
                    require(isinstance(adapter, Raster) and adapter.directory.is_dir(), f"{s} reviewed image folder unavailable")
                    data[s] = record
                    continue
                if isinstance(adapter, Raster):
                    adapter.source_name, adapter.workers = s, self.cfg["source_workers"]
                    adapter.discover()
                    require(
                        config_hash(sorted(adapter.files), 64) == record["discovery_hash"],
                        f"{s} file list changed. Bump its version and audit.",
                    )
                verify_source(s, adapter.root, record["file_inventory"], self.cfg["source_workers"])
                data[s] = record
            self.data = data
        else:
            require(self.mode in {"audit", "smoke"}, "A new source snapshot requires mode AUDIT. Run audit on CPU first.")
            self.data = audit_sources(
                self.cfg,
                self.registry,
                self.audit_dir,
                self.snapshot.png_hashes,
                self.development,
                reviewed_groups=self.target.reviewed_groups(self.cfg["accepted_target"]) if self.target else None,
            )
            save_json({s: d["fingerprint"] for s, d in self.data.items()}, marker)
        if self.source_verification == "on_access" and self.force_inventory:
            save_json(dict(required=False, full_recheck_passed=True), self.out / "source_recheck.json")
        SCAN_LOG.info("Source checks passed | verification=%s", self.source_verification)
        self.audit_id = config_hash(dict(directory=self.audit_dir.name, manifest=load_json(marker)), 64)
        if self.cfg.get("reviewed_source_sha256"):
            self.audit_id = config_hash(
                dict(policy=self.policy_key, prior=self.audit_id, record=self.cfg["reviewed_source_sha256"]), 64
            )
        save_json(dict(audit_id=self.audit_id, budget=self.budget_review()), self.out / "review.json")
        save_json(self.provenance(), self.out / "reproducibility_report.json")
        if self.cfg["dvc"] and not (self.out / "dvc_status.json").exists():
            stage_dvc(self.repo, self.out, {"stage2_manifest_hashes.json": marker})
        if self.cfg.get("preview_images"):
            for name, d in self.data.items():
                dest = self.audit_dir / name / "preprocessing.png"
                if dest.is_file():
                    continue
                s = next(s for s in d["samples"] if s["split"] == "train" and s["eligible"])
                info = d["images"][next(v for v in s["views"] if v)]
                path = Path(self.cfg["sources"][name]["root"]) / info["image_path"]
                size = get_backbone_spec(self.snapshot.config, self.snapshot.selected[0]).input_size
                fig, axes = plt.subplots(1, 2)
                axes[0].imshow(pixels(path)[0], cmap="gray")
                axes[0].set_title("Decoded projection")
                axes[1].imshow(
                    preprocess(path, info["sha256"], size, self.snapshot.config["data"]["preprocessing"])[0], cmap="gray"
                )
                axes[1].set_title("Letterboxed")
                for ax in axes:
                    ax.axis("off")
                fig.tight_layout()
                fig.savefig(dest)
                plt.close(fig)
        return self.data

    def budget_review(self):
        rows = []
        for name in self.snapshot.selected:
            t = self.settings(name)
            batch = t["batch_size"] * t["accumulation"]
            for source, dataset in self.data.items():
                n = sum(s["eligible"] and s["split"] == "train" for s in dataset["samples"])
                updates = t["quotas"].get(source, t["train_updates"])
                rows.append(
                    dict(
                        backbone=name,
                        source=source,
                        available=n,
                        warmup_updates=t["warmup_updates"],
                        trainable_updates=updates,
                        total_updates=t["warmup_updates"] + updates,
                        transfer_checkpoint=t["transfer_checkpoint"],
                        effective_batch=batch,
                        warmup_passes=t["warmup_updates"] * batch / n,
                        trainable_passes=updates * batch / n,
                        updates_per_pass=(n + batch - 1) // batch,
                    )
                )
        return rows

    def plan(self):
        return [
            dict(
                experiment=f"EXP-{self.snapshot.selected.index(b) * 3 + ARMS.index(s) + 1:02d}",
                target_action="import" if s == "imagenet" and self.references else "fit",
                backbone=b,
                seed=k,
                strategy=s,
                mode=self.mode,
                source_order=self.cfg["enabled_sources"],
                training=self.settings(b),
            )
            for b in self.snapshot.selected
            for k in self.cfg["seeds"]
            for s in ["imagenet", *self.cfg["strategies"]]
        ]

    def settings(self, name):
        settings = dict(self.cfg["source_training"])
        settings["batch_size"] = settings["batch_by_backbone"].get(name, settings["batch_size"])
        require(settings["batch_size"] > 0, "Invalid backbone batch size")
        return settings

    def identity(self, b, seed, strategy):
        spec = get_backbone_spec(self.snapshot.config, b)
        return dict(
            benchmark=self.key,
            imagenet=self.references[b]["identity"]["initialization"] if self.references else None,
            mode=self.mode,
            backbone=b,
            seed=seed,
            strategy=strategy,
            code=self.code,
            commit=self.git["commit"],
            source_order=self.cfg["enabled_sources"],
            sources={s: d["fingerprint"] for s, d in self.data.items()},
            target_split=self.snapshot.data.split_id,
            target_manifest=self.snapshot.data.dataset_manifest_hash,
            target_id=self.cfg.get("accepted_target"),
            weights_identifier=weights_metadata(spec)["weights_identifier"] if self.cfg["pretrained"] else "smoke_random",
        )

    def _experiments(self, action, resume):
        rows = []
        for row in self.plan():
            name, seed, arm = row["backbone"], row["seed"], row["strategy"]
            spec = get_backbone_spec(self.snapshot.config, name)
            out = self.out / name / str(seed) / arm
            identity = self.identity(name, seed, arm)
            if arm == "imagenet" and self.references:
                if not action.startswith("train-"):
                    rows.append(reference_row(self.archive, self.references[name], self.snapshot, identity))
                continue
            src = out / "source/source_adapted_backbone.pt"
            do_source = arm != "imagenet" and action in ("run-all", "train-" + arm)
            if self.store and arm != "imagenet" and (do_source or not action.startswith("train-")):
                self.store.restore(src.parent, identity)
            if do_source:
                print(row["experiment"], name, arm, "source", flush=True)
                completed = src.parent / "completed.json"
                if completed.exists():
                    meta = load_json(completed)
                    require(
                        meta["identity"] == identity and meta["backbone_sha256"] == sha256_file(src),
                        "Completed source export mismatch",
                    )
                else:
                    LOG.info("Source training %s/%s/%s", name, seed, arm)
                    with tracked(self.out, src.parent, identity, self.cfg["mlflow"]) as tracker:
                        train_source(
                            spec,
                            self.snapshot,
                            self.data,
                            self.cfg,
                            self.settings(name),
                            arm,
                            seed,
                            src.parent,
                            identity,
                            resume,
                            self.device,
                            tracker,
                        )
                if self.store:
                    self.store.publish(src.parent, identity)
            if action.startswith("train-"):
                continue
            probe = action == "linear-probe"
            folder = out / ("linear_probe" if probe else "target")
            if self.store and not probe and arm != "imagenet":
                self.store.restore(folder, identity)
            summary = folder / "target_summary.json"
            if (folder / "target_complete.json").exists():
                require(summary.is_file(), "Missing summary for a committed target")
            if action in {"run-all", "finetune-vindr", "linear-probe"} and not summary.exists():
                if arm != "imagenet":
                    completion = load_json(src.parent / "completed.json")
                    require(
                        completion["identity"] == identity and completion["backbone_sha256"] == sha256_file(src),
                        "Source initialization identity mismatch",
                    )
                options = {}
                if self.references and self.cfg.get("fast_input"):
                    from sanvia.stage2.acceleration import TransferInputs

                    require(self.cfg["stage_images"], "Stage local PNGs before enabling input acceleration")
                    if self.inputs is None:
                        self.inputs = TransferInputs(self)
                    if self.inputs.enabled:
                        options["loader_factory"] = self.inputs.loaders
                if self.references and self.cfg.get("fast_compute"):
                    from sanvia.stage2.acceleration import helper

                    compute = helper(self.repo, "compute")
                    if name not in self.compute:
                        self.compute[name] = compute.qualify(
                            dict(self.snapshot.config, probe_seed=42), name, self.snapshot.data.age_enabled, self.device, self.out
                        )
                        save_json(self.compute, self.out / "compute_probe.json")
                    if self.compute[name]["optimized"]:
                        options["measured_trainer"] = compute.MeasuredTrainer
                print(row["experiment"], name, arm, "target", flush=True)
                LOG.info("Controlled target training %s/%s/%s", name, seed, arm)
                with tracked(self.out, folder, identity, self.cfg["mlflow"]) as tracker:
                    train_target(
                        spec,
                        self.snapshot,
                        seed,
                        self.cfg["pretrained"],
                        src if arm != "imagenet" else None,
                        folder,
                        identity,
                        resume,
                        self.device,
                        tracker,
                        probe_epochs=self.cfg["probe_epochs"] if probe else 0,
                        **options,
                    )
            marker = folder / "target_complete.json"
            require(
                marker.exists() and load_json(marker) == dict(summary_sha256=sha256_file(summary), identity=identity),
                "Incomplete or changed target summary",
            )
            result = load_json(summary)
            require(
                result["directory"] == str(folder.resolve())
                and result["strategy"] == arm
                and result["backbone"] == name
                and result["seed"] == seed,
                "Mismatched target row",
            )
            verify_target(result, folder)
            if self.references:
                require(
                    result["initial"] == str(src.resolve())
                    and load_json(src.parent / "completed.json")
                    == dict(identity=identity, backbone_sha256=result["initial_sha256"]),
                    "Wrong source lineage",
                )
                validate_predictions(self.snapshot.data, folder / "validation_predictions.csv", result["validation"])
            require(
                result["identity"] == identity and sha256_file(Path(result["initial"])) == result["initial_sha256"],
                "Completed target identity mismatch",
            )
            if arm != "imagenet" and not probe:
                if self.store and action in {"finetune-vindr", "run-all"}:
                    self.store.publish(folder, identity)
                save_json(
                    dict(
                        source_export_sha256=result["initial_sha256"],
                        target_protocol=result["protocol"],
                        target_validation=result["validation"],
                        target_directory="../target",
                    ),
                    src.parent / "target_evaluation.json",
                )
            rows.append(result)
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        return rows

    def execute(self, action: str, resume=True, *, recovered=None):
        with self.lock, self._source_guard():
            if self.references:
                self.target.verify(self.cfg["accepted_target"])
                self.references = check_archive(self.target, self.snapshot, self.archive, self.cfg["selection_sha256"])
                save_json(self.plan(), self.out / "experiment_registry.json")
            if action == "check-baselines":
                require(self.references, "Provide a pinned clean archive")
                save_json(
                    {
                        name: dict(
                            score=r["best_score"],
                            device=r["device"],
                            checkpoint="external recovery required",
                            archive_protocol=r["protocol"],
                            training_seed=42,
                            official_test_used=False,
                        )
                        for name, r in self.references.items()
                    },
                    self.out / "baseline_check.json",
                )
                return self.out / "baseline_check.json"
            if action == "review-target":
                require(self.mode == "audit" and self.target is not None, "Target review requires real AUDIT mode")
                return self.target.directory
            if action not in {"audit", "prepare"}:
                require(self.mode != "audit", "AUDIT does not run training or selection")
                if self.mode in {"pilot", "full"}:
                    require(
                        self.cfg.get("accepted_audit") and (self.audit_dir / "accepted.json").is_file(),
                        "Run AUDIT first and set accepted_audit to the reviewed audit_id from review.json",
                    )
            try:
                self._prepare()
            except (ValueError, OSError) as exc:
                if self.source_verification == "on_access":
                    raise SourceIntegrityError(
                        f"Source verification failed. Restore the reviewed release before retrying. {exc}"
                    ) from exc
                raise
            if action in {"audit", "prepare"}:
                return self.audit_dir
            if self.mode in {"pilot", "full"}:
                require(
                    self.cfg["accepted_audit"] == self.audit_id, "Audit identity changed. Review the new audit before training."
                )
            require(
                action
                in {
                    "run-all",
                    "finetune-vindr",
                    "linear-probe",
                    "evaluate",
                    "compare",
                    "export",
                    "train-sequential",
                    "train-multi-dataset",
                },
                "Unknown benchmark action",
            )
            if action.startswith("train-"):
                require(action[6:] in self.cfg["strategies"], "Requested strategy is disabled")
            if self.mode in {"full", "pilot"} and (
                action.startswith("train-") or action in {"finetune-vindr", "run-all", "linear-probe"}
            ):
                from sanvia.stage2.preflight import preflight

                require(self.device.type == "cuda" and torch.cuda.is_available(), "Select a GPU runtime for PILOT or FULL")
                require(
                    self.references and self.cfg["training_scope"] == self.mode and self.cfg.get("scope_audit") == self.audit_id,
                    "Missing clean references or separate mode-specific approval",
                )
                require(action != "linear-probe", "Linear probes are outside the approved matrix")
                free = torch.cuda.mem_get_info(self.device)[0] / 2**30
                require(
                    free >= self.cfg["minimum_gpu_free_gib"],
                    f"Only {free:.2f} GiB GPU memory free. Release memory or use a larger GPU.",
                )
                preflight(self.repo, self.out, self.code)
                if self.mode == "pilot":
                    require(action in {"run-all", "train-sequential", "train-multi-dataset"}, "PILOT is source-only")
                    if action == "run-all":
                        for arm in self.cfg["strategies"]:
                            self._experiments("train-" + arm, resume)
                        return self.out
            if self.mode in {"full", "pilot"}:
                require(
                    self.references and (self.mode == "full" or action.startswith("train-")),
                    "Clean references required. PILOT is source-only",
                )
            if (
                self.references
                and self.snapshot.data is self.target.snapshot.data
                and self.cfg.get("stage_images")
                and action in {"run-all", "finetune-vindr", "export"}
            ):
                from sanvia.clean_stage1.protocol import cache_images

                require(
                    self.cfg.get("work_root") and not self.base.is_relative_to(Path(self.cfg["output"]).resolve()),
                    "Use a separate local work root for the development cache",
                )
                self.snapshot.data = cache_images(self.target.snapshot.data, self.base / "development", reuse_verified=True)
            try:
                rows = self._experiments(action, resume)
            finally:
                if self.inputs is not None:
                    self.inputs.cache.close()
                    self.inputs = None
            if action in {"evaluate", "compare", "run-all", "export"}:
                if set(self.cfg["strategies"]) != {"sequential", "multi-dataset"}:
                    require(action not in {"compare", "export"}, "A comparison requires both adaptation strategies")
                    return self.out
                result = compare(
                    rows, self.snapshot.selected, self.cfg["seeds"], self.cfg["selection"], self.out / "comparison", self.mode
                )
                if action == "export" or (action == "run-all" and self.mode == "full"):
                    dest = self.out / "stage3_handoff"
                    if self.references:
                        choices = handoff_classifiers(rows, result, self.snapshot, dest, self.device, recovered)
                        from sanvia.stage2.portable import download_bundle

                        path, digest = download_bundle(dest)
                        print("Download package", path.name, "SHA-256", digest)
                        missing = [name for name, c in choices.items() if c["status"] != "VERIFIED"]
                        if missing:
                            raise ValueError(
                                f"Partial handoff. Recover matching best.pt for {missing}. Verified packages retained."
                            )
                        return self.out
                    handoff(rows, result, self.provenance(), dest)
                    if self.cfg["mlflow"]:
                        try:
                            register_handoff(dest, self.out)
                        except Exception as exc:
                            save_json({"error": str(exc)}, dest / "registry_failure.json")
                            raise RuntimeError(f"Handoff saved; local model registration failed: {exc}") from exc
            return self.out
