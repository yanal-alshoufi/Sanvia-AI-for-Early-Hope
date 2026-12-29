"""One explicit command. Expensive paths require CPU evidence and a matching GPU probe."""

import platform
import re
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from sanvia.clean_stage1.protocol import source_digest
from sanvia.stage2.stage1_artifacts import require
from sanvia.stage3.config import ROOT, digest
from sanvia.stage3.engine import amp_type
from sanvia.stage3.environment import check
from sanvia.stage3.screening import screen_cache
from sanvia.utils.io import load_json, save_json, to_jsonable
from sanvia.utils.seed import set_global_seed

from . import audit, cohort, images
from .dataset import BreastDataset, policy
from .decision import blocked, compare, contrast, controls, planner, records
from .export import export
from .objective import model_for
from .registry import CPU, MODES, SCREEN, comparable, dependencies, plan
from .synthetic import drill
from .training import benchmark, train


def runtime_precision(c):
    native = torch.cuda.is_bf16_supported(including_emulation=False)
    require(c["precision"] != "bf16" or native, "Native BF16 unavailable")
    return ("bf16" if native else "fp16") if c["precision"] == "auto" else c["precision"]


def authorize(mode, c, start=False, advanced=False, hybrid=False, confirm=False, reason="", alignment="", approved=False):
    require(mode in MODES, "Unknown mode")
    require(start == (mode in ("TRAIN", "SCREEN", "CONFIRM")), "Set START_TRAINING only for a selected training mode")
    if mode in ("TRAIN", "SCREEN", "CONFIRM", "BENCHMARK"):
        require(
            (mode == "BENCHMARK" or (mode == "SCREEN") == c["screen"])
            and (mode == "CONFIRM" or c["seed"] == 42 or mode == "BENCHMARK"),
            "Wrong mode/seed",
        )
        if c["name"] in SCREEN + ("G4", "G5", "S4", "H3", "LR1") or c["aug"] == "AUG3" or c["balance"] in ("G4", "G5"):
            require(advanced and reason.strip(), "Enable advanced experiments and record justification")
        if c["second"]:
            require(hybrid, "Explicit hybrid permission required")
        if c["supervise"]:
            require(approved and re.fullmatch("[a-f0-9]{64}", alignment), "Explicit verified alignment required")
    if mode == "CONFIRM":
        require(confirm and c["seed"] in (123, 2026), "Confirmation gate")


def gate(c, runs, final, reason):
    seed = c["seed"]
    n = c["name"]
    if seed != 42:
        require(
            final and len(final) == 2 and n in final and all((k, 42) in runs for k in final),
            "Lock the reference and candidate first",
        )
        ref, arm = final
        require(
            ref in controls(runs[arm, 42]["c"]) and contrast(runs[arm, 42], runs[ref, 42])["decision"] == "PROMOTE",
            "Unqualified confirmation pair",
        )
        require(
            all(s == 42 or name in final for name, s in runs) and dict(c, seed=42) == runs[n, 42]["c"], "Confirmation changed"
        )
        return
    require(not blocked(c, runs), blocked(c, runs))
    for prev in dependencies(c):
        prior = runs[prev, 42]["c"]
        if c["screen"] == prior["screen"]:
            comparable(c, prior)
    if n in ("G5", "S4"):
        require(reason.strip(), "Explain inadequate recall or patch hypothesis")


def status(c, td):
    return dict(
        inventory=cohort.distribution(td.train_df, "train"),
        weights=cohort.fit(td.train_df, c),
        expected_unpadded_gib=(len(td.train_df) + len(td.val_df)) * 2 * 230 * 384 * 4 / 2**30,
    )


class Workflow:
    def __init__(
        self,
        drive,
        local,
        protocol="primary",
        *,
        private_cache=False,
        approve_cache=False,
        backup=False,
        approve_backup=False,
        rate=None,
        reference=None,
        records_path=None,
        records_sha=None,
        dicoms=None,
        preview=True,
    ):
        require(
            re.fullmatch("[A-Za-z0-9_-]{1,64}", protocol) and (rate is None or np.isfinite(rate) and rate > 0),
            "Invalid protocol or price",
        )
        require(
            (not private_cache or approve_cache) and (not backup or approve_backup), "Private storage needs explicit approval"
        )
        self.local = Path(local).absolute()
        self.drive = Path(drive).absolute()
        self.out = self.drive / "SANVIA_Stage3B_Results"
        require(
            not self.local.resolve().is_relative_to(self.drive.resolve()) and self.out.resolve() == self.out, "Unsafe output path"
        )
        self.local.mkdir(parents=True, exist_ok=True)
        self.cache = self.out / "cache" if private_cache else None
        self.backup = backup
        self.rate = rate
        self.preview = preview
        self.versions = check()
        self.code = source_digest(ROOT)
        self.commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        self.history = audit.historical_runs(self.drive)
        self.td, self.report = cohort.load(self.drive)
        if "stage1" in self.history:
            self.history["retrospective_stage1"] = audit.reference(self.drive, self.td.val_df)
        self.jobs = images.sources(self.td)
        self.dataset = dict(
            manifest=self.td.dataset_manifest_hash, split=self.td.split_id, review=self.td.extras["protocol"]["target_id"]
        )
        self.protocol = digest([protocol, self.dataset, self.code, "stage3b"])
        self.spatial_options = dict(local=reference, records=records_path, records_sha=records_sha, dicoms=dicoms)
        self.runs = records(self.out, self.local, self.protocol)
        save_json(
            dict(
                code=self.code,
                commit=self.commit,
                dataset=self.dataset,
                report=self.report,
                labels=cohort.NAMES,
                official_test_used=False,
            ),
            self.out / "protocol" / self.protocol / "inventory.json",
        )

    def spec(self, c):
        window = None
        if c["pre"] == "PRE2":
            path = self.out / "preprocessing" / self.protocol / "window.json"
            if not path.is_file():
                bounds = images.fit_window(self.jobs)
                save_json(dict(bounds=bounds, checksum=digest([self.dataset, bounds])), path)
            r = load_json(path)
            window = r["bounds"]
            require(r["checksum"] == digest([self.dataset, window]), "Invalid fitted window")
        return images.specification(self.td, c, window)

    def inventory(self, options, advanced=False, aligned=False):
        costs = {}
        measured = []
        for p in (self.out / "benchmarks" / self.protocol).glob("*.json"):
            row = load_json(p)
            measured.append(
                dict(
                    gpu=row["identity"]["gpu"],
                    config=row["identity"]["config"]["name"],
                    hash=row["config_hash"],
                    hours=row["hours"],
                    units=row["units"],
                    rate=row["rate"],
                    physical=row["physical"],
                )
            )
            if row["physical"] == row["identity"]["config"]["physical"]:
                costs[row["config_hash"]] = row
        info = planner(self.runs, options, costs, advanced, aligned)
        info["hardware_quotes"] = measured
        for p in (self.out / "experiments" / self.protocol).glob("*/*"):
            if p.is_dir() and not (p / "complete.json").exists():
                info["failed_or_incomplete"].append(str(p.relative_to(self.out)))
        return info

    def execute(
        self,
        mode,
        name="G0",
        seed=42,
        *,
        options=None,
        start=False,
        advanced=False,
        hybrid=False,
        confirm=False,
        reason="",
        alignment="",
        approved=False,
        orientation=False,
        reviewed=False,
        final=None,
        skip=True,
        resume=True,
        feature_cache=True,
        benchmark_layouts=False,
        historical_predictions=None,
    ):
        opts = options or {}
        c = plan(name, seed, **opts)
        n = c["name"]
        authorize(mode, c, start, advanced, hybrid, confirm, reason, alignment, approved)
        if mode in CPU + ("PREPARE_ALL_CPU",):
            require(not start, "No real fits in CPU preparation")
        if mode == "PREPARE_ALL_CPU":
            require(not torch.cuda.is_available(), "Use a CPU runtime for PREPARE_ALL_CPU")
        if mode in ("CHECK", "PREPARE_ALL_CPU"):
            save_json(self.history, self.out / "reports" / self.protocol / "historical.json")
        if mode == "CHECK":
            return dict(
                protocol=self.protocol,
                commit=self.commit,
                history=self.history,
                distribution=self.report,
                official_test_used=False,
            )
        if mode == "VERIFY_DATA":
            return status(c, self.td)
        if mode == "PLAN":
            return self.inventory(opts, advanced, bool(approved and alignment))
        lock = self.out / "protocol" / self.protocol / "confirmation.json"
        if lock.exists():
            pair = load_json(lock)["pair"]
            require(not final or list(final) == pair, "Different confirmation pair")
            final = pair
            require(not start or mode == "CONFIRM", "Exploratory phase closed")
        if mode == "COMPARE":
            info = compare(self.runs, final)
            if historical_predictions:
                from .evaluation import historical

                info["historical"] = historical(
                    pd.read_csv(historical_predictions, dtype={"sample_id": str, "study_id": str}), self.td.val_df
                )
            info["runs"] = [
                dict(name=n, seed=s, score=r["score"], seconds=r["seconds"], units=r["units"]) for (n, s), r in self.runs.items()
            ]
            info["failed_or_incomplete"] = self.inventory(opts)["failed_or_incomplete"]
            save_json(info, self.out / "comparisons" / self.protocol / "comparison.json")
            return info
        if mode == "RECOVERY_TEST":
            return drill()
        directory = Path("experiments") / self.protocol / n / str(seed)
        archive = self.out / directory
        local = self.local / directory
        prior = self.runs.get((n, seed))
        if prior and start:
            require(
                skip and c == prior["c"] and (not c["supervise"] or prior["identity"]["alignment"] == alignment),
                "Conflicting run. Change protocol.",
            )
            return "SKIPPED"
        if mode == "EXPORT":
            require(prior and c == prior["c"], "Missing compatible run")
            row = self.td.val_df.iloc[0]
            pair = [images.decode(next(j for j in self.jobs if j["key"] == row[v + "_image_id"])) for v in ["cc", "mlo"]]
            return export(
                prior,
                local,
                archive if (archive / "journal.json").exists() else None,
                self.local / "final_model",
                self.td,
                self.spec(c),
                (*pair, row.laterality, [0.0, 1.0]),
            )
        require(c["pre"] != "PRE4" or orientation and reason.strip(), "Verify laterality and orientation before PRE4")
        if c["aug"] == "AUG3":
            require(advanced and reason.strip(), "Document AUG3 justification")
        if start:
            require(reviewed, "Review CPU audits and benchmark first")
            gate(c, self.runs, final, reason)
        if mode == "BENCHMARK" or start:
            if mode == "BENCHMARK" and (n, seed) not in self.runs:
                gate(c, self.runs, final, reason)
            require(torch.cuda.is_available(), "Select a CUDA runtime")
        all_cpu = mode == "PREPARE_ALL_CPU"
        ev = {}

        def imbalance():
            summary = cohort.simulate(self.td.train_df, max(14, c["epochs"]))
            weights = {g: cohort.fit(self.td.train_df, dict(c, balance=g)) for g in ["G1", "G2", "G3"]}
            ev["imbalance"] = dict(weights=weights, first=summary[:2], simulations=len(summary))
            if c["balance"] == "G5":
                ev["imbalance"]["optional"] = cohort.exposure(
                    self.td.train_df, cohort.batches(self.td.train_df, seed, 1, "G5", repeat=c["repeat_fraction"])
                )
            save_json(dict(runs=summary, **ev["imbalance"]), self.out / "imbalance" / self.protocol / "simulation.json")

        if mode == "IMBALANCE_AUDIT":
            imbalance()
            return ev
        if all_cpu:
            print("1/4 • Fit training statistics and verify deterministic images")
            ev["fit"] = cohort.fit(self.td.train_df, c)
        spec = self.spec(c)
        index, stage = images.stage(self.jobs, spec, self.local / "cache", self.cache, c["local"])
        ev["stage"] = stage
        if mode == "PREPROCESS":
            return ev
        key = digest(
            [
                self.protocol,
                stage["cache"],
                stage["checksum"],
                c["aug"],
                c["share"],
                policy(c, self.td.extras["protocol"]["augmentation"]),
            ]
        )
        if all_cpu:
            print("2/4 • Image statistics, spatial evidence and augmentation checks")
            ev["quality"] = images.quality(self.jobs, index)
        boxes = {}
        if all_cpu or mode == "SPATIAL_AUDIT" or c["supervise"]:
            try:
                safe, info, token = audit.spatial(
                    self.td, self.jobs, index, stage["cache"], self.local / "private", **self.spatial_options
                )
                ev["spatial"] = dict(info, review_id=token)
                review_path = self.out / "spatial" / self.protocol / (token + ".json")
                if mode == "SPATIAL_AUDIT" or all_cpu:
                    save_json(info, review_path)
                elif c["supervise"]:
                    require(
                        approved
                        and alignment == token
                        and digest(load_json(review_path)) == token
                        and info["eligible_train"] > 0,
                        "No approved verified training boxes",
                    )
                boxes = safe
            except (OSError, ValueError) as exc:
                if not all_cpu:
                    raise
                ev["spatial"] = dict(blocked=str(exc))
        if mode in ("PREPROCESS_AUDIT", "AUGMENTATION_AUDIT", "SPATIAL_AUDIT", "PREPARE_ALL_CPU"):
            if "quality" not in ev or boxes:
                ev["quality"] = images.quality(self.jobs, index, boxes)
            ev["checks"] = audit.panel(self.jobs, index, spec, c, self.td.extras["protocol"]["augmentation"], boxes, self.preview)
            save_json(ev["quality"], self.out / "data_audit" / self.protocol / (key + ".json"))
            if mode in ("AUGMENTATION_AUDIT", "PREPARE_ALL_CPU"):
                save_json(ev["checks"], self.out / "augmentation" / self.protocol / (key + ".json"))
            if not all_cpu:
                return ev
            print("3/4 • Simulate effective batches")
            imbalance()
            print("4/4 • Paired inputs and synthetic CPU recovery")
        ds = [BreastDataset(self.td, p, index, c, boxes if c["supervise"] else {}, spec) for p in ("train", "validation")]
        cpu_path = self.out / "protocol" / self.protocol / (key + ".json")
        if all_cpu or mode == "DRY_RUN":
            for split, d in zip(("train", "validation"), ds, strict=True):
                sample = d[0]
                require(sample["images"].shape == (2, 3, 384, 384) and torch.isfinite(sample["images"]).all(), "Input mismatch")
                ev[split] = list(sample["images"].shape)
            ev["synthetic"] = drill()
            ev["inventory"] = self.report
            ev["official_test_used"] = False
            required = [
                self.out / "data_audit" / self.protocol / (key + ".json"),
                self.out / "augmentation" / self.protocol / (key + ".json"),
                self.out / "imbalance" / self.protocol / "simulation.json",
            ]
            ev["cpu_ready"] = all(p.is_file() for p in required)
            if ev["cpu_ready"]:
                save_json(dict(key=key, status="PASS"), cpu_path)
            return ev
        require(
            cpu_path.exists() and load_json(cpu_path) == dict(key=key, status="PASS"),
            "Complete PREPARE_ALL_CPU for this image policy",
        )
        device = torch.device("cuda")
        precision = runtime_precision(c)
        set_global_seed(seed)
        start_time = perf_counter()
        m = model_for(c, self.td).to(device)
        require(all(enc.info["pretrained"] for enc in m.encoders), "Missing pretrained initialization")
        if c["channels_last"]:
            m.to(memory_format=torch.channels_last)
        info = dict(
            config=c,
            protocol=self.protocol,
            code=self.code,
            commit=self.commit,
            dataset=self.dataset,
            cache=stage["cache"],
            spec=spec,
            augmentation=policy(c, self.td.extras["protocol"]["augmentation"]),
            mapping=cohort.MAPPING,
            fit=cohort.fit(self.td.train_df, c),
            alignment=alignment if c["supervise"] else None,
            init=[e.info for e in m.encoders],
            gpu=torch.cuda.get_device_name(),
            versions=[*self.versions, platform.python_version(), torch.version.cuda, torch.backends.cudnn.version()],
            dtype=str(amp_type(dict(c, precision=precision), device)),
            official_test_used=False,
        )
        ident = to_jsonable(info)
        bench = self.out / "benchmarks" / self.protocol / (digest(ident) + ".json")
        if start:
            require(
                bench.is_file() and load_json(bench)["identity"] == ident and load_json(bench)["physical"] == c["physical"],
                "Benchmark this exact configuration and batch first",
            )
            if mode == "CONFIRM" and not lock.exists():
                save_json(dict(pair=list(final)), lock)
            for ref in dependencies(c) if seed == 42 else [n]:
                other = self.runs[ref, 42]["identity"]
                require(
                    all(other[k] == ident[k] for k in ("cache", "gpu", "versions", "dtype", "mapping", "code")),
                    "Incompatible reference",
                )
        extraction = []
        attempts = []
        trial = dict(c, precision=precision)
        if c["screen"]:
            extraction, attempts = screen_cache(
                m, ds, self.local / "features", digest([key, self.versions, self.code]), trial, device, feature_cache
            )
            require(not start or trial["physical"] == c["physical"], "OOM before training. Benchmark again with smaller batch.")
        overhead = stage["staging_s"] + perf_counter() - start_time
        if mode == "BENCHMARK":
            r = benchmark(m, self.td, ds, trial, device, self.rate)
            initial = overhead + r["probe_s"] + r["fit_s"]
            r.update(
                identity=ident,
                config_hash=digest(c),
                stage=stage,
                feature_attempts=attempts,
                extraction=extraction,
                total_s=initial,
                hours=initial / 3600,
                units=initial * self.rate / 3600 if self.rate else None,
            )
            if benchmark_layouts:
                m.to(memory_format=torch.contiguous_format if c["channels_last"] else torch.channels_last)
                alt = dict(trial, channels_last=not c["channels_last"])
                m.c = alt
                r["other_layout"] = benchmark(m, self.td, ds, alt, device, self.rate)
            save_json(r, bench)
            return {k: v for k, v in r.items() if k != "identity"}
        require(start, "Training disabled")
        try:
            if not (archive / "rationale.json").exists():
                save_json(dict(reason=reason, seed=seed), archive / "rationale.json")
            result = train(
                m,
                self.td,
                ds,
                device,
                ident,
                local,
                archive,
                backup=self.backup,
                resume=resume,
                skip=skip,
                rate=self.rate,
                overhead=overhead,
            )
        except Exception as exc:
            save_json(dict(error=type(exc).__name__, config_hash=digest(c)), archive / "failure.json")
            raise
        self.runs = records(self.out, self.local, self.protocol)
        return result
