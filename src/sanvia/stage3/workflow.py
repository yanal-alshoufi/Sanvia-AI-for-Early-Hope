"""One explicit experiment at a time. No source-training entry point."""

import subprocess
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from filelock import FileLock

from sanvia.clean_stage1.protocol import source_digest
from sanvia.stage2.stage1_artifacts import require
from sanvia.training.checkpointing import save_checkpoint
from sanvia.utils.io import load_json, save_json, sha256_file, to_jsonable
from sanvia.utils.seed import set_global_seed

from .analysis import catalog, compare, comparison, historical_p0_delta, records, table
from .annotations import annotations
from .backbones import timm
from .checkpointing import Journal, completed
from .config import FULL, MODES, REVISION_LRS, ROOT, SCREEN, SHORT, digest, full_reference
from .dataset import Pairs, build, loader
from .engine import Engine, amp_type
from .integrity import reviewed
from .models import build_model
from .profiling import benchmark, hardware, space
from .quality import crop_report, retention, sample
from .quality import preview as spatial_preview
from .reporting import attention_plot, preview
from .screening import screen_cache
from .training import fit


def validate_mode(mode, experiments, seed, approved, backup, private_ok, confirm, final):
    require(
        mode in MODES
        and experiments
        and len(set(experiments)) == len(experiments)
        and all(n in FULL + SCREEN for n in experiments),
        "Invalid mode or selection",
    )
    if mode in ("TRAIN", "CONFIRM", "SCREEN"):
        require(approved and (not backup or private_ok), "Explicit approval required")
        require(all((n in SCREEN) == (mode == "SCREEN") for n in experiments), "Use SCREEN for heads and TRAIN for full fits")
        if mode == "CONFIRM":
            require(
                confirm and final in FULL[1:] and seed in (123, 2026) and set(experiments) <= {full_reference(final), final},
                "Confirmation requires the matched control or selected candidate and one additional seed",
            )
        else:
            require(seed == 42, "Only confirmation may use additional seeds")


def show(obj):
    try:
        from IPython.display import display

        display(obj)
    except ImportError:
        print(obj)


class Workflow:
    def __init__(
        self,
        drive,
        local,
        protocol="primary",
        projection="stretch",
        flip_side=None,
        *,
        approve_spatial=False,
        reference_csv=None,
        **sources,
    ):
        self.drive = Path(drive)
        self.local = Path(local)
        self.local.mkdir(parents=True, exist_ok=True)
        self.output = self.drive / "SANVIA_Stage3_Results"
        self.output.mkdir(exist_ok=True)
        require(
            self.output.resolve() == self.output.absolute() and not self.local.resolve().is_relative_to(self.drive.resolve()),
            "Use a private local runtime cache",
        )
        self.code = source_digest(ROOT)
        self.commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        self.td = reviewed(self.drive)
        self.approve_spatial = approve_spatial
        self.boxes, self.audit = annotations(
            self.td, projection, flip_side, private=self.local / "private", local=reference_csv, **sources
        )
        self.protocol = digest([protocol, self.td.dataset_manifest_hash, self.td.split_id, self.code])
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        save_json(
            dict(
                protocol=self.protocol,
                commit=self.commit,
                code=self.code,
                official_test_used=False,
                projection=projection,
                flip=flip_side,
                retained=self.td.extras["protocol"]["retained"],
                annotations=self.audit,
            ),
            self.output / "protocol" / self.protocol / (self.audit["fingerprint"] + ".json"),
        )
        self.index = {}
        self.refresh()

    def refresh(self):
        self.runs = records(self.output, self.local, self.protocol)
        df = table(self.runs)
        if len(df):
            dest = self.output / "comparisons" / self.protocol
            dest.mkdir(exist_ok=True, parents=True)
            df.to_csv(dest / "comparison.csv", index=False)
            for name in REVISION_LRS:
                ref = full_reference(name)
                if (name, 42) not in self.runs or (ref, 42) in self.runs:
                    continue
                # The user retained aggregate results only. A historical baseline
                # must never enter the current protocol's promotion decisions.
                try:
                    summary = historical_p0_delta(self.output, self.runs[name, 42])
                except (KeyError, ValueError, OSError) as exc:
                    print(f"Archived {ref} comparison unavailable", exc)
                else:
                    save_json(summary, dest / f"{name}_vs_archived_{ref}.json")
                    show(summary)
        return df

    def check(self):
        print("Official test locked. Metadata replay only.", self.td.extras["protocol"]["retained"])
        for frame in (self.td.train_df, self.td.val_df):
            print(
                frame.final_split.iloc[0],
                {t: frame.loc[frame[t + "_valid"], t + "_original"].value_counts().to_dict() for t in ("birads", "density")},
            )
        show(self.audit)
        show(catalog(self.output))
        show(self.refresh())

    def stage(self, c, small=False):
        from .dataset import key

        cache = key(self.td, c, self.code)
        k = (cache, c["local"])
        if small or k not in self.index:
            result = build(self.td, c, self.local / "gray", self.code, self.boxes, small)
            if small:
                return result
            self.index[k] = result
        return self.index[k]

    def audit_images(self, c, full):
        preview_index, _, rows = self.stage(c, True)
        fig = preview(rows, preview_index, self.boxes, self.td.extras["protocol"]["preprocessing"])
        show(fig)
        plt.close(fig)
        if full:
            index, audit, _ = self.stage(c)
            token = digest([self.protocol, self.audit["fingerprint"], audit])
            report = dict(audit, audit_id=token, annotations=self.audit)
            save_json(report, self.output / "audits" / self.protocol / (token + ".json"))
            save_json(
                dict(png=index, annotation_to_png=self.td.extras["projections"]), self.local / "geometry" / (token + ".json")
            )
            show(report)
            return token

    def spatial_audit(self, c, n=32, seed=42):
        require("spatial" in self.td.extras, "Select mammo_clip_verified")
        images = self.td.extras["spatial"]
        index, audit, rows = self.stage(dict(c, local=True))
        selected = sample(images, n, seed)
        for key in selected:
            fig = spatial_preview(images[key], index[key], c)
            show(fig)
            plt.close(fig)
        report = dict(
            protocol=self.protocol,
            annotations=self.audit,
            geometry=audit,
            crop=crop_report(rows, index, images, c["margin"]),
            sample_count=len(selected),
            sample_digest=digest(selected),
            seed=seed,
            official_test_used=False,
        )
        review = digest(report)
        save_json(report, self.output / "audits" / self.protocol / "spatial" / (review + ".json"))
        save_json(dict(selected=selected, geometry=index), self.local / "private" / review / "geometry.json")
        show(dict(report, review_id=review))
        return review

    def datasets(self, c, alignment):
        index, audit, _ = self.stage(c)
        boxes = {}
        if c["local"] and (c["supervise"] or alignment):
            require(
                self.approve_spatial is True
                and len(alignment) == 64
                and all(x in "0123456789abcdef" for x in alignment)
                and "spatial" in self.td.extras,
                "Review SPATIAL_AUDIT and explicitly approve verified alignment",
            )
            report = load_json(self.output / "audits" / self.protocol / "spatial" / (alignment + ".json"))
            require(
                digest(report) == alignment
                and report["protocol"] == self.protocol
                and report["annotations"]["fingerprint"] == self.audit["fingerprint"]
                and report["geometry"] == to_jsonable(audit),
                "Changed spatial review",
            )
            boxes = {k: v for k, v in self.boxes.items() if not any(retention(v, index[k]["bounds"]))}
            if c["supervise"]:
                require(any(self.td.extras["spatial"][k]["split"] == "train" for k in boxes), "No verified training views")
        datasets = [
            Pairs(self.td, p, index, c, boxes if c["supervise"] or p == "validation" else {}) for p in ("train", "validation")
        ]
        return datasets, audit["cache"]

    def gate(self, c, final, reason):
        n = c["name"]

        def passed(name, ref):
            require((name, 42) in self.runs and (ref, 42) in self.runs, "Missing matched evidence")
            decision = comparison(self.runs[name, 42], self.runs[ref, 42])
            require(decision["decision"] == "PROMOTE" or (decision["decision"] == "REVIEW" and reason.strip()), str(decision))

        if c["seed"] != 42:
            passed(final, full_reference(final))
            require(
                all(self.runs[n, 42]["config"][key] == c[key] for key in c if key != "seed"), "Confirmation configuration changed"
            )
            prior = {k for k, s in self.runs if s != 42}
            require(prior <= {full_reference(final), final}, "Only one final candidate allowed")
        if n in SHORT:
            arm = c["encoder"]
            require(
                reason.strip() and ("F0", 42) in self.runs and (arm, 42) in self.runs,
                "Short fit needs a frozen comparison and rationale",
            )
            prior = {k for k, _ in self.runs if k in SHORT and k != "S0"}
            require(n == "S0" or prior <= {n}, "Only one short challenger is allowed")
            ref = self.runs["F0", 42]
            trial = self.runs[arm, 42]
            comparison(trial, ref)
            require(trial["config"]["crop"] == c["crop"], "Use the same preprocessing for short fits")
            require(
                trial["birads"] >= ref["birads"] - 0.01 or any(trial[k] > ref[k] for k in ("recall3", "recall4", "sensitivity")),
                "No reason to retain this frozen candidate",
            )
        if n in ("P3", "P2_K3"):
            require(("P2", 42) in self.runs, "Run matched P2 first")

            p2 = self.runs["P2", 42]["config"]
            changed = "topk" if n == "P2_K3" else "supervise"
            require(all(c[k] == p2[k] for k in c if k not in ("name", "arm", changed, "seed")), "Must match P2")
            require(self.runs["P2", 42]["identity"].get("geometry") == self.audit["fingerprint"], "Match P2 review")
        if n == "P4" and c["local"]:
            passed("P2", "P1" if c["crop"] else "P0")
            require(self.runs["P2", 42]["identity"]["geometry"] == self.audit["fingerprint"], "Match verified P2")
        if n == "P4":
            require(reason.strip(), "Record promotion rationale")
            arm = c["arm"]
            if arm.startswith("F") and ("S" + arm[1], 42) in self.runs:
                passed("S" + arm[1], "S0")
            else:
                passed(arm, "H2" if arm == "H3" else c["encoder"] if arm in ("L1", "L2", "X1") else "F0")
            screened = self.runs[arm, 42]["config"]
            if arm in ("H2", "H3"):
                for single in (c["encoder"], c["second"]):
                    passed(arm, single)
            require(
                all(screened[k] == c[k] for k in ("encoder", "second", "cross", "ordinal", "focal", "crop")),
                "P4 must match screened choice",
            )
        if n == "H3":
            require(("H2", 42) in self.runs and reason.strip(), "Review H2 first and justify H3")

    def run(
        self,
        c,
        *,
        mode,
        approval=False,
        backup=False,
        backup_ok=False,
        skip=True,
        resume=True,
        alignment="",
        rate=None,
        feature_cache=True,
        final=None,
        reason="",
        confirm=False,
        allow_hybrid=False,
        allow_base=False,
        allow_high=False,
    ):
        validate_mode(mode, [c["name"]], c["seed"], approval, backup, backup_ok, confirm, final)
        require(mode in ("TRAIN", "SCREEN", "CONFIRM", "BENCHMARK"), "Use explicit training or benchmark mode")
        require(
            c["official_test_used"] is False
            and (not c["second"] or allow_hybrid)
            and (allow_base or "F4" not in (c["encoder"], c["second"]))
            and (c["resolution"] == 384 or allow_high),
            "Advanced feature disabled",
        )
        require(rate is None or rate > 0, "Invalid cost rate")
        if c["local"] and (c["supervise"] or c["name"] == "P3"):
            require(self.approve_spatial and alignment and "spatial" in self.td.extras, "Review spatial evidence first")
            if c["name"] in ("P3", "P2_K3") and mode != "BENCHMARK":
                require(self.runs.get(("P2", 42), {}).get("identity", {}).get("alignment") == alignment, "Match P2 review")
        if mode != "BENCHMARK":
            self.gate(c, final, reason)
            previous = self.runs.get((c["name"], c["seed"]))
            if previous:
                require(
                    previous["config"] == c
                    and (
                        not c["local"]
                        or previous["identity"].get("alignment") == alignment
                        and previous["identity"].get("geometry") == self.audit["fingerprint"]
                    )
                    and skip
                    and completed(previous["path"], previous["identity"]),
                    "Existing result. Check config or use another protocol",
                )
                return "SKIPPED"
        require(self.device.type == "cuda", "Use a CUDA runtime for real experiments")
        set_global_seed(c["seed"])
        start = perf_counter()
        print(hardware(self.local), "Estimated cache bytes", space(self.td, c))
        datasets, cache = self.datasets(c, alignment)
        staging = perf_counter() - start
        model = build_model(c, self.td)
        require(all(net.info["pretrained"] for net in model.encoders), "No random benchmark")
        model.to(self.device)
        if c["channels_last"]:
            model.to(memory_format=torch.channels_last)
        requested = c["physical"]
        features, attempts = (
            screen_cache(model, datasets, self.local / "features", cache, c, self.device, feature_cache)
            if c["screen"]
            else ([], [])
        )
        report = benchmark(model, self.td, datasets, c, self.device, self.local, rate)
        report.update(
            feature_batch_attempts=attempts, extraction=features, staging_s=staging, preflight_wall_s=perf_counter() - start
        )
        report["initial_total_s"] = report["experiment_s"] + report["preflight_wall_s"]
        report["initial_units"] = report["initial_total_s"] * rate / 3600 if rate else None
        config = to_jsonable(c)
        identity = to_jsonable(
            dict(
                config=config,
                config_hash=digest(config),
                protocol=self.protocol,
                code=self.code,
                commit=self.commit,
                manifest=self.td.dataset_manifest_hash,
                split=self.td.split_id,
                cache=cache,
                initialization=[net.info for net in model.encoders],
                gpu=torch.cuda.get_device_name(),
                precision=str(amp_type(c, self.device)),
                versions=[str(torch.__version__), torchvision.__version__, timm.__version__, np.__version__],
                official_test_used=False,
                reason=reason,
                alignment=alignment if c["local"] else "",
                geometry=self.audit["fingerprint"] if c["local"] else None,
                annotation_version=self.audit.get("version") if c["local"] else None,
                selection="best_birads",
            )
        )
        key = digest(identity)
        save_json(dict(report, identity=identity), self.output / "benchmarks" / self.protocol / (key + ".json"))
        show(report)
        if mode == "BENCHMARK":
            return report
        require(
            requested == c["physical"], "OOM preflight recovered. Set the displayed physical size explicitly before training."
        )
        rel = Path("screening" if c["name"] in SCREEN else "experiments") / c["name"] / str(c["seed"]) / key
        with FileLock(self.output / "protocol" / self.protocol / ".lock", timeout=0):
            self.refresh()
            self.gate(c, final, reason)
            if c["seed"] != 42:
                original = self.runs[c["name"], 42]["identity"]
                require(
                    all(
                        identity[k] == original[k]
                        for k in ("initialization", "gpu", "precision", "versions", "cache", "geometry", "alignment")
                    ),
                    "Confirmation hardware, weights or preprocessing changed",
                )
            for record in (self.output / rel.parent).glob("*/identity.json"):
                old = load_json(record)
                require(
                    old["protocol"] != self.protocol or old == identity,
                    "Incompatible existing run. Restore exact settings or choose a new protocol.",
                )
            set_global_seed(c["seed"])
            result = fit(
                model,
                self.td,
                datasets,
                c,
                self.device,
                identity,
                self.local / rel,
                self.output / rel,
                backup=backup,
                resume=resume,
                skip=skip,
                rate=rate,
                profile=report,
            )
        show(self.refresh())
        return result

    def analyze(self, calibrate=False):
        show(self.refresh())
        dest = self.output / "comparisons" / self.protocol
        result = compare(self.runs, dest, calibrate)
        show(result["decisions"])
        return result

    def export(self, name, seed, selection="birads", alignment=""):
        require(selection in ("birads", "density", "overall") and name in FULL, "Select a full model and a checkpoint")
        run = self.runs[name, seed]
        c, identity = run["config"], run["identity"]
        require(completed(run["path"], identity), "Incomplete run")
        j = Journal(run["private"], identity, run["path"] if load_json(run["path"] / "complete.json")["weights"] else None)
        require(j.slots, "Weights were local only and are no longer available")
        state = j.load("best_" + selection)
        model = build_model(c, self.td)
        model.load_state_dict(state["model"])
        model.to(self.device)
        if c["channels_last"]:
            model.to(memory_format=torch.channels_last)
        if c["local"]:
            require(
                alignment == identity["alignment"] and self.audit["fingerprint"] == identity["geometry"],
                "Wrong annotation identity",
            )
        datasets, _ = self.datasets(c, alignment)
        engine = Engine(model, c, self.td, self.device)
        m, _ = engine.validate(loader(datasets[1], c, False))
        from .evaluation import flat

        require(
            abs(flat(m)[selection] - state["best"][selection]["value"]) < 1e-6,
            "Reload validation failed. Check hardware and precision.",
        )
        if c["local"]:
            fig = attention_plot(datasets[1], model, self.device)
            show(fig)
            plt.close(fig)
        dest = self.local / "final_model" / digest(identity)
        path = dest / ("best_" + selection + ".pt")
        save_checkpoint(
            path,
            dict(
                model=model.state_dict(),
                identity=identity,
                epoch=state["epoch"],
                preprocessing=self.td.extras["protocol"]["preprocessing"],
                fitted=self.td.extras["protocol"]["fitted"],
                official_test_used=False,
            ),
        )
        save_json(
            dict(metrics=m, sha256=sha256_file(path), selection=selection, epoch=state["epoch"], official_test_used=False),
            path.with_suffix(".json"),
        )
        show(flat(m))
        return path
