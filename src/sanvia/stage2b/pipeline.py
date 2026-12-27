"""Single-writer Colab orchestration. All training enters through execute()."""

import gc
import platform
import shutil
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import torchvision
from filelock import FileLock

from sanvia.models.backbone_factory import build_backbone, get_backbone_spec, weights_metadata
from sanvia.stage2.export import verify_initialization
from sanvia.stage2.preflight import preflight
from sanvia.stage2.references import BACKBONES, validate_predictions
from sanvia.stage2.stage1_artifacts import require
from sanvia.stage2.target import target_protocol
from sanvia.training.early_stopping import EarlyStopping
from sanvia.utils.config import config_hash, run_config_subset
from sanvia.utils.io import load_json, save_json, sha256_file

from .analysis import TASKS, compare, decide, metrics
from .benchmark import benchmark, hardware
from .cache import DEFAULT, Caches, storage
from .config import ARMS, ROOT, Options, protocol, schedule
from .contrastive import PairingBlocked, pairs
from .evidence import frame, historical, load
from .recovery import Run, status
from .source import fit_source
from .target import fit_target
from .trainability import inspect

DRIVE = Path("/content/drive/MyDrive")
WORK = Path("/content/SANVIA_Stage2B")
PRIVATE = DRIVE / "SANVIA_Stage2B_Private"


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def checkout():
    require(
        git("branch", "--show-current") == "stage2b-adaptation-comparison" and not git("status", "--porcelain"),
        "Use a clean Stage 2B checkout",
    )
    return git("rev-parse", "HEAD")


def identity(ev, name, arm, opt, scope, initial):
    cfg = ev.snapshot.config
    td = ev.snapshot.data
    return dict(
        schema=protocol()["schema"],
        config=config_hash(protocol(opt.precision), 64),
        code=ev.code,
        commit=ev.commit,
        scope=scope,
        repeat=opt.repeat,
        backbone=name,
        strategy=arm,
        seed=42,
        budget=0 if arm == "A0" else 9 if scope == "pilot" else 600,
        target_manifest=td.dataset_manifest_hash,
        target_split=td.split_id,
        source_audit=ev.audit,
        sources={n: data["fingerprint"] for n, data in ev.records.items()},
        target_config=config_hash(run_config_subset(cfg, name), 64),
        precision=opt.precision,
        torch=str(torch.__version__),
        vision=str(torchvision.__version__),
        python=platform.python_version(),
        packages={k: version(k) for k in ("numpy", "pandas", "Pillow", "scikit-learn", "pydicom")},
        weights_identifier=initial["weights"],
        imagenet=initial,
        reconstructed=opt.reconstructed,
    )


def verification(run, ev):
    """Re-check completed proofs even on status-independent analysis and re-entry."""
    ident = run.identity
    arm = ident["strategy"]
    td = ev.snapshot.data
    cfg = ev.snapshot.config
    spec = get_backbone_spec(cfg, ident["backbone"])
    amp = cfg["training"]["amp"]
    require(ident.get("precision", "fp32") == ("fp16" if amp else "fp32"), "Mixed precision in comparison")
    require(not amp or ident["reconstructed"], "FP16 requires independent A0")
    source = {}
    if arm != "A0":
        require(run.complete("source"), "Missing source seal")
        src = run.root / "source"
        source = load_json(src / "source.json")
        meta = load_json(src / "encoder_metadata.json")
        _, plan = schedule(arm)
        require(
            meta["identity"] == ident
            and meta["updates"] == 600
            and meta["sha256"] == sha256_file(src / "encoder.pt")
            and meta["selected_by"] == "stage_end"
            and len(source["history"]) == 600
            and all(
                r["samples"] == 16 and all(r[k] == p[k] for k in ("step", "stage", "phase", "source"))
                for r, p in zip(source["history"], plan)
            ),
            "Wrong source lineage or budget",
        )
        if arm == "B3":
            require(any(r["feature_grad_norm"] > 0 for r in source["history"]), "No contrastive adaptation")
    require(run.complete("target"), "Incomplete target")
    root = run.root / "target"
    summary = load_json(root / "summary.json")
    require(
        summary["identity"] == ident
        and summary["protocol"] == target_protocol(cfg, spec, td, 42, ev.code)
        and summary["official_test_used"] is False
        and summary["initialization_sha256"] == (meta["sha256"] if arm != "A0" else ident["imagenet"]["tensor_sha256"]),
        "Target lineage changed",
    )
    h = summary["history"]
    tr = cfg["training"]
    f = tr["phase1"]["epochs"]
    max_epochs = f + tr["phase2"]["epochs"]
    early = EarlyStopping(tr["phase2"]["early_stopping_patience"], tr["phase2"]["early_stopping_min_delta"])
    for e, row in enumerate(h, 1):
        require(not early.should_stop and row["epoch"] == e and row["phase"] == (1 if e <= f else 2), "Epoch order changed")
        if amp:
            per_update = tr["effective_batch_size"]
            expected_steps = (len(td.train_df) + per_update - 1) // per_update
            require(row["updates"] == expected_steps and row["loss_scale"] > 0, "Incomplete AMP epoch")
        if e > f:
            early.step(row["val_macro_f1_mean"])
    best = max(h, key=lambda r: r["val_macro_f1_mean"])
    require(
        len(h) == summary["epochs_run"] <= max_epochs
        and (len(h) == max_epochs or early.should_stop)
        and best["epoch"] == summary["best_epoch"]
        and abs(best["val_macro_f1_mean"] - summary["validation"]["selection_score"]) < 1e-8
        and np.isfinite(summary["eval_gap"]),
        "Invalid target selection",
    )
    path = root / "predictions.csv"
    validate_predictions(td, path, summary["validation"])
    return frame(path, td), summary, source


def analyze(ev, name, runs, expected, old=None):
    td = ev.snapshot.data
    minority = {}
    for t in TASKS:
        counts = td.train_df.loc[td.train_df[t + "_valid"], t + "_encoded"].value_counts()
        minority[t] = list(map(int, counts[counts == counts.min()].index))
    frames, results, proof, sources, targets = {}, {}, {}, {}, {}
    precision = "fp16" if ev.snapshot.config["training"]["amp"] else "fp32"
    if precision == "fp16":
        require("A0" in runs and not old, "FP16 requires matched A0 and excludes FP32 history")
    if "A0" not in runs:
        path, meta = ev.baseline(name)
        frames["A0"] = frame(path, td)
        results["A0"] = dict(metrics(frames["A0"], minority), **meta)
    for arm, r in runs.items():
        df, summary, src = verification(r, ev)
        frames[arm] = df
        targets[arm] = summary["history"]
        seconds = summary["training_time_s"]
        if src:
            sources[arm] = src
            seconds += sum(x["seconds"] + x.get("validation_s", 0) for x in src["history"])
        results[arm] = dict(
            metrics(df, minority),
            gap=summary["train_val_f1_gap"],
            eval_gap=summary["eval_gap"],
            best_epoch=summary["best_epoch"],
            seconds=seconds,
            weights=True,
            predictions=True,
            deployable=False,
        )
        proof[arm] = dict(integrity=True, artifacts=True, budget=True, target=True)
    require(not old or ev.references, "Historical budget contrasts require imported A0 and the archived package builds")
    historical_metrics = {}
    for label, (folder, pin) in (old or {}).items():
        strategy = {"Sequential216": "sequential", "Multi216": "multi-dataset"}[label]
        frames[label] = historical(Path(folder), pin, ev, name, strategy)
        historical_metrics[label] = metrics(frames[label], minority)
    contrasts = compare(frames, expected)
    decision = decide(results, contrasts, proof, expected)
    return dict(
        backbone=name,
        precision=precision,
        summary=ev.summary(),
        results=results,
        sources=sources,
        targets=targets,
        history216=historical_metrics,
        contrasts=contrasts,
        decision=decision,
    ), frames


def group(scope, opt, name):
    return Path(scope) / opt.precision / opt.repeat / ("reconstructed" if opt.reconstructed else "imported") / name


def origin(ev, name, opt, base, remote, train=False):
    if not opt.reconstructed:
        return ev.references[name]["identity"]["initialization"]
    if train and opt.mode in ("REBUILD_A0", "PILOT"):
        spec = get_backbone_spec(ev.snapshot.config, name)
        return verify_initialization(build_backbone(spec), weights_metadata(spec), base)
    for folder in (base, remote):
        for record in status(folder):
            i = record["identity"]
            if i["strategy"] == "A0" and i["code"] == ev.code and i["commit"] == ev.commit:
                return i["imagenet"]
    raise ValueError("No matched reconstructed A0. Use REBUILD_A0 separately.")


def lookup(ev, name, opt, scope, arm, init):
    group_dir = group(scope, opt, name)
    ident = identity(ev, name, arm, opt, scope, init)
    for root in (WORK, PRIVATE):
        base = root / group_dir
        if (base / config_hash(ident, 64) / "target/complete.json").is_file():
            return Run(base, ident)
    return None


def review(ev, name, opt, expected=ARMS, old=None, export=False):
    scope = "screening" if name == BACKBONES[0] else "confirmation"
    g = group(scope, opt, name)
    init = origin(ev, name, opt, WORK / g, PRIVATE / g)
    runs = {}
    for arm in (("A0",) if opt.reconstructed else ()) + tuple(expected):
        r = lookup(ev, name, opt, scope, arm, init)
        if r:
            runs[arm] = r
        elif arm == "A0":
            raise ValueError("Reconstructed A0 incomplete")
    report, frames = analyze(ev, name, runs, expected, old)
    print(name, report["decision"])
    for a, metrics_row in report["results"].items():
        print(
            a,
            "Overall",
            metrics_row["overall"],
            "BI-RADS",
            metrics_row["birads"]["macro_f1"],
            "density",
            metrics_row["density"]["macro_f1"],
        )
    for label, pair in report["contrasts"].items():
        print(label, pair["overall"], "p", pair["p"], "Holm", pair["holm"])
    dest = WORK / g / "aggregate" / config_hash(dict(code=ev.code, results=report["results"], history=report["history216"]), 24)
    if export:
        from .reporting import publish

        publish(dest, report, frames, runs, ev)
        for r in runs.values():
            if r.root.is_relative_to(WORK):
                r.update("EXPORTED", verified=True)
        print("Aggregate export", dest)
    return report["decision"]["winner"], dest


def confirmation(winner):
    require(winner in ARMS, "No verified winner. Keep ImageNet or finish screening.")
    return [(name, (winner,)) for name in BACKBONES[1:]]


def execute(opt: Options, old=None):
    if opt.mode == "STATUS":
        rows = status(WORK) + status(PRIVATE)
        for row in rows:
            print(
                row["identity"].get("precision", "fp32"),
                row["identity"]["scope"],
                row["identity"]["backbone"],
                row["identity"]["strategy"],
                row["status"],
                row["source_updates"],
                row["target_epochs"],
                row["durable"],
            )
        return rows
    commit = checkout()
    WORK.mkdir(parents=True, exist_ok=True)
    require(WORK.resolve() == WORK and not WORK.is_relative_to(DRIVE), "Use local scratch")
    with FileLock(WORK / ".writer", timeout=0):
        ev = load(
            DRIVE,
            commit,
            full=opt.mode == "AUDIT",
            rebuild=opt.reconstructed,
            metadata_only=opt.mode in ("CHECK", "STORAGE", "AUDIT", "BENCHMARK"),
        )
        # Historical evidence has already been authenticated with the original configuration.
        ev.snapshot.config["training"]["amp"] = opt.precision == "fp16"
        print("Stage 2B", opt.precision, "fresh A0" if opt.reconstructed else "archived A0")
        print(ev.summary(), pairs(ev.train["CMMD"])[1])
        if ev.references:
            print("Verified reference", ev.baseline(opt.backbone)[1])
        if opt.mode in ("CHECK", "AUDIT"):
            return ev.summary()
        if opt.mode in ("ANALYZE", "EXPORT"):
            expected = ARMS
            if opt.backbone != BACKBONES[0]:
                winner, _ = review(ev, BACKBONES[0], opt)
                expected = dict(confirmation(winner))[opt.backbone]
            return review(ev, opt.backbone, opt, expected, old, opt.mode == "EXPORT")
        jobs = [(opt.backbone, opt.arms)]
        if opt.mode == "CONFIRM_WINNER":
            winner, _ = review(ev, BACKBONES[0], opt)
            jobs = confirmation(winner)
        if opt.mode == "REBUILD_A0":
            jobs = [(opt.backbone, ("A0",))]
        if opt.precision == "fp16" and (opt.training or opt.mode == "BENCHMARK"):
            require(
                torch.cuda.is_available() and torch.cuda.get_device_capability() >= (5, 3), "Select a CUDA GPU supporting FP16"
            )
        if opt.training:
            require(torch.cuda.is_available(), "Select a compatible GPU for real training")
            opt.approve()
            preflight(ROOT, WORK, ev.code)
            require(checkout() == commit, "Checkout changed")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        caches = Caches()
        try:
            for name, arms in jobs:
                result = process(ev, opt, name, arms, caches, device)
            if opt.mode == "CONFIRM_WINNER":
                return {name: review(ev, name, opt, arms)[0] for name, arms in jobs}
            return result
        finally:
            caches.close()


def process(ev, opt, name, arms, caches, device):
    cfg = ev.snapshot.config
    spec = get_backbone_spec(cfg, name)
    details = inspect(cfg, name)
    for k, row in details.items():
        print(k, {x: y for x, y in row.items() if x not in ("parameters", "modules")})
    budget = storage(
        ev.snapshot.data,
        ev.train,
        ev.val,
        spec.input_size,
        WORK,
        4 * details["encoder-full"]["total"],
        4 * details["target-7"]["model_trainable"],
        4 if opt.mode == "STORAGE" else len(arms),
    )
    print("Capacity in bytes", budget)
    if opt.mode == "STORAGE":
        return budget
    scope = "pilot" if opt.mode == "PILOT" else "screening" if name == BACKBONES[0] else "confirmation"
    g = group(scope, opt, name)
    base, remote = WORK / g, PRIVATE / g
    base.mkdir(parents=True, exist_ok=True)
    if opt.backup:
        require(
            remote.resolve() == remote and shutil.disk_usage(DRIVE).free >= budget["reserve"], "Check private storage capacity"
        )
    pending = []
    if opt.training and not opt.reconstructed:
        _, meta = ev.baseline(name)
        baseline_id = identity(ev, name, "A0", opt, scope, ev.references[name]["identity"]["initialization"])
        save_json(
            dict(identity=baseline_id, status="VERIFIED", durable={}, source_updates=0, target_epochs=0, verified=True, **meta),
            base / "reference" / "status.json",
        )
    if opt.training:
        init = origin(ev, name, opt, base, remote, True)
        if opt.reconstructed and scope != "pilot" and arms != ("A0",):
            baseline = lookup(ev, name, opt, scope, "A0", init)
            require(baseline is not None, "Rebuild this backbone's reference first")
            verification(baseline, ev)
        for arm in arms:
            ident = identity(ev, name, arm, opt, scope, init)
            if not opt.backup and (remote / config_hash(ident, 64) / "status.json").exists():
                raise ValueError("Private recovery exists. Enable approved backup to resume.")
            r = Run(base, ident, remote if opt.backup else None, opt.resume)
            if scope == "pilot" and r.complete("source"):
                r.update("SOURCE_COMPLETE")
            elif r.complete("target"):
                verification(r, ev)
                r.update("VERIFIED")
            else:
                current = hardware(WORK)
                previous = r.record.get("hardware")
                require(
                    not previous or previous["device"] == current["device"],
                    "Resume on the original GPU model or start a fresh repetition",
                )
                r.update("CHECKED", hardware=current, failure=None)
                pending.append(r)
        if not pending:
            return status(base)
    require(budget["free"] >= budget["reserve"], "Insufficient scratch for checkpoints. Select fewer arms.")
    if not caches.report and scope != "pilot":
        caches.prepare(ev.snapshot, spec, ev.train, ev.val, WORK, budget, sources=opt.mode != "REBUILD_A0")
    probe = (
        benchmark(ev.snapshot, spec, ev.train["CMMD"], device, WORK, opt.rate, opt.mode == "BENCHMARK", opt.compile_probe)
        if (opt.benchmark and opt.mode != "REBUILD_A0") or opt.mode == "BENCHMARK"
        else dict(chosen=DEFAULT, units_per_hour=opt.rate)
    )
    probe.update(cache=caches.report, storage=budget)
    save_json(probe, base / "benchmark.json")
    if not opt.training:
        return probe
    for r in pending:
        try:
            r.update("RUNNING", benchmark=probe)
            path = None
            if r.identity["strategy"] != "A0":
                path = fit_source(r, spec, ev.train, ev.val, device, probe["chosen"])
            if scope != "pilot":
                fit_target(r, ev.snapshot, spec, path, device, caches.loaders)
                verification(r, ev)
                r.update("VERIFIED", verified=True)
        except PairingBlocked as exc:
            r.update("BLOCKED", failure=str(exc))
            print("B3 blocked", exc)
        except BaseException as exc:
            r.update(
                "INTERRUPTED" if isinstance(exc, (KeyboardInterrupt, InterruptedError, OSError)) else "FAILED", failure=str(exc)
            )
            raise
        finally:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return status(base)
