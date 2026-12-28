"""Read aggregate evidence only. Missing or corrupt historical runs cannot authorize training."""

import math

import pandas as pd

from sanvia.stage2.stage1_artifacts import require
from sanvia.utils.io import load_json, sha256_file

from .config import digest
from .integrity import PROTOCOL


def envelope(path):
    data = load_json(path)
    require(digest(data["payload"]) == data["sha256"], "Historical envelope checksum mismatch")
    return data["payload"]


def summary(m):
    return dict(
        birads=m["birads"]["macro_f1"],
        density=m["density"]["macro_f1"],
        overall=m["overall"],
        sensitivity=m["group"]["sensitivity"],
        **{"recall" + str(i + 1): x for i, x in enumerate(m["birads"]["per_class"]["recall"]) if i >= 2},
    )


def c0(folder, protocol, reference=None):
    try:
        progress = envelope(folder / "C0_progress.json")
        p = progress["progress"]
        if p["status"] != "VERIFIED" or not (folder / "C0.json").exists():
            return dict(status="INCOMPLETE", epochs=p.get("target_epochs"))
        x = envelope(folder / "C0.json")
        settings = envelope(folder / "settings.json")
        i = x["identity"]
        require(
            x["experiment"] == progress["experiment"] == i["experiment"] == "C0"
            and x["status"] == "VERIFIED"
            and digest(i) == x["run"] == progress["run"]
            and i["input_size"] == 768
            and i["backbone"] == "ConvNeXt-Tiny"
            and settings["target"] == x["target_settings"]
            and digest(x["target_settings"]) == i["target_config"]
            and settings["seed"] == i["seed"] == 42
            and settings["revision"] == i["commit"]
            and settings["runner"] == i["runner"]
            and i["target_manifest"] == protocol["manifest"]
            and i["target_split"] == protocol["split"]
            and i["budget"] == 0
            and i["precision"] == "fp16"
            and i["imagenet"]["tensor_sha256"] == x["initialization_sha256"]
            and x["official_test_used"] is settings["official_test_used"] is False,
            "C0 identity mismatch",
        )
        epochs = x["epochs"]
        best = max(epochs, key=lambda r: r["val_macro_f1_mean"])
        m = summary(x["validation"])
        require(
            x["epochs_run"] == p["target_epochs"] == len(epochs)
            and [r["epoch"] for r in epochs] == list(range(1, len(epochs) + 1))
            and x["best_epoch"] == p["best_epoch"] == best["epoch"]
            and math.isclose(p["best_score"], m["overall"])
            and all(math.isclose(best["val_macro_f1_" + k], m[k], abs_tol=1e-6) for k in ("birads", "density"))
            and math.isclose(sum(r["epoch_time_s"] for r in epochs), x["target_s"]),
            "Inconsistent C0 history",
        )
        weights = [f.name for f in folder.glob("C0*.pt") if sha256_file(f) == x["classifier_sha256"]]
        m.update(
            seconds=x["target_s"],
            peak_mib=max(r["peak_gpu_mb"] for r in epochs),
            batch=settings["target"]["training"]["batch_size"],
            epochs=len(epochs),
        )
        result = dict(status="VERIFIED_REPORT", gpu=i["gpu"], best=x["best_epoch"], matching_weights=weights, metrics=m)
        if reference:
            result["minus_A0"] = {k: v - reference[k] for k, v in m.items()}
            result["duration_ratio"] = m["seconds"] / reference["seconds"]
            result["pixels_ratio"] = 4
        return result
    except (OSError, ValueError, TypeError, KeyError, IndexError) as e:
        return dict(status="INCOMPLETE" if isinstance(e, FileNotFoundError) else "UNVERIFIED", reason=str(e))


def history(drive):
    a = drive / "SANVIA_Stage1_Clean_Expanded" / PROTOCOL
    b = drive / "SANVIA_Stage2B_Results/screening/fp16/primary/reconstructed/ConvNeXt-Tiny"
    out = {"selection_note": "Historical overall-score results are descriptive only. Stage 3 selects BI-RADS Macro F1."}
    ref = None
    protocol = {}
    try:
        protocol = load_json(a / "protocol.json")
        require(digest(protocol) == PROTOCOL, "Stage 1 protocol changed")
        metrics = a / "ConvNeXt-Tiny/42/metrics.json"
        receipt = load_json(metrics.with_name("complete.json"))
        require(
            receipt["protocol"] == PROTOCOL and sha256_file(metrics) == receipt["files"]["metrics.json"], "Metric checksum failed"
        )
        row = load_json(metrics)
        require(row["official_test_used"] is False and row["seed"] == 42, "Invalid archive")
        runs = pd.read_csv(a / "runs.csv")
        out["stage1"] = dict(
            seed42={k: row[k] for k in ("birads", "density", "best_epoch", "best_score")},
            means=runs.groupby("backbone")[["birads", "density"]].mean().to_dict("index"),
        )
    except (OSError, ValueError, KeyError) as e:
        out["stage1_error"] = str(e)
    try:
        report = load_json(b / "comparison_8f56abe1be0aa86dff0fa220.json")
        record = load_json(b / "A0_0fa4b68baa231555d65b3faf4e84c06b02d50d18cf4c045d6bcf4f6e491927fc.json")
        require(
            digest(report) == "3db074ab9f5956ec7450800b16c3f8368141a51e3e60e853a268844293d61244"
            and digest(record) == "d84fac4ab0640ab8a28a52c67a43cc120ed90723a686d55a8dbd1bcd1aae57c4"
            and report["official_test_used"] is record["official_test_used"] is False,
            "Unverified Stage 2B records",
        )
        rows = {k: summary(m) for k, m in report["results"].items()}
        ref = dict(
            rows["A0"],
            seconds=record["progress"]["target_s"],
            peak_mib=max(r["peak_gpu_mb"] for r in record["epochs"]),
            batch=record["target_settings"]["training"]["batch_size"],
            epochs=len(record["epochs"]),
        )
        out["stage2b"] = dict(
            winner=report["decision"]["winner"], rows=rows, contrast=report["contrasts"]["B2-A0"]["birads"], reference=ref
        )
    except (OSError, ValueError, KeyError) as e:
        out["stage2b_error"] = str(e)
    out["C0"] = c0(drive / "SANVIA_Stage2C_Results/fp16_768_seed42", protocol, ref)
    return out
