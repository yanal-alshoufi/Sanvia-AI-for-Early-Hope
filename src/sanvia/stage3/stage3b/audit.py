"""Private preview panels and aggregate evidence. No preview is written to the repository."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from sanvia.stage2.stage1_artifacts import require
from sanvia.stage3.analysis import _aggregate
from sanvia.stage3.annotations import annotations
from sanvia.stage3.config import digest
from sanvia.stage3.geometry import points, transform
from sanvia.stage3.historical_results import history
from sanvia.stage3.integrity import PROTOCOL
from sanvia.stage3.quality import retention
from sanvia.utils.io import load_json, sha256_file, to_jsonable

from .dataset import augment, policy
from .evaluation import historical, map_confusion
from .images import backend_delta, canonical, decode, normalized, quality, read, unpad


def historical_runs(drive):
    records = history(drive)
    rows = {}
    for name in ["P0", "P0-R1", "P0-R2"]:
        base = drive / "SANVIA_Stage3_Results" / "experiments" / name / "42"
        for p in base.glob("*/complete.json"):
            try:
                ident = load_json(p.parent / "identity.json")
                config, m, _ = _aggregate(p.parent, ident)
                require(
                    config["name"] == name and config["seed"] == 42 and m["official_test_used"] is False,
                    "Invalid historical result",
                )
                rows[name + "-" + p.parent.name[:10]] = dict(
                    epoch=m["epoch"],
                    birads=m["birads"]["macro_f1"],
                    density=m["density"]["macro_f1"],
                    posthoc=map_confusion(m["birads"]["confusion_matrix"]),
                )
            except (ValueError, KeyError, OSError, RuntimeError) as exc:
                rows[name] = dict(unverified=type(exc).__name__)
    if "stage2b" in records:
        folder = drive / "SANVIA_Stage2B_Results/screening/fp16/primary/reconstructed/ConvNeXt-Tiny"
        a = load_json(folder / "comparison_8f56abe1be0aa86dff0fa220.json")
        for arm, record in a["results"].items():
            rows[arm] = map_confusion(record["birads"]["confusion_matrix"])
    records["stage3_and_retrospective"] = rows
    return records


def reference(drive, validation):
    base = drive / "SANVIA_Stage1_Clean_Expanded" / PROTOCOL / "ConvNeXt-Tiny/42"
    p = base / "predictions.csv"
    if not p.is_file():
        return {"status": "no validation probabilities"}
    receipt = load_json(base / "complete.json")
    require(sha256_file(p) == receipt["files"]["predictions.csv"], "Reference checksum mismatch")
    return historical(pd.read_csv(p, dtype={"sample_id": str, "study_id": str}), validation)


def examples(jobs):
    seen = set()
    chosen = []
    for r in jobs:
        if r["split"] != "train":
            continue
        tags = {r["side"] + r["view"]} | {(k, r[k]) for k in ["y5", "y3", "density"] if r[k] >= 0}
        if tags - seen:
            chosen.append(r)
            seen.update(tags)
    return chosen


def panel(jobs, index, spec, c, historical, boxes=None, display=True):
    sample = examples(jobs)
    if boxes:
        sample.extend([j for j in jobs if j["key"] in boxes and j["split"] == "train" and j not in sample][:3])
    deltas = []
    changed = 0
    max_error = 0.0
    s = c["resolution"]
    require(s == spec["resolution"], "Cache resolution mismatch")
    aug = policy(c, historical)
    for j in sample:
        raw = decode(j)
        m = index[j["key"]]
        x = read(m, s)
        require(torch.equal(x, canonical(raw, j["side"], spec)[0]), "Cache parity failed")
        deltas.append(backend_delta(raw, spec))
        y, a = augment(x, m, c, aug, 1, j["key"], j["view"], 0, True)
        z, r = augment(x, m, c, aug, 1, j["key"], j["view"], 0, True)
        require(
            torch.equal(y, z) and np.array_equal(a, r) and torch.isfinite(y).all() and 0 <= y.min() <= y.max() <= 1,
            "Augmentation parity failed",
        )
        changed += int(not torch.equal(x, y))
        left, t, u, v = m["bounds"]
        p = np.array([[left, t], [u, t], [u, v], [left, v]])
        dst = points(p, a)
        require(dst.min() >= -1e-5 and dst.max() <= s + 1e-5, "Image clipping")
        max_error = max(max_error, float(np.abs(points(dst, np.linalg.inv(a)) - p).max()))
        if display:
            fig, axes = plt.subplots(1, 5, figsize=(13, 3))
            for ax, title, img in zip(
                axes,
                ["PNG", "Resized", "Letterboxed", "Normalized", "Online"],
                [raw, unpad(x, m), x[0], normalized(x, spec)[0], y[0]],
                strict=True,
            ):
                ax.imshow(img, cmap="gray")
                ax.set_title(title)
                ax.axis("off")
            for box in (boxes or {}).get(j["key"], []):
                for ax, mat in [(axes[2], np.array(m["matrix"])), (axes[4], a)]:
                    x1, y1, x2, y2 = transform(box, mat)
                    ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color="orange"))
            fig.suptitle(
                f"{j['side']} {j['view']} | BI-RADS {j['y5'] + 1 if j['y5'] >= 0 else '-'} | group {j['y3']} | density {'ABCD'[j['density']] if j['density'] >= 0 else '-'}"
            )
            plt.tight_layout()
            plt.show()
            plt.close(fig)
    require(max_error < 1e-5, "Bad inverse transform")
    return dict(
        examples=len(sample),
        changed=changed,
        inverse_error=max_error,
        pillow_vs_torch_mean_abs=np.mean([d["mean_abs"] for d in deltas]),
        max_abs=max(d["max_abs"] for d in deltas),
    )


def spatial(td, jobs, index, cache, private, **sources):
    boxes, details = annotations(td, "mammo_clip_verified", private=private, **sources)
    safe = {key: b for key, b in boxes.items() if not any(retention(b, index[key]["bounds"]))}
    info = to_jsonable(
        dict(
            annotations=details,
            retained=quality(jobs, index, boxes)["boxes"],
            cache=cache,
            eligible_train=sum(j["split"] == "train" and j["key"] in safe for j in jobs),
            eligible_val=sum(j["split"] == "validation" and j["key"] in safe for j in jobs),
        )
    )
    return safe, info, digest(info)
