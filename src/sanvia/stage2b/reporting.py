"""Aggregate-only exports. Never copy a prediction frame or a user path to a report."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from sanvia.utils.io import load_json, save_json, to_jsonable

from .analysis import FIELDS, TASKS, values
from .config import NONE, protocol

COLORS = dict(A0="#465366", A1="#c65728", A2="#146c94", B2="#168261", B3="#8655a1")


def figures(root, report, frames):
    def save(fig, name):
        fig.tight_layout()
        for ext in ("png", "svg"):
            fig.savefig(root / f"{name}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    def lines(name, title, series, xlabel):
        if not series:
            return
        fig, ax = plt.subplots(figsize=(8, 4.3))
        for label, (x, y) in series.items():
            ax.plot(
                x,
                y,
                label=label,
                color=COLORS.get(label.split()[0]),
                ls="--" if "validation" in label else "-",
                lw=1.35,
                marker="." if len(x) < 30 else None,
            )
        ax.set(xlabel=xlabel, ylabel=title)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8, ncol=2)
        save(fig, name)

    def heat(name, table, title):
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(table, cmap="Blues", vmin=0)
        ax.set_xticks(range(len(table.columns)), table.columns)
        ax.set_yticks(range(len(table.index)), table.index)
        for (i, j), v in np.ndenumerate(table.to_numpy()):
            if np.isfinite(v):
                ax.text(j, i, f"{v:.3g}", ha="center", va="center", color="white" if v > im.norm.vmax * 0.6 else "#132e44")
        ax.set_title(title)
        fig.colorbar(im, ax=ax)
        save(fig, name)

    sources = report["sources"]
    for key in ("loss", "head_lr", "encoder_lr", "percent", "contrastive", "queue", "negatives", "feature_grad_norm"):
        series = {}
        for a, s in sources.items():
            if key in ("contrastive", "queue", "negatives", "feature_grad_norm") and a != "B3":
                continue
            points = [(r["step"], r[key]) for r in s["history"] if r[key] is not None]
            if points:
                series[a] = tuple(zip(*points))
        lines("source_" + key, key.replace("_", " ").capitalize(), series, "Successful source update")
    for n in protocol()["source"]["quotas"]:
        series = {}
        for a, s in sources.items():
            points = [(r["step"], r["validation"][n]["score"]) for r in s["history"] if n in r.get("validation", {})]
            if points:
                series[a] = tuple(zip(*points))
        lines("source_validation_" + n, n + " validation macro F1", series, "Successful source update")
    if "A1" in sources:
        matrix = {
            r["stage"]: {s: v["score"] for s, v in r["validation"].items()} for r in sources["A1"]["history"] if r.get("endpoint")
        }
        heat("forgetting", pd.DataFrame(matrix).T, "Validation after each source")
    for keys in (
        ("train_loss", "val_loss"),
        ("val_macro_f1_birads",),
        ("val_macro_f1_density",),
        ("val_macro_f1_mean",),
        ("lr_head",),
        ("lr_backbone",),
    ):
        lines(
            "target_" + keys[0],
            keys[0].replace("_", " ").capitalize(),
            {
                a + (" validation" if k == "val_loss" else ""): ([r["epoch"] for r in h], [r[k] for r in h])
                for a, h in report["targets"].items()
                for k in keys
            },
            "VinDr epoch",
        )
    results = report["results"]
    for t, k in TASKS.items():
        labels = list("ABCDE"[:k]) if t == "density" else list(range(1, k + 1))
        for key in ("recall", "f1"):
            df = pd.DataFrame({a: r[t]["per_class"][key] for a, r in results.items()}, index=labels)
            ax = df.plot.bar(color=[COLORS[a] for a in results], rot=0, ylim=(0, 1), ylabel=key, xlabel=t)
            save(ax.figure, t + "_" + key)
        for a, r in results.items():
            for key in ("confusion_matrix", "normalized"):
                heat(
                    a + "_" + t + "_" + key,
                    pd.DataFrame(r[t][key], index=labels, columns=labels),
                    f"{a} · {t} · true rows, predicted columns",
                )
        curves = {"roc": {}, "pr": {}, "calibration": {}}
        for a in results:
            y, p = values(frames[a], t, k)
            for j in range(k + int(t == "birads")):
                label = f"{a} {labels[j]}" if j < k else a + " high"
                truth, score = (y == j, p[:, j]) if j < k else (y >= 3, p[:, 3:].sum(1))
                if truth.any() and not truth.all():
                    curves["roc"][label] = roc_curve(truth, score)[:2]
                    precision, recall, _ = precision_recall_curve(truth, score)
                    curves["pr"][label] = (recall, precision)
            curves["calibration"][a] = tuple(zip(*[(b["confidence"], b["accuracy"]) for b in results[a][t]["calibration"]]))
        for kind, ylabel, xlabel in (
            ("roc", "True positive rate", "False positive rate"),
            ("pr", "Precision", "Recall"),
            ("calibration", "Accuracy", "Confidence"),
        ):
            if kind == "calibration":
                lines(t + "_" + kind, ylabel, curves[kind], xlabel)
            else:
                for lab in [*labels, "high"]:
                    lines(
                        f"{t}_{kind}_{lab}",
                        ylabel + " · " + str(lab),
                        {k: v for k, v in curves[kind].items() if k.endswith(" " + str(lab))},
                        xlabel,
                    )
    for key in ("overall", "eval_gap"):
        data = {a: r[key] for a, r in results.items() if r[key] is not None}
        if data:
            ax = pd.Series(data).plot.bar(rot=0, color=[COLORS[a] for a in data], ylabel=key.replace("_", " "))
            save(ax.figure, key)
    fig, ax = plt.subplots()
    for a, r in results.items():
        ax.scatter(r["seconds"] / 3600, r["overall"], color=COLORS[a], label=a)
    ax.set(xlabel="Training and validation hours", ylabel="Overall score")
    ax.legend()
    save(fig, "time_performance")
    if report["history216"]:
        ax = pd.Series(
            {
                a: r["overall"]
                for a, r in (report["history216"] | results).items()
                if a in ("A1", "A2", "Sequential216", "Multi216")
            }
        ).plot.bar(rot=15, ylabel="Overall score")
        save(ax.figure, "budget")
    if report["contrasts"]:
        fig, ax = plt.subplots(figsize=(7, 5))
        for k, row in report["contrasts"].items():
            if row["overall"]["ci95"]:
                lo, hi = row["overall"]["ci95"]
                ax.plot([lo, hi], [k, k], color="#146c94")
                ax.scatter(row["overall"]["delta"], k, color="#c65728")
        ax.axvline(0, color="grey", ls="--")
        ax.set_xlabel("Paired change in overall score · nominal 95% interval")
        save(fig, "intervals")


def publish(root: Path, report, frames, runs, ev):
    root.mkdir(parents=True, exist_ok=True)

    def table(name, rows):
        save_json(rows, root / (name + ".json"))
        pd.json_normalize(to_jsonable(rows)).to_csv(root / (name + ".csv"), index=False)

    d = report["decision"]
    results = report["results"]
    table("validation", [dict(arm=a, **r) for a, r in results.items()])
    table(
        "per_class",
        [
            dict(
                arm=a,
                task=t,
                label=(str(i + 1) if t == "birads" else "ABCD"[i]),
                **{k: v[i] for k, v in r[t]["per_class"].items()},
            )
            for a, r in results.items()
            for t, num in TASKS.items()
            for i in range(num)
        ],
    )
    table("checks", [dict(arm=a, **v) for a, v in d["checks"].items()])
    table(
        "paired",
        [
            dict(
                comparison=k,
                metric=f,
                cluster=r["cluster"],
                p_overall=r["p"],
                holm_overall=r["holm"],
                primary=r["primary"],
                **r[f],
            )
            for k, r in report["contrasts"].items()
            for f in FIELDS
        ],
    )
    table("historical", [dict(arm=a, **r) for a, r in report["history216"].items()])
    table("source", [dict(arm=a, **r) for a, s in report["sources"].items() for r in s["history"]])
    table("target", [dict(arm=a, **r) for a, h in report["targets"].items() for r in h])
    table("trainability", [dict(arm=a, phase=k, **v) for a, s in report["sources"].items() for k, v in s["phases"].items()])
    table(
        "allocation",
        [
            dict(arm=a, **[x for x in s["history"] if x["source"] == n][-1])
            for a, s in report["sources"].items()
            for n in protocol()["source"]["quotas"]
        ],
    )
    table(
        "forgetting",
        [
            dict(stage=r["stage"], source=k, score=v["score"])
            for r in report["sources"].get("A1", {}).get("history", [])
            if r.get("endpoint")
            for k, v in r["validation"].items()
        ],
    )
    table(
        "registry",
        [
            dict(
                arm=a,
                backbone=report["backbone"],
                status="VERIFIED",
                best_epoch=r["best_epoch"],
                seconds=r["seconds"],
                weights=r["weights"],
                score=r["overall"],
            )
            for a, r in results.items()
        ],
    )
    table(
        "checkpoints",
        [
            dict(arm=a, part=p, **load_json(run.root / p / "complete.json")["files"])
            for a, run in runs.items()
            for p in ("source", "target")
            if (run.root / p / "complete.json").exists()
        ],
    )
    table("benchmark", [dict(arm=a, **run.record["benchmark"]) for a, run in runs.items() if run.record.get("benchmark")])
    table(
        "cost",
        [
            dict(arm=a, hours=r["seconds"] / 3600, units=r["seconds"] / 3600 * rate if rate else None)
            for a, r in results.items()
            for rate in [runs[a].record.get("benchmark", {}).get("units_per_hour") if a in runs else None]
        ],
    )
    table(
        "checkpoint_times",
        [
            dict(arm=a, part=part, **load_json(p))
            for a, r in runs.items()
            for part in ("source", "target")
            for p in sorted((r.root / part).glob("time-*.json"))
        ],
    )
    table("reproducibility", [dict(arm=a, **r.identity) for a, r in runs.items()])
    table("datasets", [report["summary"]])
    table("selection", [d])
    save_json(
        dict(
            report,
            design=protocol(report["precision"]),
            target=ev.snapshot.config["training"],
            commit=ev.commit,
            code=ev.code,
            official_test_used=False,
        ),
        root / "research.json",
    )
    figures(root, report, frames)
    lines = [
        "# SANVIA Stage 2B · " + report["backbone"],
        "",
        f"Decision **{d['winner']}**",
        "",
        f"The comparison uses seed 42, paired 384 px views, {report['precision'].upper()} and AdamW. A0 is direct transfer. A1 uses sequential supervision, A2 joint supervision, B2 selective unfreezing and B3 an auxiliary CMMD objective.",
        "Each adaptation uses 24 frozen and 576 adaptation updates. B2 opens the final stage at update 25 and a deeper tail at 217. VinDr uses four frozen epochs and up to twenty fine-tuning epochs.",
        f"Development has {report['summary']['training']} training and {report['summary']['validation']} validation breasts. See datasets.csv for identities and eligible counts, and research.json for schedules and fits.",
        "",
        "| Arm | Overall | Δ BI-RADS F1 | Δ density F1 | Δ overall 95% CI | Holm p | Hours | Failed guards |",
        "|---|---:|---:|---:|---|---:|---:|---|",
    ]
    for a in d["exploratory"]:
        r = results[a]
        stat = report["contrasts"].get(a + "-A0", {})
        delta = [r[t]["macro_f1"] - results["A0"][t]["macro_f1"] for t in TASKS]
        failed = ", ".join(k for k, v in d["checks"].get(a, {}).items() if not v)
        lines.append(
            f"| {a} | {r['overall']:.5f} | {delta[0]:+.5f} | {delta[1]:+.5f} | {stat.get('overall', {}).get('ci95', '—')} | {stat.get('holm', '—')} | {r['seconds'] / 3600:.2f} | {failed or '—'} |"
        )
    lines += [
        "",
        "Negative differences flag possible negative transfer even if the other task improves. Hours exclude cache construction and durable writes. A0 timings may come from different hardware.",
        "Intervals use 2,000 paired cluster draws, conditional on fitted models. See paired.csv for clustering, valid draws and exploratory contrasts. This single-seed validation selection cannot establish clinical validity, external performance or between-seed robustness. Source annotations and acquisition differ. High suspicion is a BI-RADS grouping.",
        "Retain ImageNet."
        if d["winner"] == NONE
        else "Finish all arms before selection."
        if d["winner"] == "INCOMPLETE"
        else "Review the gates and obtain separate approval for further confirmation.",
        "Historical comparisons require compatible pinned artifacts. Empty historical tables indicate unavailable evidence. The official test remains locked.",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n")
