"""Validation diagnostics, cluster-paired inference and locked decision gates."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from sanvia.evaluation.metrics import compute_task_metrics
from sanvia.stage2.stage1_artifacts import require

from .config import ARMS, NONE, protocol

TASKS = {"birads": 5, "density": 4}
FIELDS = ("overall", "birads", "density", "qwk", "recall4", "recall5", "sensitivity")


def divide(a, b):
    return float(a / b) if b else np.nan


def values(frame, t, k):
    d = frame.loc[frame[t + "_valid"]]
    y = d[t + "_true"].to_numpy(int)
    p = d[[f"{t}_prob_{i}" for i in range(k)]].to_numpy(float)
    require(
        np.isfinite(p).all()
        and np.all((p >= 0) & (p <= 1))
        and np.allclose(p.sum(1), 1, atol=1e-6, rtol=0)
        and np.array_equal(p.argmax(1), d[t + "_pred"])
        and ((y >= 0) & (y < k)).all(),
        "Invalid prediction rows",
    )
    return y, p


def metrics(frame, minority):
    result = {}
    for t, k in TASKS.items():
        y, p = values(frame, t, k)
        require(len(y) > 0, "Task missing entirely")
        pred = p.argmax(1)
        m = compute_task_metrics(y, pred, p, k)
        cm = np.array(m["confusion_matrix"])
        count = cm.sum(1)
        per = m["per_class"]
        ap = [average_precision_score(y == i, p[:, i]) if 0 < count[i] < len(y) else np.nan for i in range(k)]
        per["ap"] = ap
        confidence = p.max(1)
        bins = np.minimum(14, (confidence * 15).astype(int))
        calibration = []
        for b in np.unique(bins):
            mask = bins == b
            calibration.append(
                dict(n=int(mask.sum()), accuracy=float((pred[mask] == y[mask]).mean()), confidence=float(confidence[mask].mean()))
            )
        m.update(
            balanced_accuracy=m["macro_recall"],
            weighted_f1=np.nansum(count * np.array(per["f1"])) / len(y),
            normalized=np.divide(cm, count[:, None], where=count[:, None] > 0, out=np.full((k, k), np.nan)),
            macro_ap=np.nanmean(ap) if np.isfinite(ap).any() else np.nan,
            nll=-np.log(np.maximum(1e-15, p[np.arange(len(y)), y])).mean(),
            brier=((p - np.eye(k)[y]) ** 2).sum(1).mean(),
            calibration=calibration,
            ece=sum(c["n"] * abs(c["accuracy"] - c["confidence"]) for c in calibration) / len(y),
            minority_recall=np.mean([per["recall"][j] for j in minority[t]]),
        )
        result[t] = m
        if t == "birads":
            a, b = y >= 3, pred >= 3
            tp, tn, fp, fn = [int(x.sum()) for x in (a & b, ~a & ~b, ~a & b, a & ~b)]
            score = p[:, 3:].sum(1)
            result["group"] = dict(
                sensitivity=divide(tp, tp + fn),
                specificity=divide(tn, tn + fp),
                precision=divide(tp, tp + fp),
                npv=divide(tn, tn + fn),
                f1=divide(2 * tp, 2 * tp + fp + fn) if tp + fn else np.nan,
                auc=roc_auc_score(a, score) if a.any() and not a.all() else np.nan,
                ap=average_precision_score(a, score) if a.any() and not a.all() else np.nan,
            )
            result.update(recall4=per["recall"][3], recall5=per["recall"][4])
    result["overall"] = sum(result[t]["macro_f1"] for t in TASKS) / 2
    return result


def align(a, b):
    a, b = [x.set_index("sample_id", verify_integrity=True).sort_index() for x in (a, b)]
    key = "patient_id" if "patient_id" in a or "patient_id" in b else "study_id"
    require(
        a.index.equals(b.index)
        and a.study_id.equals(b.study_id)
        and key in a
        and key in b
        and a[key].equals(b[key])
        and a[key].notna().all()
        and (a[key] != "").all(),
        "Cluster alignment mismatch",
    )
    for t in TASKS:
        mask = a[t + "_valid"]
        require(
            mask.dtype == bool
            and mask.equals(b[t + "_valid"])
            and np.array_equal(a.loc[mask, t + "_true"], b.loc[mask, t + "_true"]),
            "Truth alignment mismatch",
        )
    return a, b, pd.factorize(a[key])[0], key


def matrices(frame, clusters):
    out = []
    for task, k in TASKS.items():
        mask = frame[task + "_valid"].to_numpy()
        ids = clusters[mask]
        y = frame.loc[mask, task + "_true"].to_numpy(int)
        p = frame.loc[mask, task + "_pred"].to_numpy(int)
        x = np.zeros((clusters.max() + 1, k * k), dtype=np.int32)
        np.add.at(x, (ids, k * y + p), 1)
        out.append(x)
    return np.concatenate(out, axis=1)


def scores(counts):
    f = []
    with np.errstate(divide="ignore", invalid="ignore"):
        for x, k in zip(np.split(counts, [25], axis=1), (5, 4)):
            m = x.reshape(-1, k, k)
            n = m.sum(2)
            p = m.sum(1)
            tp = m.diagonal(axis1=1, axis2=2)
            # Fixed labels. Omit replicates without all classes from F1 intervals.
            f.append(np.where((n > 0).all(1), (2 * tp / (n + p)).mean(1), np.nan))
            if k == 5:
                w = (np.arange(k)[:, None] - np.arange(k)) ** 2
                qwk = 1 - (m * w).sum((1, 2)) * n.sum(1) / ((n @ w) * p).sum(1)
                recall = tp / n
                high = m[:, 3:, 3:].sum((1, 2)) / n[:, 3:].sum(1)
    return np.column_stack(((f[0] + f[1]) / 2, *f, qwk, recall[:, 3], recall[:, 4], high))


def paired(a, b, reps=2000, seed=42):
    a, b, idx, key = align(a, b)
    x, y = [matrices(d, idx) for d in (a, b)]
    n = len(x)
    rng, swap = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    total = x.sum(0, keepdims=True) + y.sum(0, keepdims=True)
    effect = (scores(x.sum(0, keepdims=True)) - scores(y.sum(0, keepdims=True)))[0]
    boot, test = [], []
    for i in range(0, reps, 128):
        size = min(reps - i, 128)
        w = rng.multinomial(n, np.full(n, 1 / n), size=size).astype(float)
        boot.append(scores(w @ x) - scores(w @ y))
        # Exchange whole clusters between methods under the paired null.
        left = swap.integers(2, size=(size, n)).astype(float) @ (x - y) + y.sum(0)
        test.extend((scores(left) - scores(total - left))[:, 0])
    result = dict(cluster=key, n_clusters=n, repetitions=reps, seed=seed)
    for field, est, dist in zip(FIELDS, effect, np.concatenate(boot).T):
        v = dist[np.isfinite(dist)]
        result[field] = dict(delta=est, valid=len(v), ci95=np.quantile(v, [0.025, 0.975]).tolist() if len(v) else None)
    result["p"] = (
        (1 + int((np.abs(test) >= abs(effect[0]) - 1e-14).sum())) / (1 + reps)
        if np.isfinite(effect[0]) and np.isfinite(test).all()
        else None
    )
    return result


def holm(pvalues, family):
    previous = 0
    result = {}
    for i, (k, p) in enumerate(sorted(pvalues.items(), key=lambda x: x[1])):
        previous = max(previous, min(1.0, p * (family - i)))
        result[k] = previous
    return result


def decide(results, contrasts, proof, expected=ARMS, policy=None):
    c = policy or protocol()["selection"]
    base = results["A0"]
    best = max(m["birads"]["macro_f1"] for m in results.values())
    checks = {}
    for arm in expected:
        if arm not in results:
            checks[arm] = {"complete": False}
            continue
        m = results[arm]
        stat = contrasts[arm + "-A0"]
        ci = stat["overall"]["ci95"]
        d = dict(
            gain=m["overall"] - base["overall"] >= c["min_gain"] - 1e-12,
            recall4=m["recall4"] >= base["recall4"],
            sensitivity=m["group"]["sensitivity"] >= base["group"]["sensitivity"],
            gap=max(m["eval_gap"], m["gap"]) <= c["max_overfit_gap"],
            fraction=m["birads"]["macro_f1"] >= c["min_birads_fraction_of_best"] * best,
            positive_interval=bool(ci and ci[0] > 0),
            holm=stat.get("holm") is not None and stat["holm"] < c["alpha"],
            integrity=proof[arm]["integrity"],
            artifacts=proof[arm]["artifacts"],
            budget=proof[arm]["budget"],
            target=proof[arm]["target"],
        )
        for task in TASKS:
            for metric, limit in (("macro_f1", "task"), ("qwk", "qwk"), ("minority_recall", "minority_recall")):
                d[task + "_" + metric] = m[task][metric] - base[task][metric] >= -c["max_" + limit + "_regression"] - 1e-12
        checks[arm] = {k: bool(v) for k, v in d.items()}

    def rank(a):
        m = results[a]
        return (-m["overall"], -m["birads"]["macro_f1"], -m["birads"]["qwk"], -m["group"]["sensitivity"], m["seconds"])

    order = sorted(results, key=rank)
    eligible = [a for a in order if a in checks and all(checks[a].values())]
    complete = set(expected) <= set(results)
    return dict(
        winner=(eligible[0] if eligible else NONE) if complete else "INCOMPLETE", checks=checks, exploratory=order, policy=c
    )


def compare(frames, expected=ARMS):
    c = protocol()["selection"]
    comparisons = [(a, "A0") for a in expected] + [
        ("A1", "A2"),
        ("B2", "A2"),
        ("B3", "A2"),
        ("B2", "B3"),
        ("A1", "Sequential216"),
        ("A2", "Multi216"),
    ]
    results = {
        a + "-" + b: paired(frames[a], frames[b], c["repetitions"], c["seed"])
        for a, b in comparisons
        if a in frames and b in frames
    }
    adj = holm({k: v["p"] for k, v in results.items() if k.endswith("-A0") and v["p"] is not None}, len(expected))
    for k, v in results.items():
        v.update(holm=adj.get(k), primary=k.endswith("-A0"))
    return results
