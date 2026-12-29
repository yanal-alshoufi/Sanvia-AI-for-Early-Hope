"""Grouped validation, historical mappings, cluster uncertainty and promotion."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve

from sanvia.evaluation.metrics import compute_task_metrics
from sanvia.stage2.stage1_artifacts import require
from sanvia.stage2b.analysis import holm
from sanvia.stage3.evaluation import binary

from .cohort import MAPPING


def posthoc(p):
    p = np.asarray(p, float)
    require(
        p.ndim == 2 and p.shape[1] == 5 and np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(1), 1, atol=1e-5),
        "Invalid five-class probabilities",
    )
    return np.array(MAPPING)[p.argmax(1)], p @ np.eye(3)[list(MAPPING)]


def from_counts(cm):
    cm = np.asarray(cm)
    tp = cm.diagonal(axis1=-2, axis2=-1)
    support = cm.sum(-1)
    den = support + cm.sum(-2)
    recall = np.divide(tp, support, out=np.full(tp.shape, np.nan), where=support > 0)
    f1 = np.divide(2 * tp, den, out=np.zeros(tp.shape), where=den > 0)
    return np.concatenate([f1.mean(-1, keepdims=True), recall], axis=-1)


def map_confusion(cm):
    a = np.eye(3, dtype=int)[list(MAPPING)]
    cm = a.T @ np.asarray(cm) @ a
    return dict(method="A", confusion_matrix=cm, macro_f1=from_counts(cm)[0], recall=from_counts(cm)[1:])


def task(y, p, curves=False):
    k = p.shape[1]
    require(
        len(y) > 0
        and np.isin(y, range(k)).all()
        and np.isfinite(p).all()
        and (p >= 0).all()
        and np.allclose(p.sum(1), 1, atol=1e-5),
        "Invalid validation probabilities",
    )
    pred = p.argmax(1)
    m = compute_task_metrics(y, pred, p, k)
    cm = np.array(m["confusion_matrix"])
    n = cm.sum(1)
    aps = []
    lines = {}
    for i in range(k):
        a = y == i
        if not a.any() or a.all():
            aps.append(None)
            continue
        aps.append(average_precision_score(a, p[:, i]))
        if curves:
            precision, recall, _ = precision_recall_curve(a, p[:, i])
            fpr, tpr, _ = roc_curve(a, p[:, i])
            lines[i] = dict(precision=precision, recall=recall, fpr=fpr, tpr=tpr)
    conf = p.max(1)
    bins = np.minimum(14, (conf * 15).astype(int))
    ece = sum(abs((conf[bins == j] - (pred == y)[bins == j]).sum()) for j in np.unique(bins)) / len(y)
    m["per_class"]["ap"] = aps
    m.update(
        balanced_accuracy=m["macro_recall"],
        weighted_f1=np.nansum(n * np.array(m["per_class"]["f1"])) / len(y),
        macro_ap=np.mean([a for a in aps if a is not None]) if any(a is not None for a in aps) else None,
        normalized=cm / n.clip(min=1)[:, None],
        ordinal_mae=np.abs(pred - y).mean(),
        brier=((p - np.eye(k)[y]) ** 2).sum(1).mean(),
        ece=ece,
        curves=lines,
    )
    return m


def evaluate(f, curves=False):
    m = {}
    for key, k in [("y3", 3), ("density", 4), ("y5", 5)]:
        if key + "_0" not in f:
            continue
        sub = f.loc[f[key] >= 0]
        y = sub[key].to_numpy(int)
        p = sub[[key + "_" + str(i) for i in range(k)]].to_numpy(float)
        m[key] = task(y, p, curves and key == "y3")
        pred = p.argmax(1)
        if key == "y3":
            original = sub.y5.to_numpy(int)
            require(
                np.isin(original, range(5)).all() and np.array_equal(y, np.array(MAPPING)[original]), "Original labels changed"
            )
            m.update(
                suspicious=binary(y == 2, pred == 2, p[:, 2]),
                nonroutine=binary(y > 0, pred > 0, p[:, 1:].sum(1)),
                suspicious_capture={
                    str(i + 1): float((pred[original == i] == 2).mean()) if (original == i).any() else None for i in (3, 4)
                },
                severe=int(((y == 2) & (pred == 0)).sum()),
                suspicious_to_followup=int(((y == 2) & (pred == 1)).sum()),
                followup_to_routine=int(((y == 1) & (pred == 0)).sum()),
                original_to_group={str(i + 1): np.bincount(pred[original == i], minlength=3) for i in range(5)},
            )
        elif key == "y5":
            _, agg = posthoc(p)
            m["posthoc_A"] = map_confusion(m[key]["confusion_matrix"])
            m["posthoc_B"] = task(np.array(MAPPING)[y], agg)
            direct = sub[["y3_0", "y3_1", "y3_2"]].to_numpy()
            m["head_disagreement"] = float((agg.argmax(1) != direct.argmax(1)).mean())
    m["overall"] = (m["y3"]["macro_f1"] + m["density"]["macro_f1"]) / 2
    return m


def historical(frame, validation):
    """Read only aligned validation predictions with a five-way probability vector."""
    require(set(validation.final_split) == {"validation"} and set(validation.official_split) == {"training"}, "Development only")
    ref = validation.set_index("sample_id", verify_integrity=True)
    f = frame.set_index("sample_id", verify_integrity=True)
    require(set(f.index) == set(ref.index), "Unknown historical IDs")
    f = f.loc[ref.index]
    require((f.study_id == ref.study_id).all(), "Changed studies")
    ok = ref.birads_5class >= 0
    if "birads_true" in f or "birads_valid" in f:
        require(
            f.birads_valid.eq(True).equals(ok) and (ref.birads_5class[ok] == f.birads_true[ok]).all(), "Historical target drift"
        )
    p = f.loc[ok, [f"birads_prob_{i}" for i in range(5)]].to_numpy()
    y = ref.birads_3class[ok].to_numpy()
    a, b = posthoc(p)
    if "birads_pred" in f:
        require(np.array_equal(f.birads_pred[ok], p.argmax(1)), "Historical decision mismatch")
    cm = np.bincount(y * 3 + a, minlength=9).reshape(3, 3)
    return dict(A=dict(confusion_matrix=cm, macro_f1=from_counts(cm)[0]), B=task(y, b), selection="historical post-hoc only")


def summary(m):
    return dict(
        birads3=m["y3"]["macro_f1"],
        density=m["density"]["macro_f1"],
        overall=m["overall"],
        followup=m["y3"]["per_class"]["recall"][1],
        sensitivity=m["suspicious"]["sensitivity"],
        specificity=m["suspicious"]["specificity"],
        severe=m["severe"],
        fn=m["suspicious"]["false_negatives"],
        fp=m["suspicious"]["false_positives"],
        **({"birads5": m["y5"]["macro_f1"]} if "y5" in m else {}),
    )


def promote(candidate, reference, policy, ratio, integrity=True, stable=True):
    keys = ["birads3", "density", "followup", "sensitivity", "specificity", "severe"]
    if not integrity or not stable or not all(np.isfinite(z.get(k, np.nan)) for z in (candidate, reference) for k in keys):
        return dict(decision="HOLD", failed=["integrity or stability"])
    d = {k: candidate[k] - reference[k] for k in keys}
    checks = dict(
        gain=d["birads3"] >= policy["gain"] - 1e-12,
        sensitivity=d["sensitivity"] >= 0,
        severe=d["severe"] <= 0,
        cost=0 < ratio <= policy["max_cost_ratio"],
        **{k: d[k] >= -policy[k + "_drop"] - 1e-12 for k in ("followup", "density", "specificity")},
    )
    failed = [k for k, v in checks.items() if not v]
    review = checks["cost"] and (checks["gain"] or (d["birads3"] >= 0 and d["sensitivity"] >= 0.05))
    return dict(decision="PROMOTE" if not failed else "REVIEW" if review else "HOLD", failed=failed, delta=d, ratio=ratio)


def paired(left, right, reps=2000, seed=42):
    """Cluster paired bootstrap and two-sided study-wise swap of the primary endpoint."""
    a, b = [f.set_index("sample_id", verify_integrity=True).sort_index() for f in (left, right)]
    require(
        a.index.equals(b.index) and a[["study_id", "y3", "y5", "density"]].equals(b[["study_id", "y3", "y5", "density"]]),
        "Unpaired validation",
    )
    keep = a.y3 >= 0
    ids, labels = pd.factorize(a.study_id[keep])
    n = len(labels)

    def mats(f):
        out = np.zeros((n, 9), int)
        pred = f.loc[keep, ["y3_0", "y3_1", "y3_2"]].to_numpy().argmax(1)
        np.add.at(out, (ids, 3 * f.y3[keep].to_numpy(int) + pred), 1)
        return out

    x, y = mats(a), mats(b)

    def score(a):
        a = a.reshape(-1, 3, 3)
        v = from_counts(a)
        v[~np.isfinite(v).all(axis=1), 0] = np.nan
        return v

    delta = (score(x.sum(0)) - score(y.sum(0)))[0]
    rng = np.random.default_rng(seed)
    boot = []
    swap = []
    for start in range(0, reps, 128):
        k = min(128, reps - start)
        draws = rng.multinomial(n, np.ones(n) / n, size=k)
        boot.append(score(draws @ x) - score(draws @ y))
        left = y.sum(0) + rng.integers(0, 2, (k, n)) @ (x - y)
        swap.extend((score(left) - score((x + y).sum(0) - left))[:, 0])
    out = dict(studies=n, repetitions=reps, seed=seed)
    for name, d, dist in zip(("macro_f1", "routine", "followup", "suspicious"), delta, np.concatenate(boot).T, strict=True):
        dist = dist[np.isfinite(dist)]
        out[name] = dict(delta=d, valid=len(dist), ci95=np.quantile(dist, [0.025, 0.975]) if len(dist) else None)
    out["p"] = (1 + sum(np.abs(swap) >= abs(delta[0]) - 1e-12)) / (reps + 1) if np.isfinite(delta[0]) else None
    return out


def correct(contrasts):
    ps = {k: v["p"] for k, v in contrasts.items() if v.get("p") is not None}
    return holm(ps, len(contrasts))
