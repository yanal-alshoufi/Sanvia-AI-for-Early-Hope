import numpy as np
import pandas as pd
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupKFold

from sanvia.stage2.stage1_artifacts import require
from sanvia.stage2b.analysis import FIELDS, TASKS, align, divide, holm, matrices, metrics, scores, values


def binary(a, b, score):
    tp, tn, fp, fn = [int(x.sum()) for x in (a & b, ~a & ~b, ~a & b, a & ~b)]
    valid = a.any() and not a.all()
    return dict(
        true_positives=tp,
        true_negatives=tn,
        positive_support=tp + fn,
        negative_support=tn + fp,
        sensitivity=divide(tp, tp + fn),
        specificity=divide(tn, tn + fp),
        precision=divide(tp, tp + fp),
        npv=divide(tn, tn + fn),
        f1=divide(2 * tp, 2 * tp + fp + fn),
        false_negatives=fn,
        false_positives=fp,
        auc=roc_auc_score(a, score) if valid else None,
        ap=average_precision_score(a, score) if valid else None,
        pr_auc=auc(*precision_recall_curve(a, score)[:2][::-1]) if valid else None,
    )


def evaluate(frame, calibrate=False):
    m = metrics(frame, {"birads": [2, 3, 4], "density": [0, 3]})
    for t, k in TASKS.items():
        y, p = values(frame, t, k)
        m[t]["ordinal_mae"] = np.abs(y - p.argmax(1)).mean()
    y, p = values(frame, "birads", 5)
    pred = p.argmax(1)
    score = p[:, 3:].sum(1)
    a = y >= 3
    m.update(
        severe=int((np.abs(y - pred) >= 2).sum()),
        birads_support=len(y),
        recall_counts={
            str(i + 1): dict(correct=int(((y == i) & (pred == i)).sum()), support=int((y == i).sum())) for i in (2, 3, 4)
        },
        recall3=m["birads"]["per_class"]["recall"][2],
        group=binary(a, pred >= 3, score),
        probability=binary(a, score >= 0.5, score),
        four_as_low=int(((y == 3) & (pred < 2)).sum()),
        five_as_low=int(((y == 4) & (pred < 2)).sum()),
    )
    if calibrate:
        groups = frame.loc[frame.birads_valid, "study_id"].to_numpy()
        selected = np.zeros_like(a)
        thresholds = []
        for train, test in GroupKFold(5).split(p, y, groups):
            require(len(np.unique(a[train])) == 2, "Insufficient fold support")
            precision, recall, threshold = precision_recall_curve(a[train], score[train])
            best = threshold[np.argmax((precision * recall / (precision + recall + 1e-12))[:-1])]
            thresholds.append(best)
            selected[test] = score[test] >= best
        m["threshold_oof"] = dict(binary(a, selected, score), thresholds=thresholds)
    return m


def flat(m):
    return dict(
        birads=m["birads"]["macro_f1"],
        density=m["density"]["macro_f1"],
        overall=m["overall"],
        severe=m["severe"],
        false_negatives=m["group"]["false_negatives"],
        **{k: m[k] for k in ("recall3", "recall4", "recall5")},
        **{k: m["group"][k] for k in ("sensitivity", "specificity")},
    )


def promote(candidate, base, policy, ratio, stable=True, integrity=True):
    delta = {k: candidate[k] - base[k] for k in flat_keys()}
    checks = dict(
        birads=delta["birads"] >= policy["gain"] - 1e-12,
        recall3=delta["recall3"] >= 0,
        recall5=delta["recall5"] >= 0,
        severe=candidate["severe"] <= base["severe"],
        false_negatives=candidate["false_negatives"] <= base["false_negatives"],
        recall4=delta["recall4"] >= 0,
        sensitivity=delta["sensitivity"] >= 0,
        specificity=delta["specificity"] >= -policy["specificity_drop"] - 1e-12,
        density=delta["density"] >= -policy["density_drop"] - 1e-12,
        cost=0 < ratio <= policy["max_cost_ratio"],
        stable=stable,
        integrity=integrity,
    )
    failed = [k for k, v in checks.items() if not v]
    review = stable and integrity and delta["sensitivity"] >= policy["review_sensitivity"] and delta["birads"] >= 0
    review = review or (
        checks["birads"] and stable and integrity and bool(set(failed) & {"recall3", "recall5", "severe", "false_negatives"})
    )
    return dict(
        decision="PROMOTE" if not failed else "REVIEW" if review else "HOLD", failed=failed, delta=delta, cost_ratio=ratio
    )


def flat_keys():
    return ("birads", "density", "recall3", "recall5", "recall4", "sensitivity", "specificity")


def endpoints(x):
    m = x[:, :25].reshape(-1, 5, 5)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.column_stack([scores(x), m[:, 2, 2] / m[:, 2].sum(1), m[:, :3, :3].sum((1, 2)) / m[:, :3].sum((1, 2))])


def paired(a, b, reps=2000, seed=42):
    a, b, idx, key = align(*(d.drop(columns="patient_id", errors="ignore") for d in (a, b)))
    x, y = [matrices(d, idx) for d in (a, b)]
    n = len(x)
    rng, swap = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    total = x.sum(0) + y.sum(0)
    effect = (endpoints(x.sum(0, keepdims=True)) - endpoints(y.sum(0, keepdims=True)))[0]
    boot, test = [], []
    primary = FIELDS.index("birads")
    for start in range(0, reps, 128):
        size = min(reps - start, 128)
        w = rng.multinomial(n, np.full(n, 1 / n), size=size).astype(float)
        boot.append(np.stack([endpoints(w @ x), endpoints(w @ y)], axis=1))
        left = swap.integers(2, size=(size, n)).astype(float) @ (x - y) + y.sum(0)
        test.extend((endpoints(left) - endpoints(total - left))[:, primary])
    result = dict(cluster=key, n_clusters=n, repetitions=reps, seed=seed, primary="birads")

    def interval(v):
        v = v[np.isfinite(v)]
        return dict(valid=len(v), ci95=np.quantile(v, [0.025, 0.975]).tolist() if len(v) else None)

    for field, est, (left, r) in zip((*FIELDS, "recall3", "specificity"), effect, np.concatenate(boot).T, strict=True):
        result[field] = dict(delta=est, **interval(left - r), candidate=interval(left), baseline=interval(r))
    result["p"] = (
        (1 + int((np.abs(test) >= abs(effect[primary]) - 1e-14).sum())) / (1 + reps)
        if np.isfinite(effect[primary]) and np.isfinite(test).all()
        else None
    )
    return result


def contrasts(pairs):
    tests = {k: paired(a, b) for k, (a, b) in pairs.items()}
    for confirmation in (True, False):
        family = {k: t for k, t in tests.items() if k.endswith(("-123", "-2026")) == confirmation}
        corrected = holm({k: t["p"] for k, t in family.items() if t["p"] is not None}, len(family))
        for k, t in family.items():
            t.update(holm_birads_p=corrected.get(k), family="confirmation" if confirmation else "exploratory")
    return tests


def seed_table(rows):
    return pd.DataFrame(rows).groupby("name")[list(flat_keys())].agg(["mean", "std", "count"])
