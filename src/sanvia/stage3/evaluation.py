import numpy as np
import pandas as pd
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupKFold

from sanvia.stage2.stage1_artifacts import require
from sanvia.stage2b.analysis import TASKS, divide, holm, metrics, paired, values


def binary(a, b, score):
    tp, tn, fp, fn = [int(x.sum()) for x in (a & b, ~a & ~b, ~a & b, a & ~b)]
    valid = a.any() and not a.all()
    return dict(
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
        **{k: m[k] for k in ("recall3", "recall4", "recall5")},
        **{k: m["group"][k] for k in ("sensitivity", "specificity")},
    )


def promote(candidate, base, policy, ratio, stable=True, integrity=True):
    delta = {k: candidate[k] - base[k] for k in flat_keys()}
    checks = dict(
        birads=delta["birads"] >= policy["gain"] - 1e-12,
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
    return dict(
        decision="PROMOTE" if not failed else "REVIEW" if review else "HOLD", failed=failed, delta=delta, cost_ratio=ratio
    )


def flat_keys():
    return ("birads", "density", "recall4", "sensitivity", "specificity")


def contrasts(pairs):
    tests = {k: paired(a, b, reps=2000, seed=42) for k, (a, b) in pairs.items()}
    corrected = holm({k: t["p"] for k, t in tests.items() if t["p"] is not None}, len(tests))
    for k, t in tests.items():
        t["holm_overall_p"] = corrected.get(k)
    return tests


def seed_table(rows):
    return pd.DataFrame(rows).groupby("name")[list(flat_keys())].agg(["mean", "std", "count"])
