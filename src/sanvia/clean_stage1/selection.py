"""Predeclared, validation-only near-leader selection and paired study resampling."""

from __future__ import annotations

import math
from itertools import product

import numpy as np
import pandas as pd

from sanvia.stage2.stage1_artifacts import require

SEEDS = (42, 123, 2026)
TASKS = {"birads": 5, "density": 4}
POLICY = dict(margin=0.02, birads_fraction=0.85, max_gap=0.30, bootstrap_draws=2000, bootstrap_seed=2026)
EPS = 1e-12


def shortlist(records, names, seeds=SEEDS):
    """Rank full-precision means. A failed guard can never be rescued by rank."""
    index = {(r["backbone"], r["seed"]): r for r in records}
    require(len(records) == len(index) and set(index) == set(product(names, seeds)), "Incomplete or duplicate result matrix")
    require(len({r["protocol"] for r in records}) == 1, "Mixed protocols")
    rows = []
    for name in names:
        group = [index[name, s] for s in seeds]
        scores = np.array([[r["birads"], r["density"]] for r in group], dtype=float)
        gaps = np.array([r["gap"] for r in group], dtype=float)
        require(
            np.isfinite(scores).all() and (scores >= 0).all() and (scores <= 1).all() and np.isfinite(gaps).all(),
            "Invalid metrics",
        )
        means = scores.mean(axis=1)
        rows.append(
            dict(
                backbone=name,
                score=float(means.mean()),
                sd=float(means.std(ddof=1)),
                birads=float(scores[:, 0].mean()),
                density=float(scores[:, 1].mean()),
                max_gap=float(gaps.max()),
            )
        )
    rows.sort(key=lambda r: (-r["score"], r["backbone"]))
    floor = POLICY["birads_fraction"] * max(r["birads"] for r in rows)
    for row in rows:
        row["reasons"] = []
        if row["birads"] + EPS < floor:
            row["reasons"].append("weak_birads")
        if row["max_gap"] > POLICY["max_gap"] + EPS:
            row["reasons"].append("overfit")
    eligible = [r for r in rows if not r["reasons"]]
    leader = eligible[0] if eligible else None
    for r in rows:
        r["eligible"] = not r["reasons"]
        r["distance"] = leader["score"] - r["score"] if leader and r["eligible"] else None
        if r["eligible"] and r["distance"] > POLICY["margin"] + EPS:
            r["reasons"].append("outside_margin")
        r["selected"] = not r["reasons"]

    def near(delta):
        return [r["backbone"] for r in eligible if r["distance"] <= delta + EPS]

    return dict(
        policy=POLICY,
        leader=leader["backbone"] if leader else None,
        selected=near(POLICY["margin"]),
        status="complete" if leader else "blocked_no_eligible_model",
        birads_floor=floor,
        sensitivity={str(x): near(x) for x in (0.01, 0.02, 0.03)},
        ranking=rows,
    )


def paired_scores(validation, frames, draws, seed):
    """Paired percentile bootstrap across studies. Keep seeds fixed and average scores, never logits."""
    require(validation.sample_id.is_unique and validation.study_id.notna().all(), "Invalid validation identities")
    labels = validation.set_index("sample_id").sort_index()
    groups, unique = pd.factorize(labels.study_id, sort=True)
    require(len(unique) > 0 and draws > 0, "Missing study clusters")
    # Draw the same multiplicities for all models, tasks and seeds.
    rng = np.random.default_rng(seed)
    n = len(unique)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=draws).astype(np.float64)
    point = {}
    samples = {}
    for key, frame in frames.items():
        f = frame.set_index("sample_id", verify_integrity=True).sort_index()
        require(f.index.equals(labels.index) and f.study_id.equals(labels.study_id), "Mismatched validation studies")
        tasks = []
        for task, width in TASKS.items():
            mask = labels[task + "_valid"]
            require(f[task + "_valid"].equals(mask) and mask.any(), "Mismatched masks")
            truth = labels.loc[mask, task + "_encoded"].to_numpy()
            pred = f.loc[mask, task + "_pred"].to_numpy()
            require(
                np.array_equal(truth, f.loc[mask, task + "_true"])
                and np.isin(pred, np.arange(width)).all()
                and np.isin(truth, np.arange(width)).all(),
                "Invalid labels or predictions",
            )
            # One row per study and class for TP, true support and predicted support.
            bins = np.arange(width)
            t = truth[:, None] == bins
            p = pred[:, None] == bins
            stats = np.zeros((n, 3 * width))
            np.add.at(stats, groups[mask.to_numpy()], np.hstack((t & p, t, p)))
            tp, support, guesses = np.split(np.vstack([stats.sum(0), weights @ stats]), 3, axis=1)
            valid = support > 0
            f1 = 2 * tp / np.maximum(support + guesses, 1)
            tasks.append((f1 * valid).sum(1) / np.maximum(valid.sum(1), 1))
            require(valid.any(1).all(), "Bootstrap replicate lacks valid labels")
        point[key] = [float(x[0]) for x in tasks]
        samples[key] = np.mean(tasks, axis=0)[1:]
    return point, samples


def compare(records, validation, frames, names):
    result = shortlist(records, names)
    require(set(frames) == set(product(names, SEEDS)), "Missing paired predictions")
    point, samples = paired_scores(validation, frames, POLICY["bootstrap_draws"], POLICY["bootstrap_seed"])
    for row in records:
        key = row["backbone"], row["seed"]
        require(
            all(math.isclose(expected, row[task], abs_tol=EPS) for task, expected in zip(TASKS, point[key])),
            "Reported F1 differs from predictions",
        )
    dist = {name: np.mean([samples[name, s] for s in SEEDS], axis=0) for name in names}
    for row in result["ranking"]:
        v = dist[row["backbone"]]
        row["score_ci95"] = np.quantile(v, [0.025, 0.975]).tolist()
        if result["leader"]:
            row["leader_minus_model_ci95"] = np.quantile(dist[result["leader"]] - v, [0.025, 0.975]).tolist()
    return result
