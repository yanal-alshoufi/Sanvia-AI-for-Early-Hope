"""Encoding and effective updates on the reviewed development rows only."""

from collections import Counter
from math import ceil

import numpy as np
import pandas as pd

from sanvia.stage2.stage1_artifacts import require
from sanvia.stage3.config import digest
from sanvia.stage3.integrity import reviewed, validate

MAPPING = (0, 0, 1, 2, 2)
NAMES = ("Routine / Negative–Benign", "Probably Benign / Short-Interval Follow-up", "Suspicious / Highly Suspicious")
EXPECTED = {
    "train": ([4258, 1469, 298, 229, 54, 8], [5727, 298, 283, 8], [30, 591, 4828, 862, 5]),
    "validation": ([1061, 368, 71, 58, 13, 0], [1429, 71, 71, 0], [10, 144, 1202, 214, 1]),
}


def encode(frame):
    f = frame.copy()
    for t, k, new in [("birads", 5, "birads_5class"), ("density", 4, "density_4class")]:
        val = pd.to_numeric(f[t + "_encoded"], errors="coerce")
        mask = f[t + "_valid"].eq(True).fillna(False) & val.isin(range(k))
        f[new] = val.where(mask, -1).fillna(-1).astype("int64")
    if "birads_original" not in f:
        f["birads_original"] = (f.birads_5class + 1).where(f.birads_5class >= 0).astype("Int64")
    f["birads_3class"] = f.birads_5class.map(dict(enumerate(MAPPING))).fillna(-1).astype("int64")
    return f


def counts(y, k):
    v = np.asarray(y)
    require(np.isin(v, range(-1, k)).all(), "Invalid encoded class")
    return np.bincount(v[v >= 0], minlength=k)


def distribution(frame, part, strict=True):
    require(
        part in EXPECTED and set(frame.final_split) == {part} and set(frame.official_split) == {"training"}, "Development only"
    )
    report = {}
    n = 0
    for col, k in [("birads_5class", 5), ("birads_3class", 3), ("density_4class", 4)]:
        y = frame[col].to_numpy()
        vs = counts(y, k).tolist() + [int((y < 0).sum())]
        if strict:
            require(vs == EXPECTED[part][n], f"{part} {col} including masked: {vs} expected {EXPECTED[part][n]}")
        report[col] = vs
        if k != 4:
            joint = np.zeros((k + 1, 5), int)
            np.add.at(joint, (y, frame.density_4class.to_numpy()), 1)
            report[col + "_by_density"] = joint.tolist()
        n += 1
    return dict(studies=frame.study_id.nunique(), breasts=len(frame), images=2 * len(frame), **report)


def load(drive):
    td = reviewed(drive)
    validate(td)
    report = {}
    for part, attr in [("train", "train_df"), ("validation", "val_df")]:
        f = encode(getattr(td, attr))
        report[part] = distribution(f, part)
        setattr(td, attr, f)
    require(set(td.train_df.study_id).isdisjoint(td.val_df.study_id), "Study leakage")
    return td, report


def weights(n, method="sqrt", beta=0.999):
    n = np.asarray(n, dtype=np.float64)
    require(np.isfinite(n).all() and (n >= 0).all() and n.sum() > 0 and 0 <= beta < 1, "Invalid training counts or beta")
    x = n.clip(min=1)
    if method == "sqrt":
        w = x**-0.5
    elif method == "effective" and beta:
        w = (1 - beta) / (-np.expm1(x * np.log(beta)))
    else:
        require(method in ("none", "effective"), "Unknown weighting")
        w = np.ones_like(x)
    w[n == 0] = 0
    return w * (n.sum() / np.dot(n, w))


def fit(frame, c):
    require(set(frame.final_split) == {"train"} and set(frame.official_split) == {"training"}, "Fit on training only")
    out = {}
    for key, col, k in [("y3", "birads_3class", 3), ("y5", "birads_5class", 5), ("density", "density_4class", 4)]:
        n = counts(frame[col], k)
        method = (
            c["density_loss"]
            if key == "density"
            else "sqrt"
            if key == "y5" and c.get("task") == "T3"
            else {"G2": "sqrt", "G3": "effective"}.get(c["balance"], "none")
        )
        out[key] = weights(n, method, c["beta"]).tolist()
        if key != "density":
            require((n > 0).all(), "Training prior requires all BI-RADS classes")
            out[key + "_prior"] = (n / n.sum()).tolist()
    return out


def batches(frame, seed, epoch, mode="G1", size=16, repeat=0.25):
    """Return lists of (position, draw). Minority classes rotate over shuffled slots."""
    require(set(frame.final_split) == {"train"} and size >= 2 and 0 <= repeat <= 0.5, "Unsafe sampling")
    y = frame.birads_3class.to_numpy()
    study = frame.study_id.to_numpy()
    rng = np.random.default_rng([seed, epoch, 810])
    ids = list(map(int, rng.permutation(len(y)))) if mode == "G0" else list(range(len(y)))
    if mode == "G5":
        used = set()
        for k in (1, 2):
            group = rng.permutation(np.flatnonzero(y == k))
            left = int(len(group) * repeat)
            for i in group:
                if not left:
                    break
                if study[i] not in used:
                    ids.append(int(i))
                    used.add(study[i])
                    left -= 1
    draws = [(i, int(j >= len(y))) for j, i in enumerate(ids)]
    if mode == "G0":
        return [draws[i : i + size] for i in range(0, len(ids), size)]
    n = ceil(len(ids) / size)
    slots = [[] for _ in range(n)]
    cap = [size] * (n - 1) + [len(ids) - (n - 1) * size]

    def free(j, x):
        return len(slots[j]) < cap[j] and all(study[x[0]] != study[z[0]] for z in slots[j])

    cycle = rng.permutation(n)
    pos = 0
    for k in rng.permutation([1, 2]):
        pool = [x for x in draws if y[x[0]] == k]
        rng.shuffle(pool)
        for x in pool:
            for offset in range(n):
                j = cycle[(pos + offset) % n]
                if free(j, x) and all(y[z[0]] != k for z in slots[j]):
                    break
            else:
                j = next((a for a in cycle if free(a, x)), next(a for a in cycle if len(slots[a]) < cap[a]))
            slots[j].append(x)
            pos += 1
    rest = [x for x in draws if y[x[0]] <= 0]
    rng.shuffle(rest)
    targets = [j for j in range(n) for _ in range(cap[j] - len(slots[j]))]
    rng.shuffle(targets)
    for x, j in zip(rest, targets, strict=True):
        if not free(j, x):
            # Exchange an ordinary record, preserving minority quotas and final size.
            for h in rng.permutation(n):
                if any(study[z[0]] == study[x[0]] for z in slots[h]):
                    continue
                q = next((a for a, z in enumerate(slots[h]) if y[z[0]] <= 0 and free(j, z)), None)
                if q is not None:
                    slots[h][q], x = x, slots[h][q]
                    break
        slots[j].append(x)
    for slot in slots:
        rng.shuffle(slot)
    return slots


def exposure(f, groups):
    flat = [i for group in groups for i, _ in group]
    require(set(flat) == set(range(len(f))), "Dropped samples")
    y = f.birads_3class.to_numpy()
    u = f.study_id.to_numpy()
    seen = [{y[i] for i, _ in g} for g in groups]
    repeated = Counter(u[i] for g in groups for i, d in g if d)
    return dict(
        steps=len(groups),
        unique=len(set(flat)),
        repeats=len(flat) - len(f),
        last=len(groups[-1]),
        repeat_histogram=dict(Counter(repeated.values())),
        no_minority=sum(not s.intersection((1, 2)) for s in seen),
        followup=sum(1 in s for s in seen),
        suspicious=sum(2 in s for s in seen),
        study_collisions=sum(len(g) - len({u[i] for i, _ in g}) for g in groups),
        density=counts(f.density_4class.to_numpy()[flat], 4).tolist(),
        classes=counts(y[flat], 3).tolist(),
        order_hash=digest(groups),
    )


def simulate(f, epochs=14, size=16):
    rows = []
    for seed in (42, 123, 2026):
        for epoch in range(1, epochs + 1):
            for mode in ("G0", "G1"):
                d = exposure(f, batches(f, seed, epoch, mode, size))
                require(not d["repeats"] and d["steps"] == ceil(len(f) / size), "Invalid epoch")
                if mode == "G1" and len(f) == 6316 and size == 16:
                    require(
                        [d[k] for k in ("no_minority", "followup", "suspicious", "study_collisions")] == [0, 298, 283, 0],
                        "Study or class distribution failure",
                    )
                rows.append(dict(seed=seed, epoch=epoch, mode=mode, **d))
    return rows


class MicroBatches:
    def __init__(self, frame, c):
        self.frame, self.c, self.epoch = frame, c, 1

    def groups(self):
        c = self.c
        return batches(self.frame, c["seed"], self.epoch, c["balance"], c["effective"], c["repeat_fraction"])

    def __iter__(self):
        m = self.c["physical"]
        for group in self.groups():
            for i in range(0, len(group), m):
                yield [(pos, draw, self.epoch) for pos, draw in group[i : i + m]]

    def __len__(self):
        return sum(ceil(len(g) / self.c["physical"]) for g in self.groups())
