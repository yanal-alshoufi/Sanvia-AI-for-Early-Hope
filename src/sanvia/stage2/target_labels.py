"""Resolve repeated VinDr studies within a verified V2 development scan."""

from __future__ import annotations

from collections import Counter, defaultdict

from sanvia.stage2.stage1_artifacts import require

TASKS = ("birads", "density")
SPLITS = ("train", "validation")


def class_counts(rows):
    return {
        split: {
            task: dict(Counter(r[f"{task}_original"] for r in rows if r["final_split"] == split and r[f"{task}_valid"] == "True"))
            for task in TASKS
        }
        for split in SPLITS
    }


def _matched_studies(rows, development):
    """Restrict automatic decisions to unambiguous pairs, with matching view and laterality."""
    studies = defaultdict(dict)
    buckets = defaultdict(list)
    for row in rows:
        split = row["final_split"]
        if split == "official_test":
            continue
        sid, side = row["study_id"], row["laterality"]
        require(split in SPLITS and side in ("L", "R") and side not in studies[sid], "Invalid breast identity")
        studies[sid][side] = row
        for view in ("cc", "mlo"):
            info = development[row[f"{view}_image_relpath"]]
            for kind in ("sha256", "decoded_sha256"):
                buckets[kind, info[kind]].append((sid, split, side, view))

    matches = defaultdict(set)
    for group in buckets.values():
        if len(group) == 1:
            continue
        require(len(group) == 2, "Multi-study duplicate requires review")
        (a, *left), (b, *right) = sorted(group)
        require(a != b and left == right, "Duplicate crosses partition, side or view, or repeats within study")
        matches[a, b].add(tuple(left[1:]))
    used = set()
    for (a, b), shared in sorted(matches.items()):
        require(not used.intersection((a, b)), "Overlapping duplicate studies require review")
        used.update((a, b))
        require(studies[a].keys() == studies[b].keys(), "Mismatched breast coverage requires review")
        # All views, or the reviewed bilateral pattern with one alternate exposure.
        require(len(shared) == 2 * len(studies[a]) or len(shared) == 3, "Isolated projection overlap requires review")
        yield (a, b), shared, studies


def reconcile(rows, development, age_enabled):
    """Return new rows and a small decision log. Never change input rows or choose a more severe label."""
    changes, decisions = {}, []
    for ids, shared, studies in _matched_studies(rows, development):
        ages = {}
        for sid in ids:
            values = {r["age"] for r in studies[sid].values()}
            require(len(values) == 1, "Inconsistent study age")
            ages[sid] = values.pop() if age_enabled else ""
        require(len({float(v) for v in ages.values() if v}) <= 1, "Conflicting observed ages require review")
        keep, drop = sorted(ids, key=lambda sid: (not ages[sid], sid))
        decision = dict(study=keep, duplicate=drop, matching_views=sorted(f"{s}-{v}" for s, v in shared), breasts=[])
        for side in sorted(studies[keep]):
            left, right = studies[keep][side], studies[drop][side]
            masked = []
            row = left.copy()
            for task in TASKS:
                valid, label = f"{task}_valid", f"{task}_encoded"
                if left[valid] != "True" or right[valid] != "True" or left[label] != right[label]:
                    masked.append(task)
                    row[valid] = "False"
                    row[label] = ""
                    row[f"{task}_original"] = ""
            remove = len(masked) == len(TASKS)
            changes[left["sample_id"]] = None if remove else row
            changes[right["sample_id"]] = None
            decision["breasts"].append(
                dict(side=side, sample=left["sample_id"], duplicate=right["sample_id"], masked=masked, removed=remove)
            )
        decisions.append(decision)
    result = [changes.get(r["sample_id"], r) for r in rows]
    result = [r for r in result if r is not None]
    require(not any(_matched_studies(result, development)), "Repeated projections after reconciliation")
    return result, decisions
