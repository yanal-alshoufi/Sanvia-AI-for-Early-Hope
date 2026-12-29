"""Selection ledger. Completed runs are immutable within a protocol."""

import numpy as np
import pandas as pd

from sanvia.stage2.stage1_artifacts import require
from sanvia.stage3.config import digest
from sanvia.utils.io import load_json

from .evaluation import correct, paired, promote, summary
from .registry import EXPS, SCREEN, G, comparable, dependencies, plan
from .training import done


def records(archive, local, protocol):
    out = {}
    for file in (archive / "experiments" / protocol).glob("*/*/complete.json"):
        root = file.parent
        ident = load_json(root / "identity.json")
        c = ident["config"]
        key = (c["name"], c["seed"])
        require(
            ident["protocol"] == protocol
            and root.parent.name == key[0]
            and root.name == str(key[1])
            and ident["official_test_used"] is False,
            "Wrong protocol",
        )
        require(done(root, ident), "Incomplete receipt")
        m = load_json(root / "metrics.json")
        require(m["selection"] == "birads3" and m["official_test_used"] is False, "Invalid endpoint")
        cost = load_json(root / "resources.json")
        path = None
        for p in (local / root.relative_to(archive), root):
            if (p / "complete.json").exists():
                meta = load_json(p / "complete.json")
                if "predictions.csv" in meta["files"] and done(p, ident):
                    path = p / "predictions.csv"
                    break
        out[key] = dict(identity=ident, c=c, score=summary(m), seconds=cost["wall_s"], units=cost["units"], path=path)
    return out


def contrast(x, y, stats=False):
    comparable(x["c"], y["c"])
    for k in ["protocol", "dataset", "cache", "gpu", "versions", "dtype", "mapping", "augmentation", "code"]:
        require(x["identity"][k] == y["identity"][k], f"Mismatched {k}")
    if x["c"]["encoder"] == y["c"]["encoder"]:
        require(x["identity"]["init"][0] == y["identity"]["init"][0], "Changed initialization")
    if x["c"]["name"] in ("S3", "S4"):
        require(x["identity"]["alignment"] == y["identity"]["alignment"], "Changed spatial evidence")
    result = promote(x["score"], y["score"], x["c"]["promotion"], x["seconds"] / y["seconds"])
    if stats:
        result["paired"] = (
            paired(*(pd.read_csv(z["path"], dtype={"sample_id": str, "study_id": str}) for z in (x, y)))
            if x["path"] and y["path"]
            else None
        )
    return result


def blocked(c, runs):
    n = c["name"]
    refs = dependencies(c)
    if (n, c["seed"]) in runs:
        return "completed"
    for ref in refs:
        if (ref, 42) not in runs:
            return "needs " + ref
    if n in ("T0", "T2", "T3", "T4", "S1", "LR1", *SCREEN, "H3"):
        if not all((i, 42) in runs for i in G[:4]):
            return "finish G0 through G3 first"
        b = c["balance"]
        if (b, 42) not in runs:
            return "missing selected balance"
        if b != "G0" and contrast(runs[b, 42], runs[controls(runs[b, 42]["c"])[0], 42])["decision"] != "PROMOTE":
            return "selected balance did not pass"
        if n in ("S1", "LR1", *SCREEN, "H3") and c["task"] != "T1":
            t = c["task"]
            if (
                (t, 42) not in runs
                or runs[t, 42]["c"]["balance"] != b
                or contrast(runs[t, 42], runs[b, 42])["decision"] != "PROMOTE"
            ):
                return "selected classifier did not pass"
    if n in ("H2", "X1"):
        for single in [c["encoder"], c["second"]] if n == "H2" else [c["encoder"]]:
            if single != "F0" and contrast(runs[single, 42], runs["F0", 42])["decision"] != "PROMOTE":
                return "unpromoted single encoder"
    if n in ("G5",):
        if any(contrast(runs[q, 42], runs["G1", 42])["decision"] == "PROMOTE" for q in ("G2", "G3")):
            return "earlier strategy passed"
    if n in ("S3", "S4"):
        if contrast(runs["S2", 42], runs["S1", 42])["decision"] != "PROMOTE":
            return "S2 did not pass"
    if n in SCREEN + ("H3",):
        if n == "H3":
            h = runs["H2", 42]
            if (h["c"]["encoder"], h["c"]["second"], h["c"]["task"], h["c"]["balance"]) != (
                c["second"],
                c["encoder"],
                c["task"],
                c["balance"],
            ):
                return "hybrid screen changed"
            if any(contrast(h, runs[r, 42])["decision"] != "PROMOTE" for r in dependencies(h["c"])):
                return "hybrid did not beat singles"
        ref = c["balance"] if c["task"] == "T1" else c["task"]
        if (ref, 42) not in runs:
            return "needs selected " + ref
        if ref == "G0" and not all((i, 42) in runs for i in G[:4]):
            return "review imbalance first"
        if ref != "G0":
            previous = dependencies(runs[ref, 42]["c"])[0]
            if (previous, 42) not in runs or contrast(runs[ref, 42], runs[previous, 42])["decision"] != "PROMOTE":
                return "unpromoted strategy"
    return ""


def planner(runs, options, estimates, advanced=False, aligned=False):
    rows = []
    next_name = None
    for name in EXPS:
        try:
            c = plan(name, **dict(options, patch=options.get("patch") if name == "S4" else 256))
        except (ValueError, RuntimeError, AssertionError) as err:
            rows.append(dict(name=name, status=str(err)))
            continue
        real = c["name"]
        reason = blocked(c, runs)
        if reason == "completed":
            reason = "reusable" if runs[real, 42]["c"] == c else "different config, use new protocol"
        elif not reason:
            if c["supervise"] and not aligned:
                reason = "verified alignment required"
            elif (name in SCREEN + ("G4", "G5", "S4", "H3", "LR1")) and not advanced:
                reason = "optional, justification required"
            elif name != real:
                reason = "alias of " + real
        estimate = estimates.get(digest(c), {})
        available = reason == "reusable"
        if not reason and not next_name and name in G[:4]:
            next_name = name
        rows.append(
            dict(
                name=name,
                canonical=real,
                depends=dependencies(c),
                status=reason or "pending",
                extra_hours=0 if available else estimate.get("hours"),
                extra_units=0 if available else estimate.get("units"),
            )
        )
    return dict(rows=rows, next=next_name or "COMPARE and review evidence", failed_or_incomplete=[])


def controls(c):
    # A prerequisite may be a screen or a safety gate, not a matched comparator.
    return {"F0": [], "H3": ["S1"], "G5": ["G1"]}.get(c["name"], dependencies(c))


def compare(runs, final=None):
    if final:
        require(
            len(final) == 2 and (final[1], 42) in runs and final[0] in controls(runs[final[1], 42]["c"]), "Unmatched final pair"
        )
    results = {}
    family = {}
    confirmation = []
    for (n, s), x in runs.items():
        refs = [final[0]] if final and n == final[1] else controls(x["c"])
        for ref in refs:
            if (ref, s) not in runs:
                continue
            label = f"{n}-{ref}-{s}"
            v = contrast(x, runs[ref, s], True)
            results[label] = v
            if final and n == final[1]:
                confirmation.append((s, x["score"]["birads3"], runs[ref, s]["score"]["birads3"]))
                if s in (123, 2026) and v["paired"]:
                    family[label] = v["paired"]
    result = dict(comparisons=results, exploratory_seed=42, official_test_used=False)
    result["initial_selection"] = {}
    for label, arms, ref in [("imbalance", G[1:], "G0"), ("classifier", ("T0", "T2", "T3", "T4"), None)]:
        pool = [
            n
            for n in arms
            if (n, 42) in runs
            and any(results.get(f"{n}-{r}-42", {}).get("decision") == "PROMOTE" for r in controls(runs[n, 42]["c"]))
        ]
        if ref is None:
            ref = result["initial_selection"]["imbalance"]
            pool = [n for n in pool if runs[n, 42]["c"]["balance"] == ref]
        if ref and (ref, 42) in runs:
            pool = [n for n in pool if contrast(runs[n, 42], runs[ref, 42])["decision"] == "PROMOTE"]
            result["initial_selection"][label] = max(pool, key=lambda n: runs[n, 42]["score"]["birads3"], default=ref)
        else:
            result["initial_selection"][label] = None
    if final and {i for i, _, _ in confirmation} == {42, 123, 2026}:
        a = np.array(confirmation)
        result.update(
            confirmation=confirmation,
            mean=a[:, 1:].mean(0),
            sd=a[:, 1:].std(0, ddof=1),
            holm=correct(family) if len(family) == 2 else None,
        )
    return result
