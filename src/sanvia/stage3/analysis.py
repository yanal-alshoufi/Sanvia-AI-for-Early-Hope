"""Compare authenticated results, separating seed variation and paired validation uncertainty."""

import pandas as pd

from sanvia.stage2.stage1_artifacts import require
from sanvia.utils.io import load_json, save_json, sha256_file

from .config import CNN, FULL, SHORT, digest
from .evaluation import contrasts, evaluate, flat, promote, seed_table


def records(output, local, protocol):
    runs = {}
    for part in ("screening", "experiments"):
        for marker in (output / part).glob("*/*/*/complete.json"):
            folder = marker.parent
            ident = load_json(folder / "identity.json")
            if ident["protocol"] != protocol:
                continue
            require(folder.name == digest(ident) and ident["official_test_used"] is False, "Unknown result")
            receipt = load_json(marker)
            require(receipt["key"] == digest(ident) and receipt["checksum"] == digest(receipt["files"]), "Invalid receipt")
            for f in ("metrics.json", "resource_usage.json", "config.json"):
                require(sha256_file(folder / f) == receipt["files"][f], "Modified aggregate")
            c = ident["config"]
            name, seed = c["name"], c["seed"]
            require((name, seed) not in runs, "Ambiguous result within protocol")
            m = load_json(folder / "metrics.json")
            resource = load_json(folder / "resource_usage.json")
            private = local / folder.relative_to(output)
            prediction = None
            for source in (private, folder):
                if (source / "complete.json").exists():
                    receipt = load_json(source / "complete.json")
                    if "predictions.csv" in receipt["files"]:
                        path = source / "predictions.csv"
                        require(
                            receipt["key"] == digest(ident) and sha256_file(path) == receipt["files"]["predictions.csv"],
                            "Changed predictions",
                        )
                        prediction = path
                        break
            cost = resource["seconds"] + sum(r["seconds"] for r in (resource["profile"] or {}).get("extraction", []))
            runs[name, seed] = dict(
                name=name,
                seed=seed,
                config=c,
                path=folder,
                private=private,
                prediction=prediction,
                identity=ident,
                **flat(m),
                seconds=cost,
                peak_mib=resource["peak_mib"],
                gpu=ident["gpu"],
                precision=ident["precision"],
            )
    return runs


def comparison(x, y):
    for field in ("protocol", "gpu", "precision", "code", "versions"):
        require(x["identity"][field] == y["identity"][field], f"Unmatched {field}")
    for k in (
        "resolution",
        "seed",
        "physical",
        "effective",
        "epochs",
        "screen",
        "margin",
        "orient",
        "window",
        "clahe",
        "patch",
        "topk",
        "nms",
        "channels_last",
        "head_lr",
        "encoder_lr",
        "decay",
    ):
        require(x["config"][k] == y["config"][k], f"Unmatched {k}")
    if x["name"] in FULL and y["name"] in FULL and {x["name"], y["name"]} <= set(("P0", "P1", "P2", "P3")):
        require(x["identity"]["initialization"] == y["identity"]["initialization"], "Different initial weights")
    if x["name"] in SHORT or (x["config"]["screen"] and y["config"]["screen"]):
        require(x["config"]["crop"] == y["config"]["crop"], "Unmatched crop policy")
    return promote(x, y, x["config"]["promotion"], x["seconds"] / y["seconds"])


def table(runs):
    rows = [
        {k: v for k, v in r.items() if k not in ("path", "private", "identity", "config", "prediction")} for r in runs.values()
    ]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).sort_values(["seed", "birads", "seconds"], ascending=[True, False, True])
    df["family"] = [
        "full" if n in FULL else "short" if n in SHORT else "CNN" if n in CNN else "Swin" if n in ("F2", "F3") else "head"
        for n in df.name
    ]
    df["rank"] = df.groupby(["seed", "family"]).cumcount() + 1
    return df


def read_pred(x):
    return pd.read_csv(
        x["prediction"], dtype={"study_id": str, "sample_id": str}, float_precision="round_trip", keep_default_na=False
    )


def compare(runs, dest, calibrate=False):
    df = table(runs)
    require(len(df), "No completed runs in this protocol")
    dest.mkdir(exist_ok=True, parents=True)
    df.to_csv(dest / "comparison.csv", index=False)
    seed_table(df).to_csv(dest / "seeds.csv")
    pairs, decisions, calibration = {}, {}, {}
    for (n, seed), r in runs.items():
        if calibrate and r["prediction"]:
            calibration[f"{n}-{seed}"] = evaluate(read_pred(r), True)["threshold_oof"]
        refs = ["P0"] if n in FULL else ["S0"] if n in SHORT else ["F0"]
        if n in ("F3", "F4"):
            refs.append("F2" if n == "F3" else "F1")
        c = r["config"]
        if c["crop"] and n in ("P2", "P3", "P4"):
            refs.append("P1")
        if n == "P2" or (n == "P4" and c["local"]):
            refs.append("P3" if n == "P2" else "P2")
        if n in ("L1", "X1"):
            refs.append(c["encoder"])
        if n in ("H2", "H3"):
            refs.extend([c["encoder"], c["second"]])
        if n == "H3":
            refs.append("H2")
        for ref in set(refs):
            if ref == n or (ref, seed) not in runs:
                continue
            y = runs[ref, seed]
            label = f"{n}-{ref}-{seed}"
            try:
                decision = comparison(r, y)
            except ValueError as e:
                decisions[label] = dict(decision="UNMATCHED", reason=str(e))
                continue
            decisions[label] = decision
            if r["prediction"] and y["prediction"]:
                pairs[label] = (read_pred(r), read_pred(y))
            else:
                decision["uncertainty"] = "Missing private predictions"
    results = dict(
        recommendation=recommendation(runs),
        decisions=decisions,
        bootstrap=contrasts(pairs),
        threshold_oof=calibration,
        official_test_used=False,
    )
    save_json(results, dest / "statistics.json")
    return results


def recommendation(runs):
    """Prefer the cheaper run within one point, with explicit single-seed caveat."""
    if ("P0", 42) not in runs:
        return dict(status="P0 required")
    base = runs["P0", 42]
    candidates = [base]
    for (n, seed), r in runs.items():
        if seed != 42 or n not in FULL[1:]:
            continue
        try:
            if comparison(r, base)["decision"] == "PROMOTE":
                candidates.append(r)
        except ValueError:
            continue
    best = max(r["birads"] for r in candidates)
    preferred = min((r for r in candidates if r["birads"] > best - 0.01), key=lambda r: r["seconds"])
    return dict(
        status="Exploratory seed 42 only",
        preferred=preferred["name"],
        eligible=[r["name"] for r in candidates],
        confirmation_seeds=[s for s in (123, 2026) if (preferred["name"], s) in runs and ("P0", s) in runs],
    )
