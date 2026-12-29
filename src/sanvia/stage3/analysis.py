"""Compare authenticated results, separating seed variation and paired validation uncertainty."""

import pandas as pd

from sanvia.stage2.stage1_artifacts import require
from sanvia.utils.io import load_json, save_json, sha256_file

from .config import CNN, FULL, R1, R2, R2_HORIZON, REVISION_LRS, SHORT, digest, full_reference
from .evaluation import contrasts, evaluate, flat, flat_keys, promote, seed_table


def catalog(output):
    """Discover historical protocol IDs without mixing them into current rankings."""
    rows = []
    for marker in output.glob("*/*/*/*/complete.json"):
        if marker.relative_to(output).parts[0] not in ("experiments", "screening"):
            continue
        identity = load_json(marker.parent / "identity.json")
        require(marker.parent.name == digest(identity) and identity["official_test_used"] is False, "Invalid archive identity")
        rows.append(
            dict(
                protocol=identity["protocol"],
                experiment=identity["config"]["name"],
                seed=identity["config"]["seed"],
                selection=identity.get("selection", "legacy - inspect metrics"),
                geometry=identity.get("geometry"),
            )
        )
    return rows


def _aggregate(folder, ident):
    require(folder.name == digest(ident) and ident["official_test_used"] is False, "Unknown result")
    receipt = load_json(folder / "complete.json")
    require(receipt["key"] == digest(ident) and receipt["checksum"] == digest(receipt["files"]), "Invalid receipt")
    for f in ("metrics.json", "resource_usage.json", "config.json"):
        require(sha256_file(folder / f) == receipt["files"][f], "Modified aggregate")
    c = load_json(folder / "config.json")
    require(c == ident["config"], "Config differs from run identity")
    m = load_json(folder / "metrics.json")
    resource = load_json(folder / "resource_usage.json")
    return c, m, resource


# Frozen source pins that produced the earlier aggregate-only controls.
ARCHIVED_CONTROLS = {
    "P0": "8995421a2a9e58202bb6f241187e25966c4145b6",
    R1: "273dd37f1958649bcb1a96a8c1211c1a4ba6e680",
}


def _same_revision_settings(base, candidate, ref):
    name = candidate["name"]
    expected = dict(candidate, name=ref, arm=ref)
    if name == R2 and expected.pop("cosine_horizon", None) != R2_HORIZON:
        return False
    if ref in REVISION_LRS:
        expected["encoder_lr"] = REVISION_LRS[ref]
    return candidate["arm"] == name and candidate["encoder_lr"] == REVISION_LRS[name] and base == expected


def historical_p0_delta(output, trial):
    """Read only the prior P0-family control's aggregate evidence. Never promote across revisions."""
    require(trial["name"] in REVISION_LRS and trial["seed"] == 42, "Expected a P0 revision at seed 42")
    ref = full_reference(trial["name"])
    current = trial["identity"]
    refs = []
    for path in (output / "experiments" / ref / "42").glob("*/complete.json"):
        ident = load_json(path.parent / "identity.json")
        if ident["commit"] != ARCHIVED_CONTROLS[ref]:
            continue
        if not all(ident[k] == current[k] for k in ("split", "manifest", "gpu", "precision", "versions", "initialization")):
            continue
        if not _same_revision_settings(ident["config"], trial["config"], ref):
            continue
        _, metrics, _ = _aggregate(path.parent, ident)
        require(
            metrics["selection"] == trial["selection"] == "best_birads" and metrics["official_test_used"] is False,
            "Unmatched selection",
        )
        refs.append((path.parent.name, flat(metrics)))
    if len(refs) != 1:
        return dict(status=f"No unique comparable archived {ref}", matches=len(refs))
    key, base = refs[0]
    return dict(
        status="Descriptive only across revisions",
        contrast=f"{trial['name']} minus {ref}",
        reference=key,
        candidate=digest(current),
        delta={k: trial[k] - base[k] for k in (*flat_keys(), "severe", "false_negatives")},
        official_test_used=False,
    )


def records(output, local, protocol):
    runs = {}
    for part in ("screening", "experiments"):
        for marker in (output / part).glob("*/*/*/complete.json"):
            folder = marker.parent
            ident = load_json(folder / "identity.json")
            if ident["protocol"] != protocol:
                continue
            c, m, resource = _aggregate(folder, ident)
            name, seed = c["name"], c["seed"]
            require((name, seed) not in runs, "Ambiguous result within protocol")
            private = local / folder.relative_to(output)
            prediction = None
            for source in (private, folder):
                if (source / "complete.json").exists():
                    receipt = load_json(source / "complete.json")
                    require(receipt["checksum"] == digest(receipt["files"]), "Invalid prediction receipt")
                    if "predictions.csv" in receipt["files"]:
                        path = source / "predictions.csv"
                        require(
                            receipt["key"] == digest(ident) and sha256_file(path) == receipt["files"]["predictions.csv"],
                            "Changed predictions",
                        )
                        prediction = path
                        break
            cost = resource.get(
                "end_to_end_s", resource["seconds"] + sum(r["seconds"] for r in (resource["profile"] or {}).get("extraction", []))
            )
            m.setdefault(
                "severe",
                sum(n for i, row in enumerate(m["birads"]["confusion_matrix"]) for j, n in enumerate(row) if abs(i - j) >= 2),
            )
            runs[name, seed] = dict(
                name=name,
                seed=seed,
                config=c,
                path=folder,
                private=private,
                prediction=prediction,
                identity=ident,
                selection=m.get("selection", "unspecified"),
                localization=m.get("localization"),
                **flat(m),
                seconds=cost,
                peak_mib=resource["peak_mib"],
                gpu=ident["gpu"],
                precision=ident["precision"],
            )
    return runs


def localization_comparison(x, y):
    for field in ("geometry", "annotation_version", "alignment", "split", "manifest", "cache"):
        require(x["identity"].get(field) and x["identity"][field] == y["identity"].get(field), f"Localization mismatch: {field}")
    return dict(candidate=x["localization"], baseline=y["localization"])


def comparison(x, y):
    require(x.get("selection") == y.get("selection") == "best_birads", "Require BI-RADS-selected results")
    names = {x["name"], y["name"]}
    if R2 in names:
        require(names == {R1, R2}, "P0-R2 requires P0-R1 as its control")
    if names in ({"P0", R1}, {R1, R2}):
        trial, base = (x, y) if full_reference(x["name"]) == y["name"] else (y, x)
        candidate = trial["name"]
        require(_same_revision_settings(base["config"], trial["config"], base["name"]), f"Unmatched {candidate} settings")
        require(base["identity"]["cache"] == trial["identity"]["cache"], f"Unmatched {candidate} inputs")
    if names in ({"P2", "P3"}, {"P2", "P2_K3"}):
        ignored = {"name", "arm", "topk" if "P2_K3" in names else "supervise"}
        require(all(y["config"].get(k) == v for k, v in x["config"].items() if k not in ignored), "Unmatched local ablation")
        require(x["identity"]["initialization"] == y["identity"]["initialization"], "Initialization mismatch")
        localization_comparison(x, y)
    if x["name"] in ("L1", "L2"):
        require(y["name"] == x["config"]["encoder"], "Use the selected CNN control")
        require(x["identity"]["initialization"] == y["identity"]["initialization"], "Different initial weights")
        require(
            all(y["config"].get(k) == v for k, v in x["config"].items() if k not in ("name", "arm", "ordinal", "focal")),
            "Unmatched loss control",
        )
    for field in ("gpu", "precision", "code", "versions", "split", "manifest"):
        require(field in x["identity"] and field in y["identity"], f"Missing {field}")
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
        "nms",
        "channels_last",
        "head_lr",
        "decay",
        "clip",
        "patience",
        "birads_weight",
        "density_weight",
        "ordinal_weight",
        "localization_weight",
    ):
        require(x["config"][k] == y["config"][k], f"Unmatched {k}")
    if names != {R1, R2}:
        require(x["config"]["encoder_lr"] == y["config"]["encoder_lr"], "Unmatched encoder_lr")
    if "P2_K3" not in names:
        require(x["config"]["topk"] == y["config"]["topk"], "Unmatched K")
    if names <= {"P0", *REVISION_LRS, "P1", "P2", "P3", "P2_K3"}:
        require(x["identity"]["initialization"] == y["identity"]["initialization"], "Different initial weights")
    if x["name"] in SHORT or (x["config"]["screen"] and y["config"]["screen"]):
        require(x["config"]["crop"] == y["config"]["crop"], "Unmatched crop policy")
    return promote(x, y, x["config"]["promotion"], x["seconds"] / y["seconds"])


def table(runs):
    rows = [
        {k: v for k, v in r.items() if k not in ("path", "private", "identity", "config", "prediction", "localization")}
        for r in runs.values()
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
        refs = [full_reference(n)] if n in FULL else ["S0"] if n in SHORT else ["F0"]
        if n in ("F3", "F4"):
            refs.append("F2" if n == "F3" else "F1")
        c = r["config"]
        if c["crop"] and n in ("P2", "P3", "P4"):
            refs.append("P1")
        if n == "P2" or (n == "P4" and c["local"]):
            refs.append("P3" if n == "P2" else "P2")
        if n == "P2_K3":
            refs.append("P2")
        if n in ("L1", "L2"):
            refs = [c["encoder"]]
        if n == "X1":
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
            if c["local"] and y["config"]["local"]:
                try:
                    decision["localization"] = localization_comparison(r, y)
                except ValueError as e:
                    decision["localization"] = str(e)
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
    ref = R1 if (R2, 42) in runs and ("P0", 42) not in runs else "P0"
    if (ref, 42) not in runs:
        return dict(status=f"{ref} required")
    base = runs[ref, 42]
    candidates = [base]
    for (n, seed), r in runs.items():
        if seed != 42 or n not in FULL[1:] or full_reference(n) != ref:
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
        confirmation_seeds=[s for s in (123, 2026) if (preferred["name"], s) in runs and (ref, s) in runs],
    )


def cost_options(output, local, config):
    """Use complete, authenticated runs from distinct protocols for a matched hardware comparison."""
    options = []
    for protocol in {r["protocol"] for r in catalog(output) if r["experiment"] == config["name"] and r["seed"] == config["seed"]}:
        run = records(output, local, protocol)[config["name"], config["seed"]]
        if run["config"] != config:
            continue
        cost = load_json(run["path"] / "resource_usage.json")
        if cost.get("units") and cost.get("end_to_end_s"):
            ident = run["identity"]
            match = digest(
                [ident.get(k) for k in ("manifest", "split", "code", "initialization", "geometry", "versions", "cache")]
                + [cost["private_backup"], cost["epochs"]]
            )
            options.append(dict(cost, match=match))
    return options
