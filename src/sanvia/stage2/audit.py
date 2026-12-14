"""Normalize source annotations, bind labels to their scopes, and gate source training."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote
from zipfile import BadZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pydicom.errors import InvalidDicomError
from sklearn.model_selection import train_test_split

from sanvia.stage2.adapters import adapter_for
from sanvia.stage2.integrity import coverage, inventory
from sanvia.stage2.raster import Raster
from sanvia.stage2.source_pairs import apply_votes, load_votes, reconcile_cross
from sanvia.stage2.source_scan import LOG, check_workers
from sanvia.stage2.stage1_artifacts import require
from sanvia.utils.config import config_hash
from sanvia.utils.io import load_json, save_json, sha256_file


def namespaced(*parts: str) -> str:
    return "/".join(quote(str(p), safe="") for p in parts)


def encode(rows: list[dict], task: dict, policy: str) -> tuple[dict, str]:
    """Conservative positive-only BCE and multiclass masks. Exclusions retain their reason."""
    raw = [r.get(task["field"], "").strip() for r in rows]
    classes = task["classes"]
    mapping = task["mapping"]
    unknown = set(raw) - set(mapping) - set(task.get("exclude", [])) - {""}
    require(not unknown, f"Unknown {task['field']} vocabulary {sorted(unknown)}")
    known = {classes.index(mapping[v]) for v in raw if v in mapping}
    if task["loss"] == "bce":
        y = [int(i in known) for i in range(len(classes))]
        require(
            task.get("positive_only") is True, "BCE requires verified element-level negative semantics or positive-only masks"
        )
        return dict(y=y, mask=[bool(v) for v in y]), "positive-only"
    if (
        task["field"] == "pathology"
        and policy == "any_malignant"
        and "malignant" in classes
        and classes.index("malignant") in known
    ):
        return dict(y=classes.index("malignant"), mask=True), "any annotated malignant lesion"
    if len(known) == 1 and all(v in mapping for v in raw):
        return dict(y=known.pop(), mask=True), ""
    return dict(y=-1, mask=False), "mixed" if len(known) > 1 else "missing or excluded"


def assign_splits(samples: list[dict], seed: int, fraction: float) -> tuple[dict, str]:
    """Split eligible patient groups once, keeping all official test groups out of development."""
    patients = {}
    labels = defaultdict(set)
    eligible = set()
    for s in samples:
        p = s["patient_id"]
        require(patients.setdefault(p, s["official_split"]) == s["official_split"], "Patient crosses official source partitions")
        if s["eligible"] and s["official_split"] != "test":
            eligible.add(p)
            for k, values in s["tasks"].items():
                for v in values:
                    if v["mask"] is True:
                        labels[p].add((k, v["y"]))
    ids = sorted(eligible)
    require(len(ids) >= 2, "Need at least two eligible source patient groups for train and validation")
    signatures = [str(sorted(labels[p])) for p in ids]
    counts = Counter(signatures)
    nval = int(np.ceil(len(ids) * fraction))
    strat = min(counts.values()) >= 2 and len(counts) <= min(nval, len(ids) - nval)
    _, val = train_test_split(ids, random_state=seed, test_size=fraction, stratify=signatures if strat else None)
    final = {
        p: ("official_test" if part == "test" else "excluded" if p not in eligible else "validation" if p in val else "train")
        for p, part in patients.items()
    }
    return final, "joint observed class signature" if strat else "unstratified (sparse patient strata)"


def save_table(out: Path, name: str, rows: list[dict], columns=()) -> None:
    pd.DataFrame(rows, columns=None if rows else columns).to_csv(out / (name + ".csv"), index=False)


def build_source(
    name: str,
    cfg: dict,
    tasks: dict,
    out: Path,
    seed: int,
    fraction: float,
    *,
    collect=False,
    workers=3,
    checkpoint=None,
    votes=None,
) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    tasks = {k: t for k, t in sorted(tasks.items()) if t.get("enabled", True) or k in cfg.get("enable_tasks", [])}
    require(tasks and set(cfg.get("enable_tasks", [])) <= tasks.keys(), f"Unknown or empty tasks for {name}")
    for key, t in tasks.items():
        require(
            t["scope"] in {"breast", "image"}
            and t["loss"] in {"ce", "bce"}
            and t["weight"] > 0
            and len(t["classes"]) == len(set(t["classes"])) >= 2
            and set(t["mapping"].values()) <= set(t["classes"]),
            f"Invalid task {name}/{key}",
        )
    adapter = adapter_for(name, cfg)
    raster = isinstance(adapter, Raster)
    if raster:
        adapter.source_name, adapter.workers = name, workers
    rows = []
    try:
        LOG.info("%s | discovering files and linking annotations", name)
        rows = adapter.records()
    finally:
        if raster:
            adapter.report(out, rows)
    issues = list(dict.fromkeys(adapter.errors)) if raster else []
    LOG.info("%s | %d annotation rows, %d linkage issues | checking full images", name, len(rows), len(issues))
    scanned, duplicate_rows = inventory(rows, adapter.root, raster, issues, workers=workers, checkpoint=checkpoint, name=name)
    if raster and votes:
        apply_votes(name, scanned, votes)
    LOG.info("%s | building splits, checking labels and writing private reports", name)
    save_table(out, "file_integrity", list(scanned.values()), ["image", "quarantine"])
    save_table(out, "duplicate_candidates", duplicate_rows, ["kind", "digest", "images"])
    save_table(out, "original_annotations", rows)
    if not rows:
        issues.append(f"No usable annotations for {name}")
    images = {}
    by_breast = defaultdict(lambda: defaultdict(list))
    excluded = [dict(image=i, reason=f["quarantine"]) for i, f in scanned.items() if f["quarantine"]]
    lesions = []
    observed = set()
    duplicates = 0
    patients = {}
    studies = {}
    sample_records = []
    labels = []
    label_counts = Counter()
    role_counts = Counter()
    warnings = []
    if name == "CBIS-DDSM" and not raster:
        for role in ("roi", "crop"):
            derivatives = {r[role].strip() for r in rows if r.get(role, "").strip()}
            role_counts[role] = len(derivatives)
            missing = sum(not (adapter.root / rel).is_file() for rel in derivatives)
            if missing:
                warnings.append(
                    f"{missing} {role} references unavailable at their annotated paths; these derivatives are excluded from primary training."
                )
    all_sources_disjoint = "Independent de-identification prevents verification of cross-dataset patient identity."
    policy = cfg.get("pathology_aggregation", "unanimous")
    require(policy in {"unanimous", "any_malignant"}, "Unknown pathology aggregation policy")
    for r in rows:
        key = config_hash(r, 64)
        if key in observed:
            duplicates += 1
            continue
        observed.add(key)
        role_counts[r["image_type"]] += 1
        if r["image_type"] in {"mask", "crop"}:
            excluded.append(dict(image=r["image"], reason=r["image_type"]))
            continue
        if scanned[r["image"]]["quarantine"]:
            continue
        require(
            r["image_type"] == "full" and r["patient"] and r["image"] and (r["study"] or raster),
            "Unresolved full image, patient, image or examination ID",
        )
        standard = r["view"] in {"CC", "MLO"}
        require(
            r["side"] in {"L", "R"} and (standard or (raster and r["view"] in {"UNKNOWN", "FB"})),
            f"Invalid laterality/view in {r['annotation']}",
        )
        require(r["official_split"] in {"train", "test", "unspecified"}, "Invalid official partition")
        patient = namespaced(name, r.get("canonical", r["patient"]))
        study = namespaced(name, r["patient"], r["study"]) if r["study"] else None
        image = namespaced(name, r["image"])
        breast = namespaced(name, r["patient"], r["study"], r["side"]) if study else None
        sample_key = breast if breast and standard else namespaced(name, "single", r["image"])
        path = Path(r["path"])
        rel = path.resolve().relative_to(adapter.root).as_posix()
        identity = dict(
            dataset_id=name,
            dataset_version=cfg["version"],
            image_id=image,
            raw_image_id=r["image"],
            patient_id=patient,
            study_id=study,
            breast_id=breast,
            series_id=r.get("series") or None,
            image_path=rel,
            view_position=r["view"],
            laterality=r["side"],
            image_type="full",
            official_split=r["official_split"],
        )
        if image in images:
            require(all(images[image][k] == v for k, v in identity.items()), "Conflicting image linkage")
        else:
            info = scanned[r["image"]]
            images[image] = dict(
                identity,
                **{
                    k: info[k]
                    for k in ("width", "height", "bit_depth", "image_format", "sha256", "decoded_sha256", "difference_hash")
                },
            )
        require(
            patients.setdefault(
                patient, dict(patient_id=patient, raw_patient_id=r["patient"], official_split=r["official_split"])
            )["official_split"]
            == r["official_split"],
            "Patient crosses official source partitions",
        )
        if study:
            studies[study] = dict(study_id=study, raw_study_id=r["study"], patient_id=patient)
        by_breast[sample_key][image].append(r)
        if r.get("lesion"):
            lesions.append(
                dict(
                    image_id=image,
                    lesion_id=namespaced(name, r["study"], r["side"], r["lesion"]),
                    raw_lesion_id=r["lesion"],
                    pathology_raw=r.get("pathology"),
                    finding_raw=r.get("finding"),
                    crop=r.get("crop"),
                    roi=r.get("roi"),
                )
            )
    for breast, linked in sorted(by_breast.items()):
        ids = list(linked)
        first = images[ids[0]]
        views = [images[i]["view_position"] for i in ids]
        require(
            len(views) == len(set(views)), f"Multiple distinct images in one breast/view: {breast}. Review examination linkage."
        )
        slots = [ids[views.index(v)] if v in views else None for v in ("CC", "MLO")]
        if len(ids) == 1 and views[0] in {"FB", "UNKNOWN"}:
            slots = [ids[0], None]
        sample = dict(
            projections=[images[i]["view_position"] if i else None for i in slots],
            view_mask=[bool(i) for i in slots],
            sample_id=breast,
            patient_id=first["patient_id"],
            study_id=first["study_id"],
            official_split=first["official_split"],
            views=slots,
            tasks={},
        )
        valid = False
        for task, t in tasks.items():
            groups = [sum(linked.values(), [])] if t["scope"] == "breast" else [linked[i] if i else [] for i in slots]
            values = []
            for slot, group in enumerate(groups):
                try:
                    result, reason = encode(group, t, policy)
                except ValueError as exc:
                    issues.append(f"{breast} {task} {exc}")
                    result, _ = encode([], t, policy)
                    reason = str(exc)
                values.append(result)
                mask = result["mask"]
                has = any(mask) if isinstance(mask, list) else mask
                valid |= has
                if has:
                    if isinstance(mask, list):
                        for j, m in enumerate(mask):
                            if m:
                                label_counts[(task, t["classes"][j])] += 1
                    else:
                        label_counts[(task, t["classes"][result["y"]])] += 1
                labels.append(
                    dict(
                        sample_id=breast,
                        task=task,
                        scope=t["scope"],
                        slot=slot,
                        raw=json.dumps([r.get(t["field"]) for r in group]),
                        label_source=json.dumps(sorted({r["annotation"] for r in group})),
                        valid=has,
                        reason=reason,
                        **result,
                    )
                )
            sample["tasks"][task] = values
        sample["eligible"] = bool(valid)
        if not valid:
            excluded.append(dict(sample_id=breast, reason="no valid supervision"))
        sample_records.append(sample)
    try:
        final, method = assign_splits(sample_records, seed, fraction)
    except ValueError as exc:
        issues.append(str(exc))
        final = dict.fromkeys(patients, "excluded")
        method = "blocked"
    for s in sample_records:
        s["split"] = final[s["patient_id"]]
    effective = coverage(sample_records, tasks, issues)
    save_table(out, "effective_coverage", effective)
    if raster and name == "CMMD":
        for row in effective:
            if row["task"] == "pathology" and row["split"] == "train" and sum(v > 0 for v in row["classes"].values()) < 2:
                issues.append("CMMD requires both pathology classes in training")
            if row["task"] == "pathology" and not row["labels"]:
                issues.append("CMMD pathology supervision is missing in " + row["split"])
    accepted = [s for s in sample_records if s["eligible"] and s["split"] in {"train", "validation"}]
    excluded.extend(
        dict(sample_id=s["sample_id"], reason="official test") for s in sample_records if s["split"] == "official_test"
    )
    save_table(out, "accepted_samples", accepted, ["sample_id"])
    missing = [r for r in labels if not r["valid"]]
    counts = [dict(task=k[0], label=k[1], count=v) for k, v in sorted(label_counts.items())]
    save_table(out, "patients", list(patients.values()), ["patient_id", "raw_patient_id", "official_split"])
    save_table(out, "studies", list(studies.values()), ["study_id", "raw_study_id", "patient_id"])
    save_table(out, "breasts", [{k: v for k, v in s.items() if k != "tasks"} for s in sample_records])
    save_table(out, "lesions", lesions, ["image_id", "lesion_id"])
    for img in images.values():
        img["final_split"] = final[img["patient_id"]]
        img["acquisition_type"] = {
            "CBIS-DDSM": "digitized film",
            "CMMD": "digital",
            "INbreast": "digital",
            "BCDR-FM": "digitized film",
            "BCDR-DM": "digital",
        }[name]
    save_table(out, "task_labels", labels)
    save_table(out, "split_assignments", [dict(patient_id=p, final_split=f) for p, f in sorted(final.items())])
    save_table(out, "image_manifest", list(images.values()))
    save_table(out, "class_distributions", counts, ["task", "label", "count"])
    save_table(out, "missing_labels", missing, ["sample_id", "task", "reason"])
    save_table(out, "excluded_samples", excluded, ["sample_id", "reason"])
    view_counts = Counter("+".join(v for v in s["projections"] if v) for s in sample_records)
    save_table(out, "view_distributions", [dict(views=k, count=v) for k, v in view_counts.items()])
    for title, values in [
        ("class_distributions", {f"{r['task']}/{r['label']}": r["count"] for r in counts}),
        ("sample_availability", view_counts),
    ]:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(list(values), values.values())
        ax.tick_params(axis="x", rotation=60)
        ax.set_ylabel("Count")
        fig.tight_layout()
        fig.savefig(out / (title + ".png"))
        plt.close(fig)
    summary = dict(
        patients=len(patients),
        studies=len(studies),
        breasts=len({i["breast_id"] for i in images.values() if i["breast_id"]}),
        patient_sides=len({(i["patient_id"], i["laterality"]) for i in images.values()}),
        scanned=len(scanned),
        quarantined=sum(bool(r["quarantine"]) for r in scanned.values()),
        linked_studies=len({r["study"] for r in scanned.values() if r["study"]}),
        official_partitions=Counter(r["partition"] for r in scanned.values()),
        linked_patients=len({i["patient"] for i in scanned.values()}),
        laterality=Counter(i["side"] or "UNKNOWN" for i in scanned.values()),
        projections=Counter(i["view"] for i in scanned.values()),
        pairs=sum(all(s["view_mask"]) for s in accepted),
        singles=sum(not all(s["view_mask"]) for s in accepted),
        accepted=len(accepted),
        effective_coverage=effective,
        linkage=adapter.stats if raster else {},
        duplicate_groups=len(duplicate_rows),
        images=len(images),
        lesion_links=len(lesions),
        duplicate_metadata_rows=duplicates,
        multiple_lesion_images=sum(
            len({r.get("lesion") for r in group}) > 1 for links in by_breast.values() for group in links.values()
        ),
        roles=role_counts,
        excluded=len(excluded),
        missing_task_slots=len(missing),
        split_method=method,
        warnings=warnings,
        view_counts=view_counts,
        formats=dict(Counter(i["image_format"] for i in images.values())),
        version=cfg["version"],
        mixed_labels=dict(Counter(r["task"] for r in labels if r["reason"] == "mixed")),
        cross_dataset_patient_identity=all_sources_disjoint,
        access=cfg.get("access_reference", "See docs/stage2.md for release-specific access requirements"),
    )
    save_table(out, "dataset_statistics", [summary])
    save_json(summary, out / "audit_summary.json")
    save_json(issues, out / "critical_issues.json")
    if not collect:
        require(not issues, f"{name}: {issues[:6]}")
    data = dict(
        schema_version=2,
        file_inventory=scanned,
        discovery_hash=config_hash(sorted(adapter.files), 64) if raster else None,
        dataset=name,
        version=cfg["version"],
        tasks=tasks,
        images=images,
        samples=sample_records,
        split_seed=seed,
        validation_fraction=fraction,
        split_id=config_hash(final, 64),
        annotation_hashes=[sha256_file(adapter.annotation_path(e)) for e in adapter.annotations],
        pathology_aggregation=policy,
    )
    data["fingerprint"] = config_hash(data, 64)
    save_json(data, out / ("candidate_manifest.json" if issues else "dataset_manifest.json"))
    return data


def audit_sources(
    cfg: dict,
    registry: dict,
    out: Path,
    target_hashes: set[str],
    development: dict | None = None,
    *,
    reviewed_groups: dict | None = None,
) -> dict:
    """Persist readable failure reports even if a source cannot be decoded or joined."""
    out.mkdir(parents=True, exist_ok=True)
    votes = load_votes(cfg)
    result = {}
    issues = []
    collisions = []
    owner = {("sha256", h): ("VinDr manifest", None) for h in target_hashes}
    if development:
        save_table(out, "vindr_development_integrity", [dict(file=k, **v) for k, v in development.items()])
        # Keep every target digest in the cross-collection index. Only exact
        # VinDr group membership covered by this target review may recur here.
        groups = defaultdict(set)
        for rel, img in development.items():
            for key in ("decoded_sha256", "difference_hash"):
                digest = img[key]
                owner.setdefault((key, digest), ("VinDr development", rel))
                groups[key, digest].add(rel)
        for (key, digest), members in groups.items():
            if len(members) < 2 or (reviewed_groups or {}).get((key, digest)) == members:
                continue
            first, *others = sorted(members)
            for rel in others:
                collisions.append(
                    dict(
                        dataset="VinDr development",
                        image=rel,
                        other="VinDr development",
                        other_image=first,
                        kind=key,
                        digest=digest,
                    )
                )
    report = ["# Private source audit", "", "Cross-collection patient identity cannot be verified from anonymized IDs.", ""]
    workers = cfg.get("source_workers", 3)
    check_workers(workers)
    for index, name in enumerate(cfg["enabled_sources"], 1):
        LOG.info("[%d/%d] %s | starting source audit", index, len(cfg["enabled_sources"]), name)
        source = cfg["sources"][name]
        try:
            data = build_source(
                name,
                source,
                source.get("tasks", registry.get(name, {})),
                out / name,
                cfg["split_seed"],
                cfg["validation_fraction"],
                collect=True,
                workers=workers,
                checkpoint=out / name / "partial",
                votes=votes,
            )

            local_issues = load_json(out / name / "critical_issues.json")
            if local_issues:
                issues.append(f"{name}: {local_issues[:5]}")
            stats = load_json(out / name / "audit_summary.json")
            report.extend(
                [
                    f"## {name}",
                    "",
                    f"Scanned {stats['scanned']} images from {stats['linked_patients']} groups. "
                    f"Quarantined {stats['quarantined']} images. Provisional development samples include {stats['pairs']} pairs and {stats['singles']} singles. "
                    f"See {name}/excluded_samples.csv and effective_coverage.csv for exclusions and class support.",
                    "",
                ]
            )
            for row in stats["effective_coverage"]:
                report.append(
                    f"- {row['split']} {row['task']} has {row['labels']} valid labels in {row['samples']} samples. Class counts {row['classes']}"
                )
            report.append("")
            for img in data["file_inventory"].values():
                for key in ("sha256", "decoded_sha256", "difference_hash"):
                    if key not in img:
                        continue
                    value = img[key]
                    previous = owner.setdefault((key, value), (name, img["image"]))
                    if previous[0] != name:
                        collisions.append(
                            dict(
                                dataset=name,
                                image=img["image"],
                                other=previous[0],
                                other_image=previous[1],
                                kind=key,
                                digest=value,
                            )
                        )
            result[name] = data
            LOG.info(
                "%s | %d files scanned, %d quarantined, %d issues",
                name,
                stats["scanned"],
                stats["quarantined"],
                len(local_issues),
            )
        except (
            ValueError,
            KeyError,
            OSError,
            RuntimeError,
            InvalidDicomError,
            AttributeError,
            TypeError,
            ImportError,
            BadZipFile,
        ) as exc:
            LOG.warning("%s | source blocked, continuing audit", name)
            issues.append(f"{name}: {exc}")
            save_json([str(exc)], out / name / "critical_issues.json")
    LOG.info("Cross-dataset checks | %d candidate collisions | finalizing reports", len(collisions))
    pairs, pending = reconcile_cross({n: d["file_inventory"] for n, d in result.items()}, development, votes)
    save_json(dict(source_review_id=cfg.get("source_review_id"), pairs=pairs), out / "all_similarity_pairs.json")
    # The compact CSV includes one representative per source hit. Resolve a digest
    # only after checking the full Cartesian product, including other source owners.
    for row in collisions:
        cleared = row["kind"] == "difference_hash" and row["dataset"] in result and row["digest"] not in pending and bool(votes)
        row["status"] = "reviewed" if cleared else "blocked"
    if pending or any(row["status"] == "blocked" for row in collisions):
        issues.append("Exact or candidate cross-dataset or VinDr development image duplicates require review")
    save_table(out, "duplicate_candidates", collisions, ["dataset", "image", "other", "other_image", "kind", "digest"])
    save_json(issues, out / "critical_issues.json")
    report.extend(["## Blocked" if issues else "## Ready for private review", "", *issues])
    (out / "report.md").write_text("\n".join(report) + "\n")
    require(not issues, "Source integrity gate failed: " + " | ".join(issues))
    return result
