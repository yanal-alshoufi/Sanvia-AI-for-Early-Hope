"""Read-only Stage 1 evidence and immutable, reviewed Stage 2 target snapshots."""

from __future__ import annotations

import csv
import logging
import shutil
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import yaml
from filelock import FileLock
from PIL import Image

from sanvia.stage2.integrity import inspect_file
from sanvia.stage2.stage1_artifacts import (
    Snapshot,
    TargetManifest,
    development_path,
    enforce_split_integrity,
    fit_target,
    historical_fit,
    historical_snapshot,
    read_manifest,
    read_selection,
    require,
    verify_reference,
)
from sanvia.utils.config import config_hash
from sanvia.utils.io import load_json, save_json, sha256_file

VERSION = "vindr-clean-v1"
PARTITIONS = ("train", "validation", "official_test")
LOG = logging.getLogger(__name__)


@dataclass
class ReviewedTarget:
    snapshot: Snapshot
    historical: dict
    development: dict
    directory: Path
    review: dict

    def verify(self, accepted):
        require(accepted, "Run review-target and set accepted_target to the reviewed target_id before source auditing")
        require(accepted == self.review["target_id"], "Target identity changed. Review the derived snapshot again.")
        require(load_json(self.directory / "review.json") == self.review, "Target review changed")
        for name, digest in self.review["files"].items():
            require(sha256_file(self.directory / name) == digest, f"Derived target file changed: {name}")


def check_output(cfg):
    """Reject accidental writes to the historical tree or the image release before creating any directories."""
    for key in ("output", "cache"):
        if cfg.get(key):
            dest = Path(cfg[key]).resolve()
            for source in ("stage1_output", "vindr_images"):
                root = Path(cfg[source]).resolve()
                require(not dest.is_relative_to(root) and not root.is_relative_to(dest), f"Keep {key} separate from {source}")


def counts(refs):
    return dict(
        images=len({r["image_id"] for r in refs}),
        studies=len({r["study_id"] for r in refs}),
        samples=len({r["sample_id"] for r in refs}),
    )


def partition_counts(manifest):
    result = {}
    for part in PARTITIONS:
        stats = counts([r for r in manifest.references if r["partition"] == part])
        stats["studies"] = sum(p == part for p in manifest.studies.values())
        result[part] = stats
    return result


def duplicates(refs, key):
    groups = defaultdict(list)
    for ref in refs:
        groups[ref[key]].append(ref)
    return {value: group for value, group in sorted(groups.items()) if len(group) > 1}


def scan(manifest: TargetManifest, images: Path, out: Path, provenance: dict):
    """Resolve known cross-partition groups once. Any remaining candidate blocks publication."""
    conflicts = {
        digest: group
        for digest, group in duplicates(manifest.references, "sha256").items()
        if len({r["partition"] for r in group}) > 1
    }
    affected = [r for group in conflicts.values() for r in group]
    reasons = defaultdict(set)
    for ref in affected:
        if ref["partition"] != "official_test":
            reasons[ref["study_id"]].add(ref["sha256"])
    excluded = set(reasons)
    clean = TargetManifest(
        {s: p for s, p in manifest.studies.items() if s not in excluded},
        [r for r in manifest.rows if r["study_id"] not in excluded],
        [r for r in manifest.references if r["study_id"] not in excluded],
        manifest.png_hashes,
    )
    enforce_split_integrity(clean.references)
    paths, development, errors = {}, {}, []
    retained = []
    for i, ref in enumerate(manifest.references):
        if ref["partition"] == "official_test":
            ref["verification"] = "manifest_only"
            continue
        rel = ref["relative_path"]
        try:
            path = development_path(images, ref)
            paths[rel] = str(path)
            if ref["study_id"] in excluded:
                observed = sha256_file(path)
            else:
                info = inspect_file(path)
                development[rel] = info
                ref.update(decoded_sha256=info["decoded_sha256"], difference_hash=info["difference_hash"])
                retained.append(ref)
                observed = info["sha256"]
            ref["observed_sha256"] = observed
            require(observed == ref["sha256"], "SHA-256 mismatch")
            ref["verification"] = "verified"
        except (ValueError, OSError, RuntimeError, Image.DecompressionBombError) as exc:
            ref["verification"] = "failed"
            errors.append(dict(relative_path=rel, error=str(exc)))
        if (i + 1) % 500 == 0:
            LOG.info("Processed %d target references", i + 1)
    candidates = {key: duplicates(retained, key) for key in ("sha256", "decoded_sha256", "difference_hash")}
    summary = dict(
        image_references=len(manifest.references),
        cross_split_groups=len(conflicts),
        conflict_types=dict(Counter("+".join(sorted({r["partition"] for r in g})) for g in conflicts.values())),
        affected=counts(affected),
        by_partition={p: counts([r for r in affected if r["partition"] == p]) for p in PARTITIONS},
        excluded={
            part: counts([r for r in manifest.references if r["study_id"] in excluded and r["partition"] == part])
            for part in PARTITIONS
        },
        verified_affected_development=sum(r["verification"] == "verified" for r in affected),
        original=partition_counts(manifest),
        retained=partition_counts(clean),
        verified_development=sum(r["verification"] == "verified" for r in manifest.references),
        retained_candidate_groups={k: len(v) for k, v in candidates.items()},
        verification_failures=len(errors),
    )
    save_json(
        dict(provenance=provenance, summary=summary, conflicts=conflicts, errors=errors, retained_candidates=candidates),
        out / "duplicate_conflicts.json",
    )
    save_json(
        dict(
            reason="whole development study implicated in cross-split SHA-256",
            study_conflicts={s: sorted(v) for s, v in reasons.items()},
            projections=[r for r in manifest.references if r["study_id"] in excluded],
        ),
        out / "exclusions.json",
    )
    require(not errors, "Development image verification failed")
    require(not any(candidates.values()), "Unresolved retained development duplicate candidates")
    save_json(development, out / "development_integrity.json")
    return clean, paths, development, summary


def write_clean(out, clean, cfg, paths, root, parent):
    # Retain every official record, including the original test assignments. Absolute
    # Stage 1 path columns are evidence only and are never used to open an image.
    save_json(clean.studies, out / "assignments.json")
    with (out / "final_sample_manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(clean.rows[0]))
        writer.writeheader()
        writer.writerows(clean.rows)
    split_id = "split-" + config_hash(dict(policy=VERSION, assignments=clean.studies), 64)
    dataset = dict(
        policy=VERSION,
        parent=parent,
        split_id=split_id,
        assignments_sha256=sha256_file(out / "assignments.json"),
        sample_manifest_checksum=sha256_file(out / "final_sample_manifest.csv"),
        development_sha256=sha256_file(out / "development_integrity.json"),
        exclusions_sha256=sha256_file(out / "exclusions.json"),
        counts=partition_counts(clean),
    )
    dataset["dataset_id"] = "ds-" + config_hash(dataset, 64)
    dataset["dataset_manifest_hash"] = config_hash(dataset, 64)
    save_json(dataset, out / "dataset_manifest.json")
    td = fit_target(cfg, dataset, clean.rows, paths, load_json(root / "splits/age_report.json"))
    save_json(
        dict(
            fitted_on="train",
            training_samples=len(td.train_df),
            training_studies=td.train_df.study_id.nunique(),
            normalizer=td.normalizer.to_dict(),
            age_processor=td.age_processor.to_dict() if td.age_enabled else None,
            age_enabled=td.age_enabled,
            age_reason=td.age_reason,
            class_weights=td.class_weights,
        ),
        out / "fitted_preprocessing.json",
    )
    return td


def _derive(repo, cfg, code, commit, out):
    root, images = Path(cfg["stage1_output"]), Path(cfg["vindr_images"])
    settings, report, selected = read_selection(root)
    require(cfg.get("stage1_reference"), "Original Stage 1 reference is required")
    if cfg["name"] == "primary":
        require(set(selected) == {"EfficientNetV2-S", "ResNet50"}, "Unexpected historical primary selection")
    parent = report["dataset"]
    manifest = read_manifest(root, settings, parent)
    provenance = dict(
        policy=VERSION,
        stage2_commit=commit,
        code=code,
        stage1_commit=report["git"].get("commit"),
        stage1_artifacts={
            name: sha256_file(root / name)
            for name in (
                "reports/reproducibility_report.json",
                "reports/resolved_config.yaml",
                "reports/selection_decision.json",
                "manifests/dataset_manifest.json",
                "manifests/png_image_manifest.csv",
                "splits/final_sample_manifest.csv",
                "splits/split_summary.json",
                "splits/age_report.json",
                "preprocessing/fitted_preprocessing.json",
                *(f"splits/{part}_studies.csv" for part in PARTITIONS),
            )
        },
        stage1_config_hash=report["config_hash"],
        parent=parent,
        official_test_images_opened=False,
    )
    clean, paths, development, summary = scan(manifest, images, out, provenance)
    original = historical_fit(root, settings, parent, manifest.rows, paths)
    history = historical_snapshot(root, settings, report, selected, original, manifest.png_hashes)
    reference = yaml.safe_load((repo / "configs/stage2" / cfg["stage1_reference"]).read_text())
    verified = verify_reference(history, root, reference)
    save_json(
        dict(
            verified=verified,
            selection=report["final_selection"],
            purpose="historical evidence only",
            clean_six_backbone_ranking_validated=False,
            artifacts={
                name: {k: sha256_file(run[k]) for k in ("checkpoint", "predictions")} for name, run in history.baselines.items()
            },
        ),
        out / "historical_stage1.json",
    )
    td = write_clean(out, clean, settings, paths, root, parent)
    if cfg["pair_override"]:
        selected = cfg["pair_override"]
        require(
            len(selected) == len(set(selected)) == 2 and set(selected) <= {b["name"] for b in settings["backbones"]},
            "Invalid controlled backbone pair",
        )
    snapshot = Snapshot(settings, selected, td, history.baselines, report, manifest.png_hashes)
    files = {p.name: sha256_file(p) for p in sorted(out.iterdir())}
    review = dict(
        provenance=provenance,
        files=files,
        summary=summary,
        dataset_id=td.dataset_id,
        split_id=td.split_id,
        dataset_manifest_hash=td.dataset_manifest_hash,
        selected=selected,
        clean_six_backbone_ranking_validated=False,
    )
    review["target_id"] = config_hash(review, 64)
    save_json(review, out / "review.json")
    return ReviewedTarget(snapshot, verified, development, out, review)


def review_target(repo: Path, cfg: dict, code: str, commit: str) -> ReviewedTarget:
    """Regenerate independently on every open. Never repair or overwrite a reviewed artifact."""
    check_output(cfg)
    base = Path(cfg["output"]).resolve() / "target_integrity" / VERSION
    require(base.resolve() == base, "Target output cannot be a symlink")
    base.mkdir(parents=True, exist_ok=True)
    accepted = cfg.get("accepted_target")
    require(accepted or cfg["mode"] == "audit", "Run review-target in AUDIT and set accepted_target first")
    with FileLock(base / ".writer.lock", timeout=0):
        # Keep failed attempts private for diagnosis. Only complete bundles get a content ID.
        out = Path(tempfile.mkdtemp(prefix="attempt-", dir=base))
        try:
            result = _derive(repo, cfg, code, commit, out)
        except Exception as exc:
            save_json(dict(blocked=True, error=str(exc)), out / "blocked.json")
            raise ValueError(f"Target blocked. Inspect {out}. {exc}") from exc
        target_id = result.review["target_id"]
        dest = base / target_id
        if not accepted and not dest.exists():
            out.rename(dest)
        else:
            shutil.rmtree(out)
        result.directory = dest
        require(not accepted or accepted == target_id, "Target identity changed. Repeat review-target without accepted_target.")
        require(not dest.is_symlink() and dest.is_dir(), "Reviewed target missing. Repeat review-target without accepted_target.")
        result.verify(target_id)
        return result
