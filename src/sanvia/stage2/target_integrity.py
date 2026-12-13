"""Read-only Stage 1 evidence and immutable, reviewed Stage 2 target snapshots."""

from __future__ import annotations

import csv
import logging
import re
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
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
from sanvia.stage2.target_similarity import screen_cross_split
from sanvia.utils.config import config_hash
from sanvia.utils.io import load_json, save_json, sha256_file

VERSION = "vindr-clean-v2"
LEGACY_VERSION = "vindr-clean-v1"
PREVIOUS_COMMIT = "b7b86b769fef0b30f6b79a326dd859e3fa15384c"
PREVIOUS_CODE = "d3498679a10b1140f24a16973f61e279feecdeb3c4144d9da5dfa3dbb030ecf5"
PARTITIONS = ("train", "validation", "official_test")
LOG = logging.getLogger(__name__)
# Compatible scanner in the first public vindr-clean-v1 release (5a10d6c).
ORIGINAL_CODE = "cd0aa64ae52d63b01f6c7130ef3c784234c17729afe533feb0fa817921c38ea1"
CHUNK = 128
BUNDLE_FILES = {
    "assignments.json",
    "dataset_manifest.json",
    "development_integrity.json",
    "duplicate_conflicts.json",
    "exclusions.json",
    "final_sample_manifest.csv",
    "fitted_preprocessing.json",
    "historical_stage1.json",
}


def verify_files(directory, review):
    require(set(review["files"]) == BUNDLE_FILES, "Incomplete target bundle")
    for name, digest in review["files"].items():
        path = directory / name
        require(not path.is_symlink() and path.is_file() and sha256_file(path) == digest, f"Derived target file changed: {name}")


def pinned_review(base, accepted, code):
    require(isinstance(accepted, str) and re.fullmatch("[0-9a-f]{64}", accepted), "Target identity changed or malformed")
    directory = base / accepted
    if not directory.exists() and (base.parent / LEGACY_VERSION / accepted).is_dir():
        directory = base.parent / LEGACY_VERSION / accepted
    require(
        directory.resolve() == directory and directory.is_dir(),
        "Reviewed target missing. Repeat review-target without accepted_target.",
    )
    review = load_json(directory / "review.json")
    identity = review.pop("target_id")
    require(identity == accepted == config_hash(review, 64), "Target review changed")
    provenance = review["provenance"]
    require(
        provenance["policy"] == directory.parent.name
        and (
            (provenance["policy"] == VERSION and provenance["code"] == code)
            or (provenance["policy"] == LEGACY_VERSION and provenance["code"] in {PREVIOUS_CODE, ORIGINAL_CODE})
        ),
        "Unrecognised scanner version. Run review-target without accepted_target.",
    )
    verify_files(directory, review)
    return directory, provenance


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
        verify_files(self.directory, self.review)

    def reviewed_groups(self, accepted):
        """Bind the source audit to exact membership in the user-reviewed VinDr groups."""
        self.verify(accepted)
        candidates = load_json(self.directory / "duplicate_conflicts.json")["retained_candidates"]
        return {
            (kind, digest): {r["relative_path"] for r in group}
            for kind, groups in candidates.items()
            for digest, group in groups.items()
        }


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
        images=len({(r["study_id"], r["image_id"]) for r in refs}),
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


def _inspect(ref, images, sizes, excluded, pinned, previous):
    rel = ref["relative_path"]
    try:
        path = development_path(images, ref)
        if ref["study_id"] in excluded:
            info = {"sha256": sha256_file(path)}
        elif pinned is not None:
            # Metadata is only an early drift check. The loader hashes the actual
            # bytes before every use, including changes that preserve file size.
            require(path.is_file() and path.stat().st_size == sizes[rel], "Missing or resized development image")
            info = pinned[rel]
        elif rel in previous:
            # Partial results have no reviewer pin. Recheck bytes before reusing pixel hashes.
            info = previous[rel]
            require(info["sha256"] == sha256_file(path), "SHA-256 mismatch on resume")
        else:
            info = inspect_file(path)
        if info["sha256"] != ref["sha256"]:
            return None, info, "SHA-256 mismatch"
        return str(path), info, None
    except (ValueError, OSError, RuntimeError, Image.DecompressionBombError) as exc:
        return None, None, str(exc)


def _legacy_batches(checkpoint, provenance):
    """Read only compatible v1 batches, never treating a failed attempt as accepted."""
    if not checkpoint:
        return None
    prior = dict(provenance, policy=LEGACY_VERSION, stage2_commit=PREVIOUS_COMMIT, code=PREVIOUS_CODE)
    folder = checkpoint.parents[2] / LEGACY_VERSION / "partial" / config_hash(prior, 64)
    if folder.is_dir() and folder.resolve() == folder:
        LOG.info("Compatible v1 pixel cache found. Verifying development bytes before reuse.")
        return folder
    return None


def _scan_development(manifest, images, excluded, workers, checkpoint, pinned, legacy_batches):
    refs = [r for r in manifest.references if r["partition"] != "official_test"]
    start = time.monotonic()
    paths, development, errors, retained = {}, {}, [], []
    mode = "Reviewed target metadata" if pinned is not None else "Development image audit"
    LOG.info("%s: %d projections, %d workers", mode, len(refs), workers)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for offset in range(0, len(refs), CHUNK):
            batch = refs[offset : offset + CHUNK]
            previous = {}
            if checkpoint:
                file = checkpoint / f"{offset}.json"
                source = file
                if not file.exists() and legacy_batches:
                    source = legacy_batches / file.name
                if source.is_file():
                    require(not source.is_symlink(), "Unsafe cached batch")
                    saved = load_json(source)
                    previous = saved["images"]
                    require(
                        saved["checksum"] == config_hash(previous, 64), "Damaged partial target scan. Set fresh_target_scan true."
                    )
            jobs = [pool.submit(_inspect, r, images, manifest.sizes, excluded, pinned, previous) for r in batch]
            completed = {}
            for ref, job in zip(batch, jobs):
                rel = ref["relative_path"]
                path, info, error = job.result()
                if error:
                    ref["verification"] = "failed"
                    if info and ref["study_id"] in excluded:
                        ref["observed_sha256"] = info["sha256"]
                    errors.append(dict(relative_path=rel, error=error))
                    continue
                paths[rel] = path
                ref.update(verification="verified", observed_sha256=info["sha256"])
                if ref["study_id"] not in excluded:
                    development[rel] = completed[rel] = info
                    ref.update(decoded_sha256=info["decoded_sha256"], difference_hash=info["difference_hash"])
                    retained.append(ref)
            if checkpoint and (completed != previous or not file.exists()):
                save_json(dict(images=completed, checksum=config_hash(completed, 64)), file)
            done = offset + len(batch)
            eta = (time.monotonic() - start) * (len(refs) - done) / done
            LOG.info(
                "%s %d/%d, cached pixels %d/%d in batch, ETA %.1f min",
                mode,
                done,
                len(refs),
                len(completed) if pinned is not None else len(previous),
                len(batch),
                eta / 60,
            )
    return paths, development, errors, retained


def retention_decisions(candidates):
    """Classify every group, including mixed groups containing three or more records."""
    decisions = {}
    for kind, groups in candidates.items():
        decisions[kind] = {}
        for digest, group in groups.items():
            identities = {(r["study_id"], r["image_id"]) for r in group}
            partitions = sorted({r["partition"] for r in group})
            if len(identities) != len(group):
                action = "block_repeated_identity"
            elif kind == "difference_hash":
                action = "screened_cross_split_similarity" if len(partitions) > 1 else "within_split_similarity"
            elif len(partitions) > 1:
                action = "block_cross_split_match"
            else:
                action = "retain_distinct_ids"
            decisions[kind][digest] = dict(action=action, partitions=partitions, images=len(group))
    return decisions


def _subset(manifest, excluded):
    return TargetManifest(
        {s: p for s, p in manifest.studies.items() if s not in excluded},
        [r for r in manifest.rows if r["study_id"] not in excluded],
        [r for r in manifest.references if r["study_id"] not in excluded],
        manifest.png_hashes,
        manifest.sizes,
    )


def _candidates(retained):
    return {key: duplicates(retained, key) for key in ("sha256", "decoded_sha256", "difference_hash")}


def _unresolved_pairs(candidates, screen):
    cleared = {(p["train"], p["validation"]) for p in screen["pairs"] if not p["quarantine"]}
    return sum(
        (a["relative_path"], b["relative_path"]) not in cleared
        for group in candidates["difference_hash"].values()
        for a in group
        if a["partition"] == "train"
        for b in group
        if b["partition"] == "validation"
    )


def scan(
    manifest: TargetManifest,
    images: Path,
    out: Path,
    provenance: dict,
    *,
    workers=3,
    checkpoint=None,
    pinned=None,
    prior_screen=None,
):
    """Quarantine cross-split byte matches and report every retained fingerprint group."""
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
    clean = _subset(manifest, excluded)
    enforce_split_integrity(clean.references)
    for ref in manifest.references:
        if ref["partition"] == "official_test":
            ref["verification"] = "manifest_only"
    paths, development, errors, retained = _scan_development(
        manifest, images, excluded, workers, checkpoint, pinned, _legacy_batches(checkpoint, provenance)
    )
    legacy = provenance.get("policy") == LEGACY_VERSION
    candidates = _candidates(retained)
    identities = Counter((r["study_id"], r["image_id"]) for r in retained)
    repeated = [r for r in retained if identities[r["study_id"], r["image_id"]] > 1]
    screen = None
    if not legacy and not errors and not repeated:
        additional, screen = screen_cross_split(
            candidates, images, workers, prior_screen["pairs"] if prior_screen is not None else None
        )
        screen["candidate_groups"] = candidates
        screen["excluded_development"] = {
            r["relative_path"]: development.pop(r["relative_path"]) for r in retained if r["study_id"] in additional
        }
        if prior_screen is not None:
            for rel, info in screen["excluded_development"].items():
                require(sha256_file(Path(paths[rel])) == info["sha256"], "Quarantined target bytes changed")
        reasons.update(additional)
        excluded.update(additional)
        clean = _subset(manifest, excluded)
        enforce_split_integrity(clean.references)
        retained = [r for r in retained if r["study_id"] not in additional]
        candidates = _candidates(retained)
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
    report = dict(provenance=provenance, summary=summary, conflicts=conflicts, errors=errors, retained_candidates=candidates)
    if legacy:
        blocked = any(candidates.values())
    else:
        decisions = retention_decisions(candidates)
        report["decisions"] = decisions
        summary["decisions"] = {
            kind: dict(Counter(entry["action"] for entry in groups.values())) for kind, groups in decisions.items()
        }
        blocked = any(entry["action"].startswith("block_") for groups in decisions.values() for entry in groups.values())
        if screen is not None:
            report["secondary_screen"] = screen
            summary["secondary_screen"] = dict(
                cross_split_pairs=len(screen["pairs"]),
                precautionary_pairs=sum(p["quarantine"] for p in screen["pairs"]),
                additional_studies=len(additional),
                remaining_cross_split_exact_groups=sum(
                    len({r["partition"] for r in group}) > 1
                    for kind in ("sha256", "decoded_sha256")
                    for group in candidates[kind].values()
                ),
                unresolved_pairs=_unresolved_pairs(candidates, screen),
            )
            blocked = blocked or bool(summary["secondary_screen"]["unresolved_pairs"])
        report["repeated_identities"] = repeated
        summary["repeated_identity_records"] = len(repeated)
        blocked = blocked or bool(repeated)
        if any(candidates.values()):
            LOG.warning(
                "Review retained VinDr groups before accepting the target ID. Decisions by fingerprint: %s", summary["decisions"]
            )
    save_json(report, out / "duplicate_conflicts.json")
    save_json(
        dict(
            reason="whole development study implicated in cross-split SHA-256"
            if legacy
            else "whole development study implicated in cross-split SHA-256, decoded SHA-256 or precautionary similarity exclusion",
            study_conflicts={s: sorted(v) for s, v in reasons.items()},
            projections=[r for r in manifest.references if r["study_id"] in excluded],
        ),
        out / "exclusions.json",
    )
    require(not errors, "Development image verification failed")
    require(not blocked, "Unresolved retained development duplicate candidates or repeated image/study IDs")
    save_json(development, out / "development_integrity.json")
    return clean, paths, development, summary


def write_clean(out, clean, cfg, paths, root, parent, reviewed_window=None, *, policy=VERSION):
    # Retain every official record, including the original test assignments. Absolute
    # Stage 1 path columns are evidence only and are never used to open an image.
    save_json(clean.studies, out / "assignments.json")
    with (out / "final_sample_manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(clean.rows[0]))
        writer.writeheader()
        writer.writerows(clean.rows)
    split_id = "split-" + config_hash(dict(policy=policy, assignments=clean.studies), 64)
    dataset = dict(
        policy=policy,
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
    td = fit_target(cfg, dataset, clean.rows, paths, load_json(root / "splits/age_report.json"), reviewed_window=reviewed_window)
    td.extras["verified_png_hashes"] = {
        paths[r["relative_path"]]: r["sha256"] for r in clean.references if r["partition"] != "official_test"
    }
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


def _derive(repo, cfg, code, commit, out, saved):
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
    pinned = checkpoint = window = prior_screen = None
    if saved:
        directory, prior = saved
        # Preserve who produced the evidence. Current execution code is recorded
        # separately in Benchmark.provenance and the source audit identity.
        provenance.update(policy=prior["policy"], stage2_commit=prior["stage2_commit"], code=prior["code"])
        require(provenance == prior, "Stage 1 provenance differs from the reviewed target")
        pinned = load_json(directory / "development_integrity.json")
        if prior["policy"] == VERSION:
            prior_screen = load_json(directory / "duplicate_conflicts.json")["secondary_screen"]
            pinned.update(prior_screen["excluded_development"])
        window = load_json(directory / "fitted_preprocessing.json")["normalizer"]
    elif not cfg.get("fresh_target_scan"):
        checkpoint = out.parent / "partial" / config_hash(provenance, 64)
        require(checkpoint.resolve() == checkpoint, "Unsafe checkpoint directory")
        checkpoint.mkdir(parents=True, exist_ok=True)
    workers = cfg.get("target_workers", 3)
    require(type(workers) is int and 1 <= workers <= 8, "target_workers must be between 1 and 8")
    clean, paths, development, summary = scan(
        manifest, images, out, provenance, workers=workers, checkpoint=checkpoint, pinned=pinned, prior_screen=prior_screen
    )
    original = historical_fit(root, settings, parent, manifest.rows, paths, reviewed=bool(saved))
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
    td = write_clean(out, clean, settings, paths, root, parent, window, policy=provenance["policy"])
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
    """Replay pinned evidence or scan development files. Never overwrite reviewed artifacts."""
    check_output(cfg)
    base = Path(cfg["output"]).resolve() / "target_integrity" / VERSION
    require(base.resolve() == base, "Target output cannot be a symlink")
    base.mkdir(parents=True, exist_ok=True)
    accepted = cfg.get("accepted_target")
    require(accepted or cfg["mode"] == "audit", "Run review-target in AUDIT and set accepted_target first")
    with FileLock(base / ".writer.lock", timeout=0):
        require(not (accepted and cfg.get("fresh_target_scan")), "Clear accepted_target for a fresh scan")
        saved = pinned_review(base, accepted, code) if accepted else None
        # Keep failed attempts private for diagnosis. Only complete bundles get a content ID.
        out = Path(tempfile.mkdtemp(prefix="attempt-", dir=base))
        try:
            result = _derive(repo, cfg, code, commit, out, saved)
        except Exception as exc:
            save_json(dict(blocked=True, error=str(exc)), out / "blocked.json")
            raise ValueError(f"Target blocked. Inspect {out}. {exc}") from exc
        target_id = result.review["target_id"]
        dest = saved[0] if saved else base / target_id
        if not accepted and not dest.exists():
            out.rename(dest)
        else:
            shutil.rmtree(out)
        result.directory = dest
        require(not accepted or accepted == target_id, "Target identity changed. Repeat review-target without accepted_target.")
        require(not dest.is_symlink() and dest.is_dir(), "Reviewed target missing. Repeat review-target without accepted_target.")
        result.verify(target_id)
        return result
