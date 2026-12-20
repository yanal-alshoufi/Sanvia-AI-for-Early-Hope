"""Build the expanded comparison from the effective reviewed target only."""

from __future__ import annotations

import copy
import hashlib
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import yaml
from torchvision import __version__ as vision_version

from sanvia.clean_stage1.selection import POLICY, SEEDS
from sanvia.stage2.stage1_artifacts import require
from sanvia.stage2.target_integrity import VERSION, review_target
from sanvia.utils.config import config_hash
from sanvia.utils.io import load_json, sha256_file, to_jsonable

ORIGINAL = ("ResNet50", "DenseNet121", "InceptionV3", "MobileNetV3-Large", "EfficientNet-B4", "EfficientNetV2-S")
NEW = (("ConvNeXt-Tiny", "convnext_tiny", "ConvNeXt_Tiny_Weights"), ("Swin-V2-T", "swin_v2_t", "Swin_V2_T_Weights"))
NAMES = ORIGINAL + tuple(n for n, _, _ in NEW)


def expand(config):
    cfg = copy.deepcopy(config)
    specs = cfg["backbones"]
    require(len(specs) == 6 and {b["name"] for b in specs} == set(ORIGINAL), "Historical roster changed")
    for name, builder, enum in NEW:
        specs.append(dict(name=name, builder=builder, weights_enum=enum, weights_name="IMAGENET1K_V1", feature_dim=768))
    for spec in specs:
        spec["input_size"] = 384
    cfg["selection"] = dict(POLICY)
    cfg["training"].update(amp=False, num_workers=0, batch_size=8, effective_batch_size=16)
    return cfg


def load_target(repo, stage2, pin, code, commit):
    # The audit record identifies the target only. It cannot authorize a training run.
    decision = load_json(pin)
    cfg = yaml.safe_load((repo / "configs/stage2/default.yaml").read_text())
    cfg.update(output=str(stage2), accepted_target=decision["target_id"], mode="audit", fresh_target_scan=False)
    require(cfg["accepted_target"] and not cfg["pair_override"], "An accepted clean target is required")
    target = review_target(repo, cfg, code, commit)
    target.verify(cfg["accepted_target"])
    td = target.snapshot.data
    require(
        target.directory.parent.name == VERSION
        and target.review.get("scan_id")
        and td.dataset_manifest_hash == decision["target_manifest"]
        and td.split_id == decision["target_split"],
        "The effective V2 target does not match the pinned split",
    )
    return target


def protocol_record(target, cfg, code, commit):
    td = target.snapshot.data
    return to_jsonable(
        dict(
            version="clean-stage1-v1",
            code=code,
            commit=commit,
            torch=str(torch.__version__),
            torchvision=vision_version,
            mode="ImageNet-1K",
            target_id=target.review["target_id"],
            split=td.split_id,
            dataset=td.dataset_id,
            manifest=td.dataset_manifest_hash,
            official_test_used=False,
            historical_selection_only=target.snapshot.selected,
            selection=POLICY,
            seeds=SEEDS,
            models=cfg["backbones"],
            training=cfg["training"],
            preprocessing=cfg["data"]["preprocessing"],
            augmentation=cfg["data"]["augmentation"],
            fitted=target.review["fitted"],
            retained=target.review["summary"]["retained"],
        )
    )


def source_digest(repo):
    return config_hash({str(p.relative_to(repo)): sha256_file(p) for p in sorted((repo / "src/sanvia").rglob("*.py"))}, 64)


def development_files(td):
    hashes = td.extras["verified_png_hashes"]
    jobs = {}
    previous = set()
    for part, frame in (("train", td.train_df), ("validation", td.val_df)):
        require(set(frame.final_split) == {part} and set(frame.official_split) == {"training"}, "Non-development row")
        current = set(frame.study_id)
        require(not previous.intersection(current), "Study crosses splits")
        previous.update(current)
        for view in ("cc", "mlo"):
            for raw in frame[view + "_image_path"]:
                path = str(raw)
                require(path in hashes, "Missing reviewed image fingerprint")
                jobs[path] = hashes[path]
    return jobs


def cache_images(td, cache: Path, *, reuse_verified=False):
    """Copy only retained development bytes into the ephemeral Colab disk, keyed by verified digest."""
    jobs = development_files(td)
    require(cache.resolve() == cache.absolute(), "Unsafe local cache directory")
    cache.mkdir(parents=True, exist_ok=True)

    def one(job):
        path, digest = job
        dest = cache / (digest + ".png")
        require(not dest.is_symlink(), "Unsafe local cache entry")
        if reuse_verified and dest.is_file() and sha256_file(dest) == digest:
            return path, str(dest)
        data = Path(path).read_bytes()
        require(hashlib.sha256(data).hexdigest() == digest, "VinDr development image changed")
        if reuse_verified or not dest.exists() or sha256_file(dest) != digest:
            require(shutil.disk_usage(cache).free > len(data) + 2**30, "Local disk low. Disable caching and rerun setup.")
            tmp = cache / (config_hash(path, 64) + ".tmp")
            require(not tmp.is_symlink(), "Unsafe local cache temporary file")
            tmp.write_bytes(data)
            tmp.replace(dest)
        return path, str(dest)

    with ThreadPoolExecutor(max_workers=3) as pool:
        mapped = {}
        for i, (path, local) in enumerate(pool.map(one, jobs.items()), 1):
            mapped[path] = local
            if i % 250 == 0 or i == len(jobs):
                print(f"Verified VinDr development PNGs {i}/{len(jobs)}", flush=True)
    result = copy.copy(td)
    result.train_df, result.val_df = td.train_df.copy(), td.val_df.copy()
    for frame in (result.train_df, result.val_df):
        for view in ("cc", "mlo"):
            col = view + "_image_path"
            frame[col] = [mapped[str(p)] for p in frame[col]]
    result.extras = dict(td.extras, verified_png_hashes={mapped[k]: v for k, v in jobs.items()})
    return result
