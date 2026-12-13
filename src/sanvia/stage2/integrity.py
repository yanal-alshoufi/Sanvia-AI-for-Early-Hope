"""One read per linked full source image, including quarantined images."""

import hashlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import PIL
import pydicom
from PIL import Image
from pydicom.errors import InvalidDicomError

from sanvia.stage2.preprocessing import pixels
from sanvia.stage2.source_scan import BATCH, Progress, check_workers, completed
from sanvia.stage2.stage1_artifacts import require
from sanvia.utils.config import config_hash
from sanvia.utils.io import load_json, save_json, sha256_file


def inspect_file(path, expected=None):
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    require(not expected or expected == digest, f"Correspondence SHA-256 mismatch {path}")
    pixel, meta = pixels(path, content)
    decoded = hashlib.sha256(str(pixel.shape).encode())
    decoded.update(pixel.astype("<f4", copy=False))
    thumbnail = np.asarray(Image.fromarray(pixel).resize((9, 8), Image.Resampling.BILINEAR))
    return dict(
        meta,
        sha256=digest,
        decoded_sha256=decoded.hexdigest(),
        difference_hash=np.packbits(thumbnail[:, 1:] > thumbnail[:, :-1]).tobytes().hex(),
    )


def _inspect_source(job, previous):
    image, path, expected = job
    try:
        if image in previous:
            cached = previous[image]
            digest = sha256_file(path)
            require(not expected or expected == digest, f"Correspondence SHA-256 mismatch {path}")
            require(digest == cached["sha256"], "Source bytes changed during resume. Check release and version.")
            return cached, None
        return inspect_file(path, expected), None
    except (ValueError, OSError, RuntimeError, InvalidDicomError, AttributeError, Image.DecompressionBombError) as exc:
        return None, str(exc)


def _scan(jobs, workers, checkpoint, name):
    """Reuse only completed, checksummed batches after rehashing current files."""
    check_workers(workers)
    progress = Progress(name, "image integrity", len(jobs), workers)
    if checkpoint:
        require(checkpoint.resolve() == checkpoint.absolute(), "Unsafe source checkpoint directory")
        checkpoint.mkdir(parents=True, exist_ok=True)
        decoder = [
            sha256_file(Path(__file__)),
            sha256_file(Path(__file__).with_name("preprocessing.py")),
            np.__version__,
            PIL.__version__,
            pydicom.__version__,
        ]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for offset in range(0, len(jobs), BATCH):
            batch = jobs[offset : offset + BATCH]
            previous = {}
            if checkpoint:
                key = config_hash(dict(decoder=decoder, batch=batch), 64)
                path = checkpoint / f"{key}.json"
                require(not path.is_symlink() and not path.with_suffix(".json.tmp").is_symlink(), "Unsafe source batch")
                if path.exists():
                    saved = load_json(path)
                    previous = saved["images"]
                    require(
                        saved["checksum"] == config_hash(dict(key=key, images=previous), 64)
                        and set(previous) == {job[0] for job in batch},
                        "Damaged source batch. Inspect partial checks.",
                    )
            results = {}
            for index, result in completed(pool, partial(_inspect_source, previous=previous), batch, progress):
                image = batch[index][0]
                results[image] = result
                progress.reused += int(image in previous and result[0] is not None)
                progress.errors += int(result[0] is None)
            # Persist only metadata. Never cache failed reads or reuse linkage/label decisions.
            if checkpoint and not previous and all(h is not None for h, _ in results.values()):
                images = {i: v[0] for i, v in results.items()}
                save_json(dict(images=images, checksum=config_hash(dict(key=key, images=images), 64)), path)
            for image, _, _ in batch:
                yield image, *results[image]


def inventory(rows, root, raster, issues, *, workers=3, checkpoint=None, name="Source"):
    jobs = []
    files = {}
    buckets = defaultdict(list)
    for r in rows:
        if r["image_type"] != "full":
            continue
        image = r["image"]
        path = Path(r["path"])
        patient = r.get("canonical", r["patient"])
        info = dict(
            image=image,
            patient=patient,
            original_patient=r["patient"],
            path=path.resolve().relative_to(root).as_posix(),
            side=r["side"],
            view=r["view"],
            study=r["study"],
            partition=r["official_split"],
        )
        if image in files:
            if any(files[image][k] != v for k, v in info.items()):
                issues.append(f"Inconsistent image attribution {image}")
                files[image]["quarantine"] = "conflicting image identity"
            continue
        files[image] = dict(info, quarantine=r.get("quarantine", ""))
        jobs.append((image, path, r.get("correspondence", {}).get("sha256")))
    for image, hashes, error in _scan(jobs, workers, checkpoint, name):
        if hashes is None:
            files[image]["quarantine"] = f"unreadable or unverified image: {error}"
            issues.append(error)
            continue
        files[image].update(hashes)
        for key in ("sha256", "decoded_sha256", "difference_hash"):
            buckets[key, hashes[key]].append(image)
    duplicates = []
    quarantined = set()
    for (kind, digest), ids in buckets.items():
        if len(ids) < 2:
            continue
        groups = {files[i]["patient"] for i in ids}
        duplicates.append(dict(kind=kind, digest=digest, images=ids, patient_groups=sorted(groups)))
        quarantined.update(groups)
    if duplicates and not raster:
        issues.append("Duplicate candidates require review")
    for info in files.values():
        if info["patient"] in quarantined:
            info["quarantine"] = info["quarantine"] or "duplicate candidate patient group"
    return files, duplicates


def coverage(samples, tasks, issues):
    counts = []
    for split in ("train", "validation"):
        rows = [s for s in samples if s["split"] == split and s["eligible"]]
        for k, t in tasks.items():
            support = [0] * len(t["classes"])
            for s in rows:
                for v in s["tasks"][k]:
                    if t["loss"] == "bce":
                        for j, m in enumerate(v["mask"]):
                            support[j] += int(m)
                    elif v["mask"]:
                        support[v["y"]] += 1
            counts.append(
                dict(split=split, task=k, labels=sum(support), samples=len(rows), classes=dict(zip(t["classes"], support)))
            )
    if not any(t["loss"] == "ce" and all(r["labels"] for r in counts if r["task"] == k) for k, t in tasks.items()):
        issues.append("Insufficient multiclass supervision across training and validation")
    return counts
