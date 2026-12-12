"""One read per linked full source image, including quarantined images."""

import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from pydicom.errors import InvalidDicomError

from sanvia.stage2.preprocessing import pixels
from sanvia.stage2.stage1_artifacts import require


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


def inventory(rows, root, raster, issues):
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
        try:
            hashes = inspect_file(path, r.get("correspondence", {}).get("sha256"))
        except (ValueError, OSError, RuntimeError, InvalidDicomError, AttributeError, Image.DecompressionBombError) as exc:
            files[image]["quarantine"] = f"unreadable or unverified image: {exc}"
            issues.append(str(exc))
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
