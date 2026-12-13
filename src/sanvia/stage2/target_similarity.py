"""Second pass on VinDr development dHash collisions only. No image data is persisted."""

import hashlib
import logging
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import numpy as np
from PIL import Image

from sanvia.stage2.preprocessing import pixels
from sanvia.stage2.stage1_artifacts import development_path, require

LOG = logging.getLogger("sanvia.stage2.target_integrity")
SIDE = 256
# A fixed precautionary exclusion rule, independent of outcomes and class labels.
CUTOFF = 0.98


def _standardized(images, ref):
    path = development_path(images, ref)
    content = path.read_bytes()
    require(hashlib.sha256(content).hexdigest() == ref["sha256"], "Target changed during similarity screening")
    x, _ = pixels(path, content)
    small = Image.fromarray(x).resize((SIDE, SIDE), Image.Resampling.BILINEAR)
    values = np.asarray(small, dtype=np.float64)
    centered = values - values.mean()
    norm = np.sqrt(np.sum(centered**2))
    return centered / norm if norm > 0 and np.isfinite(norm) else None


def _score(a, b):
    if a is None or b is None:
        return None
    return round(min(1.0, abs(float(np.sum(a * b)))), 8)


def screen_cross_split(candidates, images, workers, saved=None):
    """Test every train-validation pair in each shared bucket, without transitive exclusions."""
    reasons = defaultdict(set)
    for digest, group in candidates["decoded_sha256"].items():
        if len({r["partition"] for r in group}) > 1:
            for ref in group:
                reasons[ref["study_id"]].add("decoded_sha256:" + digest)

    groups = {k: v for k, v in candidates["difference_hash"].items() if len({r["partition"] for r in v}) > 1}
    pairs = []
    if groups:
        LOG.info(
            "Second pass: %d shared difference hashes, %d development projections", len(groups), sum(map(len, groups.values()))
        )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for idx, (digest, group) in enumerate(groups.items(), 1):
            train = [r for r in group if r["partition"] == "train"]
            val = [r for r in group if r["partition"] == "validation"]
            require(train and val and len(train) + len(val) == len(group), "Unexpected target partition")
            if saved is None:
                features = dict(zip((r["relative_path"] for r in group), pool.map(lambda r: _standardized(images, r), group)))
            for a, b in product(train, val):
                left, right = a["relative_path"], b["relative_path"]
                if saved is None:
                    score = _score(features[left], features[right])
                else:
                    record = saved[len(pairs)]
                    require((record["train"], record["validation"]) == (left, right), "Similarity pair changed")
                    score = record["abs_correlation"]
                    require(score is None or 0 <= score <= 1, "Invalid similarity evidence")
                quarantine = score is None or score >= CUTOFF
                if quarantine:
                    for ref in (a, b):
                        reasons[ref["study_id"]].add("difference_hash:" + digest)
                pairs.append(
                    dict(difference_hash=digest, train=left, validation=right, abs_correlation=score, quarantine=quarantine)
                )
            if idx % 25 == 0 or idx == len(groups):
                LOG.info("Second pass %d/%d groups, %d pairs screened", idx, len(groups), len(pairs))
    require(saved is None or len(saved) == len(pairs), "Unexpected similarity evidence")
    return reasons, dict(method="absolute Pearson correlation", bilinear_side=SIDE, cutoff=CUTOFF, pairs=pairs)
