"""Bind private source similarity decisions to the two actual images and the reviewed VinDr target."""

from __future__ import annotations

import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from sanvia.stage2.stage1_artifacts import require
from sanvia.utils.config import config_hash
from sanvia.utils.io import load_json

TARGET = "VinDr development"
METHOD = "foreground-ssim-ncc-v1"
HASHES = ("sha256", "decoded_sha256", "difference_hash")
AUTO = "duplicate candidate patient group"


def endpoint(name, image, record):
    # A new side mapping cannot override the independent CMMD gates. Bind the original
    # and canonical identities, path, partition and all image digests to each decision.
    fields = ("path", "patient", "original_patient", "study", "partition")
    return dict(dataset=name, image=image, **{k: record.get(k, "") for k in (*fields, *HASHES)})


def enumerate_pairs(sources, development=None):
    """Expand each bucket, including every owner across collections. Skip target-only pairs."""
    buckets = defaultdict(list)
    for name, images in sources.items():
        for image, row in images.items():
            if row.get("difference_hash"):
                buckets[row["difference_hash"]].append(endpoint(name, image, row))
    for rel, row in (development or {}).items():
        if row["difference_hash"] in buckets:
            buckets[row["difference_hash"]].append(endpoint(TARGET, rel, row))
    pairs = {}
    for digest in sorted(buckets):
        members = sorted(buckets[digest], key=lambda x: (x["dataset"], x["image"]))
        for a, b in combinations(members, 2):
            if a["dataset"] == b["dataset"] == TARGET:
                continue
            pair = [a, b]
            pairs[config_hash(pair, 64)] = pair
    return pairs


def exact(pair):
    a, b = pair
    return any(a[k] == b[k] for k in HASHES[:2])


def test_member(pair):
    return any(ref["dataset"] != TARGET and ref["partition"] not in {"train", "unspecified"} for ref in pair)


def validate_vote(vote):
    require(
        vote["decision"] in {"distinct", "quarantine"}
        and all(isinstance(vote[k], str) and vote[k].strip() for k in ("reviewer", "reason", "time")),
        "Incomplete private decision",
    )
    pair = vote["pair"]
    require(not exact(pair), "Exact duplicates cannot be adjudicated as similarity candidates")
    if vote["decision"] == "distinct":
        scores = vote["scores"]
        require(
            not test_member(pair)
            and vote.get("viewed") is True
            and scores
            and all(isinstance(scores[k], (int, float)) and -1 <= scores[k] <= 1 for k in ("ssim", "ncc")),
            "Distinct requires valid metrics and visual review of both non-test images",
        )


def decision_file(output, pin):
    require(isinstance(pin, str) and re.fullmatch("[0-9a-f]{64}", pin), "Invalid source review ID")
    return Path(output) / "source_reviews" / "sealed" / (pin + ".json")


def load_votes(cfg):
    pin = cfg.get("source_review_id")
    if pin is None:
        return {}
    record = load_json(decision_file(cfg["output"], pin))
    require(
        config_hash(record, 64) == pin
        and record["method"] == METHOD
        and cfg.get("accepted_target")
        and record["target_id"] == cfg["accepted_target"],
        "Source review changed or wrong target",
    )
    votes = record["votes"]
    require(votes, "Empty source review")
    for key, vote in votes.items():
        require(config_hash(vote["pair"], 64) == key, "Source review pair mismatch")
        validate_vote(vote)
    return votes


def apply_votes(name, files, votes):
    """Only reconsider the automatic dHash quarantine. Preserve every other exclusion."""
    if not votes:
        return
    blocked = set()
    # Exact groups remain mandatory even if another digest is different.
    for kind in HASHES[:2]:
        seen = {}
        for row in files.values():
            digest = row.get(kind)
            if not digest:
                continue
            if digest in seen:
                blocked.update((seen[digest], row["patient"]))
            seen[digest] = row["patient"]
    for key, pair in enumerate_pairs({name: files}).items():
        if votes.get(key, {}).get("decision") != "distinct":
            blocked.update(r["patient"] for r in pair)
    excluded = {r["patient"] for v in votes.values() if v["decision"] == "quarantine" for r in v["pair"] if r["dataset"] == name}
    for row in files.values():
        if row["quarantine"] == AUTO and row["patient"] not in blocked:
            row["quarantine"] = ""
        if row["patient"] in excluded and not row["quarantine"]:
            row["quarantine"] = "reviewed precautionary source patient exclusion"


def reconcile_cross(sources, development, votes):
    pairs = enumerate_pairs(sources, development)
    require(votes.keys() <= pairs.keys(), "Stale similarity decisions. Recheck image membership and hashes.")
    pending = set()
    report = {}
    for key, pair in pairs.items():
        vote = votes.get(key)
        if vote:
            require(pair == vote["pair"], "Source pair changed")
            if vote["decision"] == "quarantine":
                require(
                    all(sources[r["dataset"]][r["image"]]["quarantine"] for r in pair if r["dataset"] != TARGET),
                    "Incomplete source quarantine",
                )
        status = vote["decision"] if vote else ("exact" if exact(pair) else "pending")
        if pair[0]["dataset"] != pair[1]["dataset"] and not vote:
            pending.add(pair[0]["difference_hash"])
        report[key] = dict(pair=pair, status=status)
    return report, pending
