"""CMMD-only verified same-breast pairing and detached symmetric FIFO negatives."""

from collections import Counter

import torch
import torch.nn.functional as F
from torch import nn

from sanvia.stage2.stage1_artifacts import require


class PairingBlocked(ValueError):
    """Insufficient positive pairs or independent negatives."""


def pairs(ds):
    require(ds.split == "train", "Contrastive pairs require training membership")
    keys = {}
    failures = Counter()
    multiplicity = Counter(r["sample_id"] for r in ds.rows)
    for r in ds.rows:
        sid = r["sample_id"]
        ids = r["views"]
        if len(ids) != 2 or not all(ids) or len(set(ids)) != 2 or multiplicity[sid] != 1:
            failures["missing_or_ambiguous"] += 1
            continue
        images = [ds.index[i] for i in ids]
        if not (
            r["eligible"]
            and r["split"] == "train"
            and r["official_split"] != "test"
            and r["patient_id"]
            and r["study_id"]
            and r["tasks"]["pathology"][0]["mask"]
            and images[0]["laterality"] in ("L", "R")
            and images[0]["laterality"] == images[1]["laterality"]
            and all(
                v["dataset_id"] == "CMMD"
                and v["image_id"] == i
                and v["breast_id"] == sid
                and v["patient_id"] == r["patient_id"]
                and v["study_id"] == r["study_id"]
                and v["final_split"] == "train"
                and v["official_split"] != "test"
                and v["view_position"] == view
                and v["image_type"] == "full"
                and len(v["sha256"]) == 64
                and len(v["decoded_sha256"]) == 64
                for i, v, view in zip(ids, images, ("CC", "MLO"))
            )
            and all(images[0][k] != images[1][k] for k in ("sha256", "decoded_sha256"))
        ):
            failures["identity_or_membership"] += 1
            continue
        tokens = {("patient", r["patient_id"]), ("study", r["study_id"]), ("breast", sid)}
        tokens.update(
            (k, v[k])
            for v in images
            for k in ("image_id", "sha256", "decoded_sha256", "duplicate_group", "difference_hash")
            if v.get(k)
        )
        keys[sid] = frozenset(tokens)
    return keys, dict(eligible=len(keys), invalid=dict(failures))


def projection(dim):
    return nn.Sequential(nn.Linear(dim, 512), nn.GELU(), nn.Linear(512, 128))


class Queue:
    def __init__(self, capacity=256, temperature=0.1, state=None):
        self.capacity = capacity
        self.temperature = temperature
        self.keys, self.z = state if state else ([], None)
        require(
            len(self.keys) <= capacity
            and (
                (not self.keys and self.z is None)
                or (
                    self.z is not None
                    and self.z.shape == (len(self.keys), 2, 128)
                    and not self.z.requires_grad
                    and torch.isfinite(self.z).all()
                )
            ),
            "Invalid queue",
        )

    def state(self):
        return self.keys, None if self.z is None else self.z.detach().cpu()

    def loss(self, head, features, keys):
        z = F.normalize(head(features).float(), dim=-1)
        require(torch.isfinite(z).all() and (z.norm(dim=-1) > 0).all(), "Invalid contrastive projection")
        bank = z if self.z is None else torch.cat((z, self.z.to(z.device)))
        mask = torch.tensor(
            [[i == j or a.isdisjoint(b) for j, b in enumerate(keys + self.keys)] for i, a in enumerate(keys)], device=z.device
        )
        negatives = mask.sum(1) - 1
        valid = negatives > 0
        pending = (keys, z.detach())
        if not valid.any():
            return None, pending, []
        labels = torch.arange(len(z), device=z.device)

        def direction(a, b):
            logits = (z[:, a] @ bank[:, b].T / self.temperature).masked_fill(~mask, -torch.inf)
            return F.cross_entropy(logits[valid], labels[valid])

        return (direction(0, 1) + direction(1, 0)) / 2, pending, negatives[valid].tolist()

    def commit(self, items):
        for keys, z in items:
            self.keys = (self.keys + keys)[-self.capacity :]
            bank = z if self.z is None else torch.cat((self.z.to(z.device), z))
            self.z = bank[-self.capacity :].detach().clone()
