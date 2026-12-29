"""Per-draw affine geometry, independent of worker lifetime and RNG streams."""

import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from sanvia.data.dataset import PairedAugmenter
from sanvia.stage2.stage1_artifacts import require
from sanvia.stage3.config import digest
from sanvia.stage3.dataset import Pairs, collate
from sanvia.stage3.geometry import augmentation, points, target, transform
from sanvia.stage3.integrity import VIEWS

from .cohort import MicroBatches
from .images import normalized, read


def policy(c, historical):
    if c["aug"] == "AUG0":
        return None
    if c["aug"] == "AUG2":
        return historical
    cfg = c["augmentation"].copy()
    if c["aug"] == "AUG3":
        cfg.update(p_noise=0.15, gaussian_noise_std=0.003)
    require(
        0 <= cfg["rotation_degrees"] <= 5
        and 0 <= cfg["translate_fraction"] <= 0.03
        and 0.9 <= min(cfg["scale_range"]) <= max(cfg["scale_range"]) <= 1
        and all(0 <= cfg[k] <= 1 for k in ("p_geometric", "p_photometric", "p_noise")),
        "Unsafe geometry",
    )
    return cfg


def augment(x, m, c, aug, epoch, sample, view, draw, training):
    mat = np.asarray(m["matrix"])
    if not training or aug is None:
        return x, mat
    seed = int(digest([c["seed"], epoch, sample, "pair" if c["share"] else view, draw])[:15], 16)
    old = random.getstate()
    try:
        with torch.random.fork_rng(devices=[]):
            random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            op = PairedAugmenter(aug)
            p = op._sample()
            s = x.size(-1)
            left, t, r, b = m["bounds"]
            corners = points([[left, t], [r, t], [r, b], [left, b]], mat)
            if c["share"]:
                corners = np.array([[0.0, 0.0], [0.0, s], [s, s], [s, 0.0]])
            for _ in range(12):
                a = augmentation(p, s)
                warped = points(corners, a)
                if warped.min() >= -1e-6 and warped.max() <= s + 1e-6:
                    break
                p["angle"] *= 0.8
                p["tx"] *= 0.75
                p["ty"] *= 0.75
                p["scale"] = max(aug["scale_range"][0], min(0.995, p["scale"]))
            else:
                p["geo"] = False
                a = np.eye(3)
            return op._apply(x, p), a @ mat
    finally:
        random.setstate(old)


class BreastDataset(Pairs):
    def __init__(self, td, split, index, c, boxes, spec):
        super().__init__(td, split, index, c, boxes)
        self.spec = spec
        self.frame = td.train_df if split == "train" else td.val_df
        self.aug = policy(c, td.extras["protocol"]["augmentation"]) if split == "train" and not c["screen"] else None

    def __getitem__(self, item):
        i, draw, epoch = item if isinstance(item, tuple) else (item, 0, 1)
        row = self.rows[i]
        b = dict(
            sample_id=row["sample_id"],
            study_id=row["study_id"],
            age=self.age[i],
            y3=row["birads_3class"],
            y5=row["birads_5class"],
            density=row["density_4class"],
        )
        if self.features is not None:
            return dict(b, features=[torch.from_numpy(a[i].copy()) for a in self.features])
        images = []
        refs = []
        loc = []
        valid = []
        for v in VIEWS:
            key = row[v + "_image_id"]
            m = self.index[key]
            s = self.c["resolution"]
            x, mat = augment(read(m, s), m, self.c, self.aug, epoch, row["sample_id"], v, draw, self.split == "train")
            images.append(normalized(x, self.spec))
            if self.c["local"]:
                refs.append(dict(id=key, native=m["native"], inverse=np.linalg.inv(mat), shape=m["shape"], flip=m["flip"]))
                boxes = self.boxes.get(key, []) if self.c["supervise"] and self.split == "train" else []
                mask, lost = target(boxes, mat, s, s // 16)
                ok = (
                    bool(boxes)
                    and not lost
                    and all(np.all((a >= -1e-5) & (a <= s + 1e-5)) for a in (transform(z, mat) for z in boxes))
                )
                valid.append(ok)
                loc.append(mask)
        if loc:
            b.update(loc_valid=torch.tensor(valid), loc=torch.stack(loc))
        return dict(b, images=torch.stack(images), refs=refs)


def loader(ds, c, train):
    require(not train or ds.split == "train", "Do not sample validation")
    n = c["workers"]
    args = dict(batch_sampler=MicroBatches(ds.frame, c)) if train else dict(batch_size=c["physical"], shuffle=False)
    return DataLoader(
        ds,
        num_workers=n,
        collate_fn=collate,
        pin_memory=torch.cuda.is_available(),
        generator=torch.Generator().manual_seed(c["seed"]),
        persistent_workers=n > 0,
        prefetch_factor=c["prefetch"] if n else None,
        **args,
    )
