"""Local gray arrays, immutable geometry and reproducible per-epoch training transforms."""

import os
import random
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, default_collate
from tqdm.auto import tqdm

from sanvia.data.dataset import PairedAugmenter, age_features_for
from sanvia.data.png_io import load_png_array
from sanvia.data.preprocessing import imagenet_normalize, replicate_channels
from sanvia.stage2.stage1_artifacts import require
from sanvia.utils.io import load_json, save_json, sha256_file

from .config import digest
from .geometry import augmentation, points, prepare, target, transform
from .integrity import VIEWS, validate


def store_array(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
    os.replace(tmp, path)


def load_array(path):
    return np.load(path, allow_pickle=False, mmap_mode="r")


def key(td, c, code):
    return digest(
        [
            td.dataset_manifest_hash,
            td.split_id,
            code,
            td.normalizer.to_dict(),
            td.extras["protocol"]["preprocessing"],
            {k: c[k] for k in ("schema", "resolution", "crop", "margin", "orient", "window", "clahe")},
        ]
    )


def build(td, c, root, code, boxes, preview=False):
    jobs = validate(td)
    pre = td.extras["protocol"]["preprocessing"]
    cache_id = key(td, c, code)
    base = root / cache_id
    native = root / digest([td.dataset_manifest_hash, td.split_id, c["schema"], code]) / "native"
    rows = []
    for frame in [td.train_df, td.val_df]:
        records = frame.to_dict("records")
        if preview:
            records = [
                max(
                    (r for r in records if r["laterality"] == side),
                    key=lambda r: sum(len(boxes.get(r[v + "_image_id"], ())) for v in VIEWS),
                )
                for side in ("L", "R")
                if side in set(frame.laterality)
            ]
        rows.extend(records)
    work = [(r, v) for r in rows for v in VIEWS]
    base.mkdir(exist_ok=True, parents=True)
    if not preview and not any(base.glob("*.npy")):
        from .profiling import space

        require(
            shutil.disk_usage(base).free > space(td, c) + 2**30,
            "Insufficient free SSD for estimated cache. Use a larger runtime.",
        )

    def one(item):
        row, v = item
        name = row[v + "_image_id"]
        path = Path(row[v + "_image_path"])
        sha = jobs[str(path)]
        stem = digest([name, sha])
        file = base / (stem + ".npy")
        original = native / (stem + ".npy")
        stamp = file.with_suffix(".json")
        raw = None
        if c["local"] or preview:
            check = original.with_suffix(".json")
            if not check.exists() or not original.exists() or sha256_file(original) != load_json(check)["checksum"]:
                raw, _ = load_png_array(path, expected_sha256=sha)
                store_array(original, raw)
                save_json(dict(checksum=sha256_file(original)), check)
        meta = load_json(stamp) if stamp.exists() else {}
        if not file.exists() or meta.get("checksum") != sha256_file(file):
            require(shutil.disk_usage(base).free > 2**30, "Less than 1 GiB free. Clear an unused local cache.")
            if raw is None:
                check = original.with_suffix(".json")
                if original.exists() and check.exists() and sha256_file(original) == load_json(check)["checksum"]:
                    raw = load_array(original)
                else:
                    raw = load_png_array(path, expected_sha256=sha)[0]
            x, meta = prepare(raw, row["laterality"], td.normalizer, pre, c)
            meta["source"] = sha
            store_array(file, x)
            meta["checksum"] = sha256_file(file)
            save_json(meta, stamp)
        require(
            meta["source"] == sha and tuple(meta["shape"][::-1]) == tuple(td.extras["dimensions"][row[v + "_image_relpath"]]),
            "Cache geometry mismatch",
        )
        return name, dict(meta, path=str(file), native=str(original))

    with ThreadPoolExecutor(max_workers=3) as pool:
        index = dict(tqdm(pool.map(one, work), total=len(work), desc="Verify / stage", mininterval=3))
    lost = 0
    for name, m in index.items():
        mat = np.asarray(m["matrix"])
        require(np.allclose(mat @ np.asarray(m["inverse"]), np.eye(3)), "Inverse transform failed")
        x, y, u, v = m["bounds"]
        for a, b, d, e in boxes.get(name, []):
            corners = [[a, b], [d, e]]
            require(np.allclose(points(points(corners, mat), np.asarray(m["inverse"])), corners, atol=1e-5), "Round trip failed")
            lost += int(a < x or b < y or d > u or e > v)
    areas = [m["area"] for m in index.values()]
    audit = dict(
        cache=cache_id,
        images=len(index),
        geometry_hash=digest(
            {name: {k: m[k] for k in ("bounds", "matrix", "inverse", "shape", "source", "checksum")} for name, m in index.items()}
        ),
        area_quantiles=np.percentile(areas, [0, 5, 50, 95, 100]) if c["crop"] else None,
        fallbacks=sum(m["fallback"] for m in index.values()),
        lost_or_clipped=lost,
    )
    return index, audit, rows


class Pairs(Dataset):
    def __init__(self, td, split, index, c, boxes):
        require(split in ("train", "validation"), "Official test locked")
        frame = td.train_df if split == "train" else td.val_df
        require(set(frame.final_split) == {split} and set(frame.official_split) == {"training"}, "Non-development sample")
        self.rows = frame.to_dict("records")
        self.age = (
            torch.from_numpy(age_features_for(frame, td.age_processor))
            if td.age_enabled
            else torch.tensor([[0.0, 1.0]] * len(frame))
        )
        self.index, self.c, self.boxes = index, c, boxes
        self.split = split
        self.categories = {
            key: [i["category"] for i in row["lesions"]] for key, row in td.extras.get("spatial", {}).items() if key in boxes
        }
        self.pre = td.extras["protocol"]["preprocessing"]
        aug = td.extras["protocol"]["augmentation"]
        self.aug = PairedAugmenter(aug) if split == "train" and not c["screen"] and aug["enabled"] else None
        self.epoch = torch.zeros(1, dtype=torch.long).share_memory_()
        self.features = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        b = dict(age=self.age[i], sample_id=row["sample_id"], study_id=row["study_id"])
        for t in ("birads", "density"):
            valid = bool(row[t + "_valid"])
            b[t] = int(row[t + "_encoded"]) if valid else -1
            b[t + "_mask"] = valid
        if self.features is not None:
            b["features"] = [torch.from_numpy(np.array(a[i], dtype=np.float32)) for a in self.features]
            return b
        images, loc, refs, counts, clipping = [], [], [], [], []
        seed = self.c["seed"] + 1000003 * int(self.epoch[0]) + i
        if self.aug:
            py = random.getstate()
            random.seed(seed)
        with torch.random.fork_rng(devices=[], enabled=self.aug is not None):
            if self.aug:
                torch.random.default_generator.manual_seed(seed)
            for j, v in enumerate(VIEWS):
                name = row[v + "_image_id"]
                meta = self.index[name]
                x = torch.from_numpy(np.array(load_array(meta["path"])))
                mat = np.array(meta["matrix"])
                if self.aug:
                    if j == 0 or not self.aug.cfg.get("share_params_across_views"):
                        p = self.aug._sample()
                    x = self.aug._apply(x, p)
                    mat = augmentation(p, x.size(-1)) @ mat
                images.append(imagenet_normalize(replicate_channels(x), self.pre["imagenet_mean"], self.pre["imagenet_std"]))
                if self.c["local"]:
                    size = x.size(-1)
                    boxes = self.boxes.get(name, ())
                    mask, lost = target(boxes, mat, size, size // 16)
                    partial = sum(
                        any(a < 0 for a in b[:2]) or any(a > size for a in b[2:]) for b in (transform(box, mat) for box in boxes)
                    )
                    clipping.append([lost, partial - lost])
                    counts.append(len(boxes) if self.split == "train" and self.c["supervise"] and not partial else 0)
                    loc.append(mask)
                    refs.append(
                        dict(
                            native=meta["native"],
                            inverse=np.linalg.inv(mat),
                            shape=meta["shape"],
                            flip=meta["flip"],
                            id=name,
                        )
                    )
        if self.aug:
            random.setstate(py)
        b.update(images=torch.stack(images), refs=refs)
        if loc:
            b["loc"] = torch.stack(loc)
            b["lesions"] = torch.tensor(counts)
            b["loc_valid"] = b["lesions"] > 0
            b["clipping"] = torch.tensor(clipping)
        return b


def collate(rows):
    refs = [r.pop("refs", []) for r in rows]
    return dict(default_collate(rows), refs=refs)


def loader(ds, c, shuffle):
    n = c["workers"]
    return DataLoader(
        ds,
        batch_size=c["physical"],
        shuffle=shuffle,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(c["seed"]),
        num_workers=n,
        persistent_workers=n > 0,
        prefetch_factor=c["prefetch"] if n else None,
        pin_memory=torch.cuda.is_available(),
    )
