"""Checksummed chunks of unpadded, single-channel float data. No augmented pixels on disk."""

import os
import shutil
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
import torchvision
from filelock import FileLock
from PIL import Image
from tqdm.auto import tqdm

from sanvia.data.png_io import load_png_array
from sanvia.data.preprocessing import imagenet_normalize, replicate_channels
from sanvia.stage2.stage1_artifacts import require
from sanvia.stage3.config import digest
from sanvia.stage3.dataset import store_array
from sanvia.stage3.geometry import prepare
from sanvia.stage3.integrity import VIEWS
from sanvia.utils.io import load_json, save_json, sha256_file


def sources(td):
    rows = []
    for split, f in [("train", td.train_df), ("validation", td.val_df)]:
        for r in f.itertuples():
            require(r.final_split == split and r.official_split == "training", "Development only")
            for v in VIEWS:
                key, path = getattr(r, v + "_image_id"), getattr(r, v + "_image_path")
                rows.append(
                    dict(
                        key=key,
                        path=path,
                        sha=td.extras["verified_png_hashes"][str(path)],
                        side=r.laterality,
                        view=v,
                        split=split,
                        y5=int(r.birads_5class),
                        y3=int(r.birads_3class),
                        density=int(r.density_4class),
                    )
                )
    require(len({j["key"] for j in rows}) == len(rows), "Repeated image")
    return rows


def decode(job):
    require(job["split"] in ("train", "validation"), "Locked")
    raw, h = load_png_array(Path(job["path"]), expected_sha256=job["sha"])
    require(
        h["bit_depth"] == 8 and h["color_type"] == 0 and raw.dtype == np.uint8 and raw.shape == (1520, 912),
        "Expected native grayscale 912x1520 uint8",
    )
    require(raw.min() < raw.max(), "Constant image")
    return raw


def fit_window(jobs):
    # Streaming 256-bin histogram of nonzero training pixels.
    hist = np.zeros(256, np.int64)
    for j in tqdm(jobs, desc="PRE2 train histogram"):
        if j["split"] == "train":
            hist += np.bincount(decode(j).ravel(), minlength=256)
    hist[0] = 0
    bounds = np.searchsorted(hist.cumsum(), hist.sum() * np.array([0.005, 0.995]))
    require(bounds[0] < bounds[1], "Invalid train window")
    return bounds.tolist()


def specification(td, c, window=None):
    p = td.extras["protocol"]
    return dict(
        schema="gray-v1",
        manifest=td.dataset_manifest_hash,
        split=td.split_id,
        review=p["target_id"],
        resolution=c["resolution"],
        pre=c["pre"],
        margin=c["margin"] if c["pre"] == "PRE1" else 0,
        window=window,
        normalization="uint8/255-v1",
        geometry="edges-rounded-v1",
        backend="torch-bilinear-antialias",
        torch=str(torch.__version__).split("+")[0],
        torchvision=str(torchvision.__version__).split("+")[0],
        opencv=cv2.__version__,
        numpy=np.__version__,
        chunk=c["chunk"],
        standard=p["preprocessing"],
    )


def canonical(raw, side, spec):
    require(raw.ndim == 2 and raw.dtype == np.uint8 and raw.max() > raw.min(), "Invalid intensity")
    kind = spec["pre"]

    def scale(x):
        lo, hi = spec["window"] if kind == "PRE2" else (0, 255)
        f = ((x.astype("float32") - lo) / (hi - lo)).clip(0, 1)
        if kind == "PRE3":
            f = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(x).astype("float32") / 255
            f[x == 0] = 0
        return f

    x, m = prepare(
        raw,
        side,
        scale,
        spec["standard"],
        dict(
            resolution=spec["resolution"],
            crop=kind == "PRE1",
            margin=spec["margin"],
            orient=kind == "PRE4",
            window=None,
            clahe=False,
        ),
    )
    require(np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1 and np.ptp(x) > 0, "Invalid processed image")
    left, t, r, b = m["bounds"]
    a = np.array(m["matrix"])
    w, h = round(abs(a[0, 0]) * (r - left)), round(a[1, 1] * (b - t))
    m.update(hw=[h, w], removed=1 - (r - left) * (b - t) / raw.size)
    return torch.from_numpy(x), m


def normalized(x, spec):
    p = spec["standard"]
    return imagenet_normalize(replicate_channels(x), p["imagenet_mean"], p["imagenet_std"])


def unpad(x, m):
    h, w = m["hw"]
    i, j = (x.shape[-2] - h) // 2, (x.shape[-1] - w) // 2
    return x[0, i : i + h, j : j + w].numpy()


def backend_delta(raw, spec):
    x, m = canonical(raw, "L", dict(spec, pre="PRE0"))
    a = unpad(x, m)
    b = np.asarray(Image.fromarray(raw.astype("float32") / 255).resize(a.shape[::-1], Image.Resampling.BILINEAR))
    d = np.abs(a - b)
    return dict(mean_abs=float(d.mean()), max_abs=float(d.max()), rmse=float(np.sqrt((d * d).mean())))


def stats(raw):
    h = np.bincount(raw.ravel(), minlength=256)
    q = np.searchsorted(h.cumsum(), np.array([1, raw.size * 0.01, raw.size * 0.5, raw.size * 0.99, raw.size]))
    v = np.arange(256, dtype=float)
    mu = v @ h / raw.size
    mid = raw.shape[1] // 2
    return dict(
        min=int(q[0]),
        p01=int(q[1]),
        p50=int(q[2]),
        p99=int(q[3]),
        max=int(q[4]),
        mean=mu,
        std=np.sqrt(((v - mu) ** 2) @ h / raw.size),
        background=h[0] / raw.size,
        foreground=1 - h[0] / raw.size,
        left_mass=raw[:, :mid].sum() / max(1, int(raw.sum())),
        near_constant=bool(q[3] - q[1] < 3),
    )


def verified(path, token):
    try:
        rec = load_json(path.with_suffix(".json"))
        return rec["token"] == token and digest(rec["rows"]) == rec["metadata"] and sha256_file(path) == rec["sha"]
    except (OSError, ValueError, KeyError, TypeError):
        return False


def transfer(src, dst, token):
    if not verified(dst, token):
        rec = load_json(src.with_suffix(".json"))
        # Repair a damaged destination even when the older copier refuses conflicts.
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".copy")
        shutil.copyfile(src, tmp)
        require(sha256_file(tmp) == rec["sha"], "Bad chunk transfer")
        os.replace(tmp, dst)
        save_json(rec, dst.with_suffix(".json"))


def stage(jobs, spec, local, remote=None, native=False, quiet=False):
    key = digest([spec, [(j["key"], j["sha"], j["side"]) for j in jobs]])
    base = Path(local) / key
    base.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    index = {}
    restore = 0.0
    chunks = []
    size = spec["resolution"]
    unit = spec["chunk"]
    count = 0
    if remote:
        remote = Path(remote) / key
        remote.mkdir(parents=True, exist_ok=True)
    with FileLock(base / ".writer.lock", timeout=0), tqdm(total=len(jobs), desc="Verify / stage images", disable=quiet) as bar:
        paths = [base / f"{i:06}.npy" for i in range(0, len(jobs), unit)]
        need = sum(min(unit, len(jobs) - i * unit) * 4 * size**2 for i, p in enumerate(paths) if not p.exists())
        if native:
            need += sum(912 * 1520 for j in jobs if not (base.parent / "native" / (j["sha"] + ".npy")).exists())
        require(shutil.disk_usage(base).free > need, "Insufficient local SSD")
        if remote:
            require(
                shutil.disk_usage(remote).free
                > sum(
                    min(unit, len(jobs) - i * unit) * 4 * size**2 for i, p in enumerate(paths) if not (remote / p.name).exists()
                ),
                "Insufficient private cache space",
            )
        for i, path in enumerate(paths):
            part = jobs[i * unit : (i + 1) * unit]
            token = digest([key, i])
            dest = remote / path.name if remote else None
            if not verified(path, token):
                if dest and verified(dest, token):
                    t = perf_counter()
                    transfer(dest, path, token)
                    restore += perf_counter() - t
                else:
                    arrays = []
                    rows = []
                    offset = 0
                    for j in part:
                        try:
                            raw = decode(j)
                            x, m = canonical(raw, j["side"], spec)
                            a = unpad(x, m).flatten()
                            rows.append(dict(m, offset=offset, stats=stats(raw)))
                            arrays.append(a)
                            offset += a.size
                        except Exception as err:
                            save_json(
                                dict(failed_index=i * unit + len(rows), corrupt_or_invalid=1, error=type(err).__name__),
                                base / "failure.json",
                            )
                            raise
                    store_array(path, np.concatenate(arrays))
                    count += len(part)
                    save_json(
                        dict(token=token, rows=rows, metadata=digest(rows), sha=sha256_file(path)), path.with_suffix(".json")
                    )
                require(verified(path, token), "Chunk failed verification")
            if dest:
                transfer(path, dest, token)
            rec = load_json(path.with_suffix(".json"))
            chunks.append([path.name, rec["sha"], rec["metadata"]])
            for j, m in zip(part, rec["rows"], strict=True):
                entry = dict(m, path=str(path))
                if native:
                    p = base.parent / "native" / (j["sha"] + ".npy")
                    if (
                        not p.exists()
                        or not p.with_suffix(".sha").exists()
                        or sha256_file(p) != p.with_suffix(".sha").read_text()
                    ):
                        store_array(p, decode(j))
                        p.with_suffix(".sha").write_text(sha256_file(p))
                    entry["native"] = str(p)
                index[j["key"]] = entry
            bar.update(len(part))
        marker = dict(key=key, chunks=chunks, checksum=digest(chunks), images=len(index))
        for folder in [base] + ([remote] if remote else []):
            save_json(marker, folder / "complete.json")
    _mapped.cache_clear()
    return index, dict(
        cache=key,
        images=len(index),
        rebuilt=count,
        bytes=sum(p.stat().st_size for p in paths),
        restore_s=restore,
        staging_s=perf_counter() - start,
        checksum=digest(chunks),
    )


@lru_cache(maxsize=32)
def _mapped(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def read(m, size):
    h, w = m["hw"]
    i, j = (size - h) // 2, (size - w) // 2
    x = torch.zeros(1, size, size)
    x[0, i : i + h, j : j + w] = torch.from_numpy(_mapped(m["path"])[m["offset"] : m["offset"] + h * w].copy().reshape(h, w))
    return x


def quality(jobs, index, boxes=None):
    strata = defaultdict(list)
    totals = Counter()
    for j in jobs:
        m = index[j["key"]]
        groups = [j["split"], j["split"] + "/" + j["side"] + "/" + j["view"]]
        if j["split"] == "train":
            groups.extend("train/" + k + "/" + str(j[k]) for k in ["y3", "y5", "density"])
        for g in groups:
            strata[g].append(dict(m["stats"], removed=m["removed"], fallback=m["fallback"]))
        left, t, r, b = m["bounds"]
        for x, y, u, v in (boxes or {}).get(j["key"], []):
            totals["boxes"] += 1
            totals["clipped" if x < left or y < t or u > r or v > b else "retained"] += 1
    result = {}
    for g, rows in strata.items():
        result[g] = dict(
            n=len(rows),
            fallback_n=sum(int(r["fallback"]) for r in rows),
            removed_quantiles=np.quantile([r["removed"] for r in rows], [0, 0.25, 0.5, 0.75, 1]),
            near_constant_n=sum(r["near_constant"] for r in rows),
            **{k: np.mean([r[k] for r in rows]) for k in rows[0]},
        )
    return dict(
        images=len(jobs),
        resolution={"912x1520": len(jobs)},
        bits={"8": len(jobs)},
        constant=0,
        corrupt=0,
        boxes=dict(totals),
        strata=result,
        removed_percentiles=np.percentile([m["removed"] for m in index.values()], [0, 50, 95, 100]),
    )
