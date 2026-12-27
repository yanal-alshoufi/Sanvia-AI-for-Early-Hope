"""Ephemeral checksum-indexed FP32 stores before stochastic transforms."""

import hashlib
import os
import random
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter as clock

import numpy as np
import torch

from sanvia.clean_stage1.protocol import development_files
from sanvia.data.pipeline import make_dataloaders
from sanvia.data.preprocessing import imagenet_normalize, letterbox, replicate_channels
from sanvia.stage2.acceleration import helper
from sanvia.stage2.preprocessing import pixels
from sanvia.stage2.source_data import SourceDataset
from sanvia.stage2.stage1_artifacts import local_path, require
from sanvia.utils.config import config_hash

from .config import ROOT

GIB = 2**30
DEFAULT = dict(workers=0, prefetch_factor=2, batch_size=8, pin_memory=True)


def source_jobs(train, val):
    jobs = {}
    for part, sets in (("train", train), ("validation", val)):
        for ds in sets.values():
            require(ds.split == part, "Invalid source cache partition")
            for r in ds.rows:
                require(r["eligible"] and r["split"] == part and r["official_split"] != "test", "Ineligible cache row")
                for key in filter(None, r["views"]):
                    info = ds.index[key]
                    require(info["final_split"] == part and info["official_split"] != "test", "Cross-split projection")
                    jobs[local_path(ds.root, info["image_path"])] = info["sha256"]
    return jobs


def storage(td, train, val, size, root, encoder_bytes, classifier_bytes, arms=4):
    nt = len(development_files(td))
    ns = len(source_jobs(train, val))
    # AdamW has two moment tensors. Each target journal also embeds best weights.
    # A1 retains up to six boundaries and three bests. Allow a temporary write.
    b = (encoder_bytes + 4 * 2**20) * 3
    t = classifier_bytes * 4
    reserve = int(1.12 * (b * (12 + 5 * (arms - 1)) + arms * (4 * t + encoder_bytes + 2 * classifier_bytes))) + 2 * GIB
    return dict(
        source_images=ns,
        target_images=nt,
        cache_bytes=(ns + nt) * size**2 * 4,
        reserve=reserve,
        free=shutil.disk_usage(root).free,
        source_state=b,
        target_state=t,
    )


class SourceBank:
    def __init__(self, jobs, size, pre, root):
        self.file = tempfile.TemporaryFile(dir=root)
        self.stride = size * size * 4
        self.size = size
        self.index = {}
        self.identity = config_hash(
            dict(jobs={str(k): v for k, v in jobs.items()}, size=size, pre=pre, torch=str(torch.__version__)), 64
        )

        def decode(item):
            i, (path, digest) = item
            t = clock()
            content = path.read_bytes()
            require(hashlib.sha256(content).hexdigest() == digest, "Source image changed since audit")
            read = clock() - t
            t = clock()
            a, _ = pixels(path, content)
            decoded = clock() - t
            t = clock()
            x = letterbox(torch.from_numpy(a)[None], size, pre["interpolation"], pre["antialias"], pre["pad_value"])[0]
            buf = x.numpy().tobytes()
            offset = i * self.stride
            require(os.pwrite(self.file.fileno(), buf, offset) == self.stride, "Short cache write")
            return path, (offset, hashlib.sha256(buf).digest()), (read, decoded, clock() - t)

        times = []
        with ThreadPoolExecutor(max_workers=3) as pool:
            for path, entry, elapsed in pool.map(decode, enumerate(jobs.items())):
                self.index[path] = entry
                times.append(elapsed)
        self.times = dict(zip(("read_hash_s", "decode_s", "preprocess_write_s"), np.sum(times, axis=0).tolist()))

    def read(self, path):
        offset, digest = self.index[path]
        buf = os.pread(self.file.fileno(), self.stride, offset)
        require(hashlib.sha256(buf).digest() == digest, "Source cache corruption")
        return torch.from_numpy(np.frombuffer(buf, np.float32).copy()).view(1, self.size, self.size)


class LocalSource(SourceDataset):
    bank = None

    def __getitem__(self, key):
        if self.bank is None:
            return super().__getitem__(key)
        i, draw = key if isinstance(key, tuple) else (key, 0)
        row = self.rows[i]
        views = row["views"]
        positions = [j for j, v in enumerate(views) if v]
        tensors = [self.bank.read(self.paths[views[j]]) for j in positions]
        if self.aug:
            state = random.getstate()
            try:
                with torch.random.fork_rng(devices=[]):
                    random.seed(draw)
                    torch.default_generator.manual_seed(draw)
                    tensors = self.aug(tensors)
            finally:
                random.setstate(state)
        x = torch.zeros(2, 3, self.size, self.size)
        for j, v in zip(positions, tensors):
            x[j] = imagenet_normalize(replicate_channels(v), self.pre["imagenet_mean"], self.pre["imagenet_std"])
        batch = dict(
            images=x,
            view_mask=torch.tensor([bool(v) for v in views]),
            sample_id=row["sample_id"],
            projections=[self.index[v]["view_position"] if v else "PAD" for v in views],
        )
        for k, t in self.tasks.items():
            for name, field in ((k, "y"), (k + "_mask", "mask")):
                vals = [v[field] for v in row["tasks"][k]]
                batch[name] = torch.as_tensor(vals[0] if t["scope"] == "breast" else vals)
        return batch


def fingerprint(batch):
    h = hashlib.sha256()
    for k, v in sorted(batch.items()):
        h.update(k.encode())
        if torch.is_tensor(v):
            h.update(str((v.dtype, v.shape)).encode())
            h.update(v.cpu().numpy().tobytes())
        else:
            h.update(repr(v).encode())
    return h.hexdigest()


class Caches:
    def __init__(self):
        self.loaders = make_dataloaders
        self.bank = self.target = None
        self.report = {}

    def prepare(self, snapshot, spec, train, val, root, budget, target=True, sources=True):
        if budget["free"] < budget["cache_bytes"] + budget["reserve"]:
            self.report = dict(fallback="verified streaming, insufficient cache space")
            print(self.report)
            return
        start = clock()
        td, cfg = snapshot.data, snapshot.config
        if sources:
            jobs = source_jobs(train, val)
            self.bank = SourceBank(jobs, spec.input_size, cfg["data"]["preprocessing"], root)
            for ds in (*train.values(), *val.values()):
                ds.paths = {k: local_path(ds.root, ds.index[k]["image_path"]) for r in ds.rows for k in r["views"] if k}
                baseline = fingerprint(ds[(0, 42)])
                ds.bank = self.bank
                require(baseline == fingerprint(ds[(0, 42)]), "Source cache transform mismatch")
            self.report = dict(source_s=clock() - start, identity=self.bank.identity, thread_seconds=self.bank.times)
        if target:
            start = clock()
            fast = helper(ROOT, "fast_input")
            self.target = fast.BoxCache(td, cfg, spec.input_size, root)
            # BoxCache normally rehashes raw local PNGs. Here the original was
            # verified during build and each local FP32 buffer is verified on use.
            self.target.build(3)

            def read(path):
                offset, digest = self.target.index[str(path)]
                buf = os.pread(self.target.file.fileno(), self.target.stride, offset)
                require(hashlib.sha256(buf).digest() == digest, "VinDr cache corruption")
                return torch.from_numpy(np.frombuffer(buf, np.float32).copy()).view(1, spec.input_size, spec.input_size)

            self.target.read = read
            self.report.update(build_target_s=clock() - start, target_parity=fast.compare(self.target, spec, cfg))
            self.loaders = self.target.loaders

    def close(self):
        if self.target:
            self.target.close()
        if self.bank:
            self.bank.file.close()
