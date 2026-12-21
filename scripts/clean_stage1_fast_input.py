"""Opt-in Colab input cache for the frozen clean benchmark. Importing never trains."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from sanvia.clean_stage1 import training
from sanvia.clean_stage1.protocol import development_files
from sanvia.data.pipeline import make_dataloaders
from sanvia.data.preprocessing import PNGPreprocessor
from sanvia.models.backbone_factory import get_backbone_spec
from sanvia.stage2.stage1_artifacts import require
from sanvia.training.checkpointing import capture_rng_state, restore_rng_state
from sanvia.utils.io import load_json, save_json, sha256_file

PIN = "bd307cc3d78e457409f27f4d735b87ba70022529"


GiB = 2**30


def available_ram():
    """Bound host MemAvailable by the container limit when exposed."""
    try:
        free = next(
            int(line.split()[1]) * 1024
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemAvailable:")
        )
        for prefix, maximum, usage in (
            ("/sys/fs/cgroup", "memory.max", "memory.current"),
            ("/sys/fs/cgroup/memory", "memory.limit_in_bytes", "memory.usage_in_bytes"),
        ):
            cap = Path(prefix) / maximum
            if cap.exists():
                value = cap.read_text().strip()
                if value != "max":
                    free = min(free, int(value) - int((cap.parent / usage).read_text()))
        return max(0, free)
    except (OSError, ValueError, StopIteration):
        return 0


class BoxCache:
    """Store exact CPU float32 values after letterboxing, before augmentation."""

    def __init__(self, td, cfg, size, directory, ram=False):
        self.jobs = development_files(td)
        self.size = size
        self.td = td
        self.normalizer = td.normalizer.to_dict()
        self.settings = dict(cfg["data"]["preprocessing"])
        self.stride = size * size * 4
        self.index = {}
        self.file = None if ram else tempfile.TemporaryFile(dir=directory)
        self.buffers = [None] * len(self.jobs) if ram else []

    def close(self):
        self.buffers.clear()
        self.index.clear()
        if self.file is not None:
            self.file.close()

    def build(self, workers):
        pre = PNGPreprocessor(self.size, self.td.normalizer, self.settings)
        pre.expected_hashes = self.jobs
        fd = self.file.fileno() if self.file is not None else None

        def one(job):
            slot, path = job
            x = pre.load_letterboxed(Path(path))
            require(x.shape == (1, self.size, self.size) and x.dtype == torch.float32, "Unexpected image format")
            buf = x.numpy().tobytes()
            offset = slot * self.stride
            if fd is None:
                if slot % 128 == 0:
                    require(available_ram() >= 2 * GiB, "RAM running low. Retry with prefer_ram=False.")
                self.buffers[slot] = buf
            else:
                require(os.pwrite(fd, buf, offset) == self.stride, "Short local cache write")
            return path, (offset, hashlib.sha256(buf).digest())

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for count, (path, record) in enumerate(pool.map(one, enumerate(self.jobs)), 1):
                self.index[path] = record
                if count % 500 == 0 or count == len(self.jobs):
                    print(f"Local FP32 cache {count}/{len(self.jobs)}", flush=True)

    def read(self, path):
        key = str(path)
        require(key in self.index and path.resolve() == path, "Unreviewed cache input")
        require(sha256_file(path) == self.jobs[key], "VinDr PNG changed")
        offset, expected = self.index[key]
        buf = self.buffers[offset // self.stride] if self.file is None else os.pread(self.file.fileno(), self.stride, offset)
        require(hashlib.sha256(buf).digest() == expected, "Local tensor changed")
        return torch.from_numpy(np.frombuffer(buf, dtype=np.float32).copy()).view(1, self.size, self.size)

    def loaders(self, td, spec, cfg):
        require(td is self.td and development_files(td) == self.jobs, "Development data changed")
        require(spec.input_size == self.size and td.normalizer.to_dict() == self.normalizer, "Preprocessing changed")
        require(cfg["training"]["num_workers"] == 0 and cfg["data"]["preprocessing"] == self.settings, "Loader changed")
        loaders = make_dataloaders(td, spec, cfg)
        for loader in loaders:
            loader.dataset.pre.load_letterboxed = self.read
        return loaders

    @contextmanager
    def active(self):
        require(training.make_dataloaders is make_dataloaders, "Unexpected loader override")
        with patch.object(training, "make_dataloaders", self.loaders):
            yield


def probe(factory, td, spec, cfg):
    """Time only data retrieval. Compare entire batches and their final random states."""
    digest = hashlib.sha256()
    elapsed = []
    for loader, count in zip(factory(td, spec, cfg), (16, 8), strict=True):
        it = iter(loader)
        seconds = 0.0
        for _ in range(min(len(loader), count)):
            start = time.perf_counter()
            batch = next(it)
            seconds += time.perf_counter() - start
            for key, item in sorted(batch.items()):
                digest.update(key.encode())
                if torch.is_tensor(item):
                    digest.update(str((item.dtype, item.shape)).encode())
                    digest.update(item.numpy().tobytes())
                else:
                    digest.update(repr(item).encode())
        elapsed.append(seconds)
        if loader.generator is not None:
            digest.update(loader.generator.get_state().numpy().tobytes())
    state = capture_rng_state()
    digest.update(repr(state["python"]).encode())
    kind, arr, *tail = state["numpy"]
    digest.update(repr((kind, tail)).encode() + arr.tobytes())
    for value in [state["torch"], *(state["cuda"] or [])]:
        digest.update(value.cpu().numpy().tobytes())
    return digest.digest(), sum(elapsed)


def compare(cache, spec, cfg):
    state = capture_rng_state()
    try:
        baseline, old = probe(make_dataloaders, cache.td, spec, cfg)
        restore_rng_state(state)
        candidate, new = probe(cache.loaders, cache.td, spec, cfg)
        require(baseline == candidate, "Input, order or RNG mismatch. Stop before training.")
        print(f"Batch and RNG check passed | loader {old:.3f}s -> {new:.3f}s | {old / new:.2f}x (input only)")
        return dict(original_seconds=old, cached_seconds=new)
    finally:
        restore_rng_state(state)


def resume_epoch(b, name, seed):
    folder = b.local / "report_mirror" / name / str(seed)
    pointer = folder / "resume.json"
    if not pointer.exists():
        return 0
    r = load_json(pointer)
    ident = r["identity"]
    require((ident["config_hash"], ident["backbone_name"], ident["seed"]) == (b.key, name, seed), "Wrong checkpoint")
    require(r["slot"] in (0, 1) and r["epoch"] % 2 == r["slot"], "Invalid checkpoint slot")
    require(sha256_file(folder / f"epoch-{r['slot']}.pt") == r["sha256"], "Resume checkpoint changed")
    return r["epoch"]


def prepare(b, run_local, workers=3, prefer_ram=True):
    """Return a scoped wrapper for section 5. Keep the checked trainer and confirmation gates."""
    require(b.checked and b.record["commit"] == PIN, "Use the local resume notebook, sections 1–4")
    require(type(workers) is int and 1 <= workers <= 4, "Choose 1–4 CPU workers")
    require(not hasattr(run_local, "fast_cache"), "Fast input is already active")
    with b.lock:
        b.verify()
        todo = b.pending()
        require(todo, "All runs finished")
        name, seed = todo[0]
        epoch = resume_epoch(b, name, seed)
        print("Next", name, seed, "| verified local epoch", epoch, flush=True)
        td = b.data
        jobs = development_files(td)
        source = b.target.snapshot.data
        original = development_files(source)
        root = b.local / "png"
        require(root.resolve() == root, "Unsafe local PNG directory")
        for old, new in ((source.train_df, td.train_df), (source.val_df, td.val_df)):
            for col in ("cc_image_path", "mlo_image_path"):
                for path, local in zip(old[col], new[col], strict=True):
                    digest = original[str(path)]
                    require(str(local) == str(root / (digest + ".png")) and jobs[str(local)] == digest, "Restage PNGs locally")
        spec = get_backbone_spec(b.cfg, name)
        require(all(m["input_size"] == spec.input_size for m in b.cfg["backbones"]), "Mixed resolutions")
        space = len(jobs) * spec.input_size**2 * 4
        free = available_ram()
        ram = prefer_ram and free >= space + 5 * GiB
        storage = "RAM" if ram else "local disk"
        print(f"Available host RAM {free / GiB:.2f} GiB | using {storage}", flush=True)
        require(shutil.disk_usage(b.local).free >= (0 if ram else space) + int(1.15 * GiB), "Insufficient local disk")
        print(f"Temporary local cache {space / 2**30:.2f} GiB. No training requested.", flush=True)
        cache = BoxCache(td, b.cfg, spec.input_size, b.local, ram=ram)
        try:
            start = time.perf_counter()
            cache.build(workers)
            report = compare(cache, spec, b.cfg)
            report.update(
                version=1,
                storage=storage,
                protocol=b.key,
                helper_sha256=sha256_file(__file__),
                workers=workers,
                verified_epoch=epoch,
                first_job=[name, seed],
                setup_seconds=time.perf_counter() - start,
            )
            require(report["cached_seconds"] < report["original_seconds"], "No loader speedup measured. Keep original loader.")
        except BaseException:
            cache.close()
            raise

    def fast_run(current, answer, limit):
        require(current is b and current.data is cache.td and b.checked, "Setup changed. Repeat the speed check.")
        require(answer == "TRAIN CLEAN STAGE 1", "Explicit start required")
        with b.lock:
            b.verify()
            jobs = b.pending()
            if jobs:
                save_json(dict(report, requested_jobs=jobs[: limit or None]), b.root / "input_timing" / f"{time.time_ns()}.json")
            with cache.active():
                return run_local(b, answer, limit)

    fast_run.fast_cache = cache
    fast_run.original = run_local
    print("FAST INPUT READY | use section 5 to confirm training", flush=True)
    return fast_run
