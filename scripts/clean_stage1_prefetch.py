"""Optional one-batch lookahead for the clean Stage 1 FP32 cache in Colab."""

from __future__ import annotations

import hashlib
import random
import time
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader
from torch.utils.data._utils.pin_memory import pin_memory

from sanvia.models.backbone_factory import get_backbone_spec
from sanvia.stage2.stage1_artifacts import require
from sanvia.training.checkpointing import capture_rng_state, restore_rng_state
from sanvia.utils.io import save_json, sha256_file


def plan(aug, size):
    """Draw parameters and noise in the original CC / MLO order on the caller thread."""
    first = aug._sample()
    params = (first, first if aug.cfg["share_params_across_views"] else aug._sample())
    std = aug.cfg["gaussian_noise_std"]
    draws = [torch.randn(1, size, size, dtype=torch.float32, device="cpu") if p["noise"] and std > 0 else None for p in params]

    def apply(views):
        result = []
        for view, p, noise in zip(views, params, draws, strict=True):
            x = aug._apply(view, dict(p, noise=False))
            if noise is not None:
                x = torch.where(x > 0, (x + noise * std).clamp(0.0, 1.0), x)
            result.append(x)
        return result

    return apply


def pack(loader, items):
    batch = loader.collate_fn([item.result() for item in items])
    if loader.pin_memory and torch.cuda.is_available():
        return pin_memory(batch)
    return batch


def cpu_state():
    return random.getstate(), torch.get_rng_state()


def restore_cpu(state):
    random.setstate(state[0])
    torch.set_rng_state(state[1])


class Lookahead:
    """Keep the original sampler, order, CPU random streams, SHA checks and collator."""

    def __init__(self, loader, workers):
        require(loader.num_workers == 0, "Expected the frozen loader")
        self.loader = loader
        self.generator = loader.generator
        self.workers = workers

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        return self.batches(len(self))

    def batches(self, count):
        # DataLoader consumes its iterator seed before accessing the batch sampler.
        raw = self.loader
        indices = DataLoader(range(len(raw.dataset)), batch_sampler=raw.batch_sampler, generator=raw.generator, collate_fn=tuple)
        it = iter(indices)
        with ThreadPoolExecutor(self.workers) as pool, ThreadPoolExecutor(1) as collator:

            def submit(idx):
                items = []
                for i in idx:
                    ds = copy(raw.dataset)
                    if ds.aug is not None:
                        ds.aug = plan(ds.aug, ds.pre.input_size)
                    items.append(pool.submit(ds.__getitem__, i))
                return collator.submit(pack, raw, items)

            if not count:
                return
            future = submit(next(it))
            for step in range(count):
                batch = future.result()
                if step + 1 == count:
                    yield batch
                    break
                # Speculate without advancing the trainer's global RNG at the yield boundary.
                before = cpu_state()
                try:
                    idx = next(it)
                    future = submit(idx)
                    after = cpu_state()
                finally:
                    restore_cpu(before)
                yield batch
                if random.getstate() == before[0] and torch.equal(torch.get_rng_state(), before[1]):
                    restore_cpu(after)
                else:
                    # CPU-side stochastic model work consumed draws. Replan in serial order.
                    future.result()
                    future = submit(idx)
            if count == len(self):
                require(next(it, None) is None, "Sampler length changed")


def measure(loaders, workers):
    """Exclude hashing and device work from input timing. Bound both paths to the same batch count."""
    digest = hashlib.sha256()
    times = []
    for loader, n in zip(loaders, (20, 6), strict=True):
        n = min(n, len(loader))
        it = Lookahead(loader, workers).batches(n) if workers else iter(loader)
        # Keep the timed interval continuous so digest computation cannot hide producer latency.
        start = time.perf_counter()
        batch_list = [next(it) for _ in range(n)]
        times.append(time.perf_counter() - start)
        if workers or n == len(loader):
            require(next(it, None) is None, "Unexpected extra batch")
        for batch in batch_list:
            for key, value in sorted(batch.items()):
                digest.update(key.encode())
                if torch.is_tensor(value):
                    digest.update(str((value.dtype, value.shape)).encode())
                    digest.update(value.numpy().tobytes())
                else:
                    digest.update(repr(value).encode())
        del batch_list
        if loader.generator is not None:
            digest.update(loader.generator.get_state().numpy().tobytes())
    state = capture_rng_state()
    digest.update(repr(state["python"]).encode())
    kind, arr, *tail = state["numpy"]
    digest.update(repr((kind, tail)).encode() + arr.tobytes())
    for value in [state["torch"], *(state["cuda"] or [])]:
        digest.update(value.cpu().numpy().tobytes())
    return digest.digest(), sum(times)


def benchmark(cache, spec, cfg, choices):
    state = capture_rng_state()
    try:
        times = {w: [] for w in choices}
        expected = None
        for w in (*choices, *reversed(choices)):
            restore_rng_state(state)
            signature, seconds = measure(cache.loaders(cache.td, spec, cfg), w)
            if expected is None:
                expected = signature
            require(signature == expected, "Input or RNG mismatch. Keep the current loader.")
            times[w].append(seconds)
            print("Input workers", w, "| seconds", round(seconds, 3), flush=True)
        best = min(times, key=lambda w: median(times[w]))
        ratio = median(times[0]) / median(times[best])
        print(f"Batch and RNG parity passed | input only {ratio:.2f}x")
        return best, ratio, times
    finally:
        restore_rng_state(state)


def prepare(bench, run_local, choices=(0, 2, 4)):
    """Reuse the active cache. Does not invoke the training entry point."""
    require(bench.checked and hasattr(run_local, "fast_cache"), "Complete RAM cache setup first")
    require(not hasattr(run_local, "lookahead"), "Already enabled")
    require(choices[0] == 0 and all(type(w) is int and 0 <= w <= 4 for w in choices), "Invalid worker counts")
    cache = run_local.fast_cache
    with bench.lock:
        bench.verify()
        waiting = bench.pending()
        require(waiting and bench.data is cache.td, "No pending runs or changed data")
        print("Completed", len(bench.plan) - len(waiting), "| next", waiting[0])
        spec = get_backbone_spec(bench.cfg, waiting[0][0])
        workers, ratio, times = benchmark(cache, spec, bench.cfg, choices)
        if not workers or ratio < 1.05:
            print("Keep existing cache. No consistent advantage measured.")
            return run_local
    original = cache.loaders
    code = sha256_file(Path(__file__))

    def loaders(td, spec, cfg):
        return tuple(Lookahead(loader, workers) for loader in original(td, spec, cfg))

    def run(current, answer, limit):
        require(
            current is bench and current.checked and answer == "TRAIN CLEAN STAGE 1", "Setup and explicit confirmation required"
        )
        with current.lock:
            current.verify()
            record = dict(
                protocol=current.key,
                helper_sha256=code,
                workers=workers,
                input_times=times,
                requested_jobs=current.pending()[: limit or None],
            )
            save_json(record, current.root / "input_timing" / f"prefetch-{time.time_ns()}.json")
            with patch.object(cache, "loaders", loaders):
                return run_local(current, answer, limit)

    run.lookahead = workers
    run.fast_cache = cache
    run.original = run_local
    print("PREFETCH READY | workers", workers, "| no training started")
    return run
