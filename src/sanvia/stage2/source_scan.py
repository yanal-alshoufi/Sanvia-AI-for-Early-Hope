"""Bounded source I/O with progress on the calling thread. No image buffers on disk."""

from __future__ import annotations

import logging
import os
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from sanvia.stage2.stage1_artifacts import require
from sanvia.utils.io import sha256_file

LOG = logging.getLogger(__name__)
BATCH = 64
INTERVAL = 15


def check_workers(workers):
    require(type(workers) is int and 1 <= workers <= 8, "source_workers must be between 1 and 8")


class Progress:
    def __init__(self, name, stage, total, workers):
        self.name = name
        self.stage = stage
        self.total = total
        self.start = self.last = time.monotonic()
        self.done = self.last_count = self.reused = self.errors = 0
        LOG.info("%s | %s | %d files, %d workers", name, stage, total, workers)

    def update(self, waiting=False):
        now = time.monotonic()
        if (
            not waiting
            and self.done != self.total
            and now - self.last < INTERVAL
            and (self.done - self.last_count < max(8, self.total // 20))
        ):
            return
        self.last, self.last_count = now, self.done
        elapsed = max(now - self.start, 0.001)
        rate = self.done / elapsed
        eta = f"{(self.total - self.done) / rate / 60:.1f} min" if rate else "pending"
        LOG.info(
            "%s | %s | %d/%d (%.1f%%) | %.2f files/s | elapsed %.1f min | ETA %s | reused %d | errors %d%s",
            self.name,
            self.stage,
            self.done,
            self.total,
            100 * self.done / self.total,
            rate,
            elapsed / 60,
            eta,
            self.reused,
            self.errors,
            " | waiting for I/O or decoding" if waiting else "",
        )


def completed(pool, function, batch, progress):
    pending = {pool.submit(function, item): i for i, item in enumerate(batch)}
    while pending:
        ready, _ = wait(pending, timeout=INTERVAL, return_when=FIRST_COMPLETED)
        if not ready:
            progress.update(waiting=True)
        for job in ready:
            index = pending.pop(job)
            progress.done += 1
            yield index, job.result()
            progress.update()


def verify_source(name, root, inventory, workers):
    """Recheck every byte on accepted replay, including quarantined source files."""

    def verify(entry):
        require(
            sha256_file(root / entry["path"]) == entry["sha256"],
            f"Source image changed since audit: {entry['path']}",
        )

    entries = list(inventory.values())
    progress = Progress(name, "rechecking SHA-256", len(entries), workers)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(entries), BATCH):
            for _ in completed(pool, verify, entries[start : start + BATCH], progress):
                pass


def _list_folder(directory, root):
    folders, images = [], []
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                folders.append(Path(entry.path))
            elif entry.name.lower().endswith((".png", ".jpeg", ".jpg")) and entry.is_file():
                path = Path(entry.path)
                require(path.resolve().is_relative_to(root), "Unsafe raster path outside image directory")
                images.append(path)
    return folders, images


def discover_rasters(directory, name, workers):
    """List each folder once and preserve Path ordering irrespective of I/O order."""
    check_workers(workers)
    queue = deque([directory])
    pending = set()
    paths = []
    folders = 0
    start = last = time.monotonic()
    LOG.info("%s | discovering raster files, %d workers", name, workers)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while queue or pending:
            while queue and len(pending) < workers * 2:
                pending.add(pool.submit(_list_folder, queue.popleft(), directory))
            ready, pending = wait(pending, timeout=INTERVAL, return_when=FIRST_COMPLETED)
            for job in ready:
                children, files = job.result()
                folders += 1
                queue.extend(children)
                paths.extend(files)
            now = time.monotonic()
            if now - last >= INTERVAL or not (queue or pending):
                LOG.info(
                    "%s | discovered %d files in %d folders | %d known folders left | elapsed %.1f min",
                    name,
                    len(paths),
                    folders,
                    len(queue) + len(pending),
                    (now - start) / 60,
                )
                last = now
    return sorted(paths)
