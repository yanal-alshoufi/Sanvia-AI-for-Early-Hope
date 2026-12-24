"""Reuse vetted Stage 1 input helpers only after measured parity on this runtime."""

import importlib.util
import shutil

from sanvia.clean_stage1.protocol import development_files
from sanvia.models.backbone_factory import get_backbone_spec
from sanvia.stage2.stage1_artifacts import require
from sanvia.utils.io import save_json, sha256_file


def helper(repo, name):
    path = repo / "scripts" / f"clean_stage1_{name}.py"
    spec = importlib.util.spec_from_file_location("sanvia_" + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TransferInputs:
    def __init__(self, bench):
        fast = helper(bench.repo, "fast_input")
        prefetch = helper(bench.repo, "prefetch")
        td, cfg = bench.snapshot.data, bench.snapshot.config
        spec = get_backbone_spec(cfg, bench.snapshot.selected[0])
        size = len(development_files(td)) * spec.input_size**2 * 4
        ram = fast.available_ram() >= size + 5 * fast.GiB
        require(shutil.disk_usage(bench.out).free > 2 * fast.GiB + (0 if ram else size), "Low local disk. Disable fast_input.")
        self.cache = fast.BoxCache(td, cfg, spec.input_size, bench.out, ram=ram)
        try:
            self.cache.build(3)
            report = fast.compare(self.cache, spec, cfg)
            workers, ratio, times = prefetch.benchmark(self.cache, spec, cfg, (0, 2, 4))
            self.workers = workers if ratio >= 1.05 else 0
            self.wrap = prefetch.Lookahead
            self.enabled = report["cached_seconds"] * (1.05 if not self.workers else 1.05 / ratio) < report["original_seconds"]
            save_json(
                dict(
                    report,
                    ram=ram,
                    workers=self.workers,
                    enabled=self.enabled,
                    timings=times,
                    inputs=sha256_file(fast.__file__),
                    prefetch=sha256_file(prefetch.__file__),
                ),
                bench.out / "input_probe.json",
            )
        except BaseException:
            self.cache.close()
            raise

    def loaders(self, td, spec, cfg):
        loaders = self.cache.loaders(td, spec, cfg)
        return tuple(self.wrap(v, self.workers) for v in loaders) if self.workers else loaders
