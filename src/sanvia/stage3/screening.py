from time import perf_counter

import numpy as np
import torch

from sanvia.stage2.stage1_artifacts import require
from sanvia.utils.io import load_json, save_json, sha256_file

from .backbones import tokens
from .config import digest
from .dataset import load_array, loader
from .engine import amp_type


@torch.no_grad()
def extract(model, datasets, root, cache, c, device, enabled=True):
    require(c["screen"], "Frozen screening only")
    model.eval()
    stats = []
    dtype = amp_type(c, device)
    for ds in datasets:
        features = []
        for net in model.encoders:
            require(not net.training and not any(p.requires_grad for p in net.parameters()), "Trainable cache encoder")
            identity = digest([cache, net.info, str(dtype), [r["sample_id"] for r in ds.rows], c["channels_last"]])
            root.mkdir(exist_ok=True, parents=True)
            path = root / (identity + ".npy")
            meta = path.with_suffix(".json")
            start = perf_counter()
            reused = enabled and path.exists() and meta.exists() and sha256_file(path) == load_json(meta)["sha256"]
            if not reused:
                tmp = path.with_suffix(".partial")
                data = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(len(ds), 2, 17, net.dim))
                pos = 0
                for b in loader(ds, c, False):
                    x = b["images"].flatten(0, 1).to(device, non_blocking=True)
                    with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
                        z = tokens(model.encode(net, x)).view(-1, 2, 17, net.dim)
                    data[pos : pos + len(z)] = z.float().cpu().numpy()
                    pos += len(z)
                require(pos == len(ds) and np.isfinite(data).all(), "Incomplete features")
                data.flush()
                del data
                tmp.replace(path)
                elapsed = perf_counter() - start
                save_json(
                    dict(
                        sha256=sha256_file(path),
                        seconds=elapsed,
                        images_s=2 * pos / elapsed,
                        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                    ),
                    meta,
                )
            stats.append(dict(load_json(meta), arm=net.arm, reused=reused, wall_s=perf_counter() - start))
            features.append(load_array(path))
        ds.features = features
    return stats


def screen_cache(model, datasets, root, cache, c, device, enabled):
    """Retry feature extraction only, restoring the raw input path before each attempt."""
    import gc

    attempts = []
    while True:
        attempts.append(c["physical"])
        try:
            return extract(model, datasets, root, cache, c, device, enabled), attempts
        except torch.cuda.OutOfMemoryError:
            if c["physical"] == 1:
                raise
            for ds in datasets:
                ds.features = None
            c["physical"] = max(i for i in range(1, c["physical"] // 2 + 1) if c["effective"] % i == 0)
        gc.collect()
        torch.cuda.empty_cache()
