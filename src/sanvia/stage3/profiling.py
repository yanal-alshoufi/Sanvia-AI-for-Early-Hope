import gc
import shutil
from time import perf_counter

import psutil
import torch

from sanvia.stage2.stage1_artifacts import require
from sanvia.training.checkpointing import capture_rng_state, restore_rng_state

from .dataset import loader
from .engine import Engine, phase, windows


def hardware(root):
    gpu = torch.cuda.is_available()
    return dict(
        gpu=torch.cuda.get_device_name() if gpu else "CPU",
        free_vram=torch.cuda.mem_get_info()[0] if gpu else 0,
        ram=psutil.virtual_memory().available,
        disk=shutil.disk_usage(root).free,
    )


def space(td, c):
    images = 2 * (len(td.train_df) + len(td.val_df))
    total = images * c["resolution"] ** 2 * 4
    if c["local"]:
        total += sum(2 * w * h for w, h in td.extras["dimensions"].values())
    if c["screen"]:
        total += images * 17 * 1024 * 4 * (1 + int(bool(c["second"])))
    return total


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def probe(model, td, datasets, c, device):
    status = phase(model, c, min(6, c["epochs"]))
    engine = Engine(model, c, td, device)
    train, val = [loader(ds, c, False) for ds in datasets]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    n = 0
    data = compute = 0
    batches = 0
    warm = min(2, max(0, (len(train) // (c["effective"] // c["physical"])) - 1))
    it = windows(train, c)
    for j in range(len(train)):
        start = perf_counter()
        batch = next(it, None)
        if not batch:
            break
        loaded = perf_counter()
        engine.step(batch)
        sync(device)
        if j >= warm:
            data += loaded - start
            compute += perf_counter() - loaded
            batches += len(batch)
            n += sum(len(x["age"]) for x in batch)
            if batches >= c["benchmark_batches"]:
                break
    model.eval()
    start = perf_counter()
    seen = 0
    with torch.no_grad():
        from .losses import denominators

        for j, b in enumerate(val):
            engine.forward(b, denominators([b], engine.cpu))
            seen += len(b["age"])
            if j >= 4:
                break
    sync(device)
    val_rate = seen / (perf_counter() - start)
    rate = n / (data + compute)
    epoch = len(datasets[0]) / rate + len(datasets[1]) / val_rate
    return dict(
        probe_active_blocks=[b["active"] for b in status["blocks"]],
        warmup_windows=warm,
        batches=batches,
        loading_s=data,
        forward_backward_update_s=compute,
        breasts_s=rate,
        inference_breasts_s=val_rate,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        epoch_s=epoch,
        experiment_s=epoch * c["epochs"],
    )


def benchmark(model, td, datasets, c, device, root, rate=None, runs=1):
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    rng = capture_rng_state()
    sizes = []
    info = hardware(root)
    while True:
        sizes.append(c["physical"])
        try:
            report = probe(model, td, datasets, c, device)
            break
        except torch.cuda.OutOfMemoryError:
            if c["physical"] == 1:
                raise
            c["physical"] = max(n for n in range(1, c["physical"]) if c["effective"] % n == 0 and n <= c["physical"] / 2)
        finally:
            model.zero_grad(set_to_none=True)
            model.load_state_dict(state)
            restore_rng_state(rng)
            gc.collect()
            torch.cuda.empty_cache()
    total = report["experiment_s"] * runs
    return dict(
        report,
        hardware=info,
        cache_bytes=space(td, c),
        physical_attempts=sizes,
        accumulation=c["effective"] // c["physical"],
        total_s=total,
        units=total * rate / 3600 if rate is not None else None,
        planned_runs=runs,
    )


def recommend(reports):
    require(reports, "No measurements")
    require(
        all(r.get("end_to_end_s") and r.get("units") for r in reports), "Matched measured runs with compute-unit rates required"
    )
    require(len({r["match"] for r in reports}) == 1, "Compare the same training inputs and duration")
    field = "units"
    return dict(by=field, gpu=min(reports, key=lambda r: r[field])["profile"]["hardware"]["gpu"])
