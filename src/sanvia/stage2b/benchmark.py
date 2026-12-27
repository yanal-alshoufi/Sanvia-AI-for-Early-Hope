"""Short isolated probes. No probe weights or alternate arithmetic enter a fit."""

import os
import resource
import shutil
from time import perf_counter as clock

import numpy as np
import torch

from sanvia.models.backbone_factory import build_backbone
from sanvia.models.multitask_model import build_model
from sanvia.stage2.source_data import draws, loader
from sanvia.stage2.stage1_artifacts import require
from sanvia.training.checkpointing import capture_rng_state, restore_rng_state
from sanvia.utils.seed import set_global_seed

from .cache import DEFAULT, GIB, fingerprint
from .precision import protect_attention


def hardware(root):
    gpu = torch.cuda.is_available()
    return dict(
        device=torch.cuda.get_device_name(0) if gpu else "CPU",
        cuda=torch.version.cuda,
        torch=str(torch.__version__),
        gpu_bytes=torch.cuda.get_device_properties(0).total_memory if gpu else 0,
        cores=len(os.sched_getaffinity(0)),
        ram_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        disk=shutil.disk_usage(root)._asdict(),
        sdpa_flash=torch.backends.cuda.flash_sdp_enabled() if gpu else False,
    )


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def qualify(ds, encoder, device, batches=6, amp=False):
    """Check source loader parity and time the encoder on valid source views."""
    from sanvia.stage2.acceleration import helper

    from .config import ROOT

    limit = min(len(os.sched_getaffinity(0)), max(0, int(helper(ROOT, "fast_input").available_ram() / GIB) - 2))
    if os.path.isdir("/dev/shm"):
        limit = min(limit, shutil.disk_usage("/dev/shm").free // (3 * 8 * 2 * 3 * ds.size**2 * 4))
    configs = [dict(DEFAULT, pin_memory=False)]
    if device.type == "cuda":
        configs.append(DEFAULT.copy())
    configs.extend(dict(DEFAULT, workers=n, prefetch_factor=p) for n in (2, 4, 6, 8) if 3 * n <= limit for p in (1, 2))
    rows = []
    baseline = None
    original = capture_rng_state()
    try:
        for cfg in configs:
            restore_rng_state(original)
            it = iter(loader(ds, cfg, list(draws(len(ds), 0, 8 * (batches + 1), 42)), 42))
            hashes = []
            elapsed = wait = images = 0
            with torch.inference_mode():
                for i in range(batches + 1):
                    t = clock()
                    b = next(it)
                    loading = clock() - t
                    hashes.append(fingerprint(b))
                    t = clock()
                    # Match SourceModel.forward. CMMD has no target age input.
                    views = b["images"].to(device, non_blocking=True)
                    valid = b["view_mask"].to(device, non_blocking=True)
                    with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                        features = encoder(views[valid])
                    sync(device)
                    if i:
                        images += len(features)
                        wait += loading
                        elapsed += loading + clock() - t
            state = capture_rng_state()
            parity = (
                state["python"] == original["python"]
                and torch.equal(state["torch"], original["torch"])
                and np.array_equal(state["numpy"][1], original["numpy"][1])
                and state["numpy"][2:] == original["numpy"][2:]
                and all(torch.equal(a, b) for a, b in zip(state["cuda"] or [], original["cuda"] or []))
                and (not rows or hashes == baseline)
            )
            if not rows:
                baseline = hashes
            rows.append(dict(config=cfg, compatible=parity, seconds=elapsed, load_s=wait, images_s=images / elapsed))
            del it
        require(rows[0]["compatible"], "Serial RNG drift")
        return rows, max((r for r in rows if r["compatible"]), key=lambda r: r["images_s"])["config"]
    finally:
        restore_rng_state(original)


def trial(snapshot, spec, device, policy, steps=2):
    """Random paired input, real model. Times include synchronization for attribution."""
    set_global_seed(42)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.backends.cudnn.allow_tf32 = policy == "tf32"
        torch.set_float32_matmul_precision("high" if policy == "tf32" else "highest")
    model = build_model(spec, snapshot.config["training"], snapshot.data.age_enabled, pretrained=False).to(device)
    protect_attention(model, policy == "fp16")
    if policy == "channels_last":
        model.to(memory_format=torch.channels_last)
    if policy == "compile":
        model = torch.compile(model)
    x = torch.randn(8, 2, 3, spec.input_size, spec.input_size, pin_memory=device.type == "cuda")
    age = torch.zeros(8, 2, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, fused=policy == "fused")
    scaler = torch.amp.GradScaler("cuda", enabled=policy == "fp16", init_scale=1024.0)
    amp = policy in ("bf16", "fp16")
    times = {k: 0.0 for k in ("transfer", "forward", "backward", "optimizer", "validation")}

    def measure(key, t):
        sync(device)
        if _i:
            times[key] += clock() - t

    for _i in range(steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        for _ in range(2):
            tick = clock()
            images = x.to(device, non_blocking=True)
            if policy == "channels_last":
                images = images.flatten(0, 1).contiguous(memory_format=torch.channels_last).view_as(images)
            measure("transfer", tick)
            tick = clock()
            with torch.autocast(device.type, enabled=amp, dtype=torch.bfloat16 if policy == "bf16" else torch.float16):
                out = model(images, age)
                loss = sum(t.float().square().mean() for t in out.values()) / 2
            measure("forward", tick)
            tick = clock()
            scaler.scale(loss).backward()
            measure("backward", tick)
        tick = clock()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        scaler.step(opt)
        scaler.update()
        measure("optimizer", tick)
        model.eval()
        tick = clock()
        with (
            torch.inference_mode(),
            torch.autocast(device.type, enabled=amp, dtype=torch.bfloat16 if policy == "bf16" else torch.float16),
        ):
            pred = model(images, age)["birads"].float()
        measure("validation", tick)
    seconds = (sum(times.values()) - times["validation"]) / steps
    require(torch.isfinite(pred).all(), "Nonfinite probe")
    return pred.cpu(), dict(
        policy=policy,
        seconds=times,
        steps=steps,
        images_s=32 / seconds,
        updates_min=60 / seconds,
        target_epoch_s=seconds * ((len(snapshot.data.train_df) + 15) // 16),
        validation_s=times["validation"] / steps * ((len(snapshot.data.val_df) + 7) // 8),
        peak_mib=torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0,
    )


def benchmark(snapshot, spec, ds, device, root, rate=None, alternatives=False, compile_probe=False):
    state = capture_rng_state()
    precision = torch.get_float32_matmul_precision()
    tf = torch.backends.cudnn.allow_tf32
    try:
        net = build_backbone(spec, pretrained=False).to(device).eval()
        amp = snapshot.config["training"]["amp"] and device.type == "cuda"
        protect_attention(net, amp)
        rows, chosen = qualify(ds, net, device, amp=amp)
        del net
        trials = []
        primary = "fp16" if amp else "fp32"
        policies = [primary]
        if alternatives and device.type == "cuda":
            policies = ["fp32", "channels_last", "fused", "fp16"]
            if torch.cuda.get_device_capability()[0] >= 8:
                policies.append("tf32")
            if torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported():
                policies.append("bf16")
            if compile_probe:
                policies.append("compile")
        for p in policies:
            try:
                pred, result = trial(snapshot, spec, device, p)
                if p == policies[0]:
                    ref = pred
                result.update(max_abs_logit_delta=float((pred - ref).abs().max()))
                result["compute_only_24_epochs_units"] = (
                    None if rate is None else rate * 24 * (result["target_epoch_s"] + result["validation_s"]) / 3600
                )
                trials.append(result)
            except (RuntimeError, ValueError) as error:
                if p in (primary, policies[0]):
                    raise
                trials.append(dict(policy=p, failed=type(error).__name__))
        return dict(
            hardware=hardware(root),
            loaders=rows,
            chosen=chosen,
            trials=trials,
            units_per_hour=rate,
            attention="torchvision default kernels",
            policy="diagnostic only",
            primary=primary,
            delta_reference=policies[0],
        )
    finally:
        torch.set_float32_matmul_precision(precision)
        torch.backends.cudnn.allow_tf32 = tf
        restore_rng_state(state)
