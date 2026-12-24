"""Measured FP32 training and validation acceleration for the pinned Colab local runner."""

from __future__ import annotations

import gc
import hashlib
import math
import os
import time
from collections import deque
from contextlib import contextmanager
from statistics import median
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from sanvia.clean_stage1 import benchmark, training
from sanvia.evaluation.evaluator import NUM_CLASSES, evaluate
from sanvia.evaluation.metrics import compute_task_metrics, selection_score
from sanvia.models.backbone_factory import get_backbone_spec
from sanvia.stage2.stage1_artifacts import require
from sanvia.training import trainer
from sanvia.training.checkpointing import capture_rng_state, restore_rng_state
from sanvia.training.losses import MultiTaskLoss
from sanvia.utils.config import config_hash
from sanvia.utils.io import save_json, sha256_file

PIN = "bd307cc3d78e457409f27f4d735b87ba70022529"
TASKS = tuple(NUM_CLASSES)


def targets(batch, device):
    """Use CPU masks to avoid synchronous GPU nonzero and scalar checks."""
    labels = {}
    for task in TASKS:
        valid = batch[task + "_mask"].bool()
        require(valid.device.type == "cpu", "Expected host-side validity flags")
        if valid.all():
            labels[task] = (None, batch[task].to(device, non_blocking=True))
        else:
            rows = valid.nonzero().flatten()
            labels[task] = (rows.to(device, non_blocking=True), batch[task][rows].to(device, non_blocking=True))
    return labels


def objective(out, labels, criterion):
    parts = {}
    for task in TASKS:
        rows, truth = labels[task]
        logits = out[task]
        if truth.numel() == 0:
            parts[task] = logits.sum() * 0.0
        else:
            valid = logits if rows is None else logits[rows]
            parts[task] = F.cross_entropy(valid.float(), truth, weight=getattr(criterion, task).weight)
    return criterion.w_birads * parts["birads"] + criterion.w_density * parts["density"], parts


class EpochTimer:
    """Sample stream timings without synchronizing each observed batch."""

    def __init__(self, device):
        self.device = device
        self.events = []
        self.wait = 0.0
        self.start = time.perf_counter()

    @contextmanager
    def span(self, name, step):
        if self.device.type != "cuda" or step % 16:
            yield
            return
        first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        first.record()
        yield
        last.record()
        self.events.append((name, first, last))

    def finish(self):
        if self.events:
            torch.cuda.synchronize(self.device)
        stats = dict(seconds=time.perf_counter() - self.start, host_loader_wait_s=self.wait)
        for name in sorted({item[0] for item in self.events}):
            stats[name + "_ms"] = median(a.elapsed_time(b) for key, a, b in self.events if key == name)
        return stats


def pass_batches(model, loader, criterion, device, owner=None):
    """Keep optimizer order. Queue small detached outputs and read them in bulk."""
    train = owner is not None
    timer = EpochTimer(device)
    model.train(train)
    if train:
        owner.optimizer.zero_grad(set_to_none=True)
    cuda = device.type == "cuda"
    stream = torch.cuda.Stream(device=device) if cuda else None
    current = torch.cuda.current_stream(device) if cuda else None
    pending = deque()
    sizes, values, ids = [], [], []
    truth, masks, pred, probs = ({task: [] for task in TASKS} for _ in range(4))
    it = iter(loader)
    for i in range(len(loader)):
        if len(pending) >= 3:
            pending.popleft().synchronize()
        tick = time.perf_counter()
        batch = next(it)
        timer.wait += time.perf_counter() - tick
        with torch.cuda.stream(stream) if cuda else torch.no_grad():
            with timer.span("transfer", i):
                images = batch["images"].to(device, non_blocking=True)
                age = batch["age"].to(device, non_blocking=True) if "age" in batch else None
                labels = targets(batch, device)
        if cuda:
            current.wait_stream(stream)
            for x in (images, age, *(v for pair in labels.values() for v in pair)):
                if x is not None:
                    x.record_stream(current)
        with timer.span("forward_loss", i):
            out = model(images, age)
            loss, parts = objective(out, labels, criterion)
        if train:
            with timer.span("backward", i):
                owner.scaler.scale(loss / owner.accum).backward()
            if (i + 1) % owner.accum == 0 or i + 1 == len(loader):
                with timer.span("optimizer", i + 1 - owner.accum):
                    clip = owner.t.get("gradient_clip_norm")
                    if clip:
                        owner.scaler.unscale_(owner.optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
                    owner.scaler.step(owner.optimizer)
                    owner.scaler.update()
                    owner.optimizer.zero_grad(set_to_none=True)
                    if owner.scheduler is not None:
                        owner.scheduler.step()
        sizes.append(images.shape[0])
        values.append(loss.detach() if train else torch.stack([loss, *(parts[t] for t in TASKS)]))
        if not train:
            ids.extend(batch["sample_id"])
        for t in TASKS:
            truth[t].append(batch[t].numpy())
            masks[t].append(batch[t + "_mask"].numpy())
            scores = out[t].detach()
            if not train:
                scores = torch.softmax(scores.float(), dim=1)
                probs[t].append(scores)
            pred[t].append(scores.argmax(1))
        if cuda:
            pending.append(current.record_event())
    # Exhaust the original sampler, including its final generator advance and prefetch cleanup.
    require(next(it, None) is None, "Unexpected extra batch")
    n = sum(sizes)
    host = torch.stack(values).cpu().tolist()

    def mean(rows):
        return sum(x * bs for x, bs in zip(rows, sizes, strict=True)) / max(n, 1)

    if train:
        result = {"train_loss": mean(host)}
    else:
        result = {"n_samples": n, "predictions": pd.DataFrame({"sample_id": ids})}
        for key, col in zip(("loss", "loss_birads", "loss_density"), zip(*host, strict=True), strict=True):
            result[key] = mean(col)
    for t, k in NUM_CLASSES.items():
        y = np.concatenate(truth[t])
        mask = np.concatenate(masks[t]).astype(bool)
        p = torch.cat(pred[t]).cpu().numpy()
        if train:
            metrics = compute_task_metrics(y[mask], p[mask], np.eye(k)[p[mask]], k)
            result["train_macro_f1_" + t] = metrics["macro_f1"]
        else:
            result[t] = compute_task_metrics(y[mask], p[mask], torch.cat(probs[t]).cpu().numpy()[mask], k)
            for suffix, arr in (("_true", y), ("_pred", p), ("_valid", mask)):
                result["predictions"][t + suffix] = arr
    if train:
        result["train_macro_f1_mean"] = float(np.mean([result["train_macro_f1_" + t] for t in TASKS]))
    else:
        result["selection_score"] = selection_score(result["birads"]["macro_f1"], result["density"]["macro_f1"])
    return result, timer.finish()


class MeasuredTrainer(training.RollingTrainer):
    """Only the in-epoch steps change. The final best-epoch replay uses the frozen evaluator."""

    accelerated = True

    def _train_epoch(self):
        if not self.accelerated:
            start = time.perf_counter()
            result = super()._train_epoch()
            self.train_stats = dict(seconds=time.perf_counter() - start)
            return result
        require(not self.amp and isinstance(self.criterion, MultiTaskLoss), "Requires original FP32 multitask protocol")
        result, self.train_stats = pass_batches(self.model, self.train_loader, self.criterion, self.device, self)
        return result

    @torch.no_grad()
    def _validation(self, model, loader, criterion, device, amp):
        if not self.accelerated:
            start = time.perf_counter()
            result = evaluate(model, loader, criterion, device, amp)
            self.val_stats = dict(seconds=time.perf_counter() - start)
            return result
        require(not amp, "Requires original FP32 evaluation")
        result, self.val_stats = pass_batches(model, loader, criterion, device)
        return result

    def fit(self, resume=False):
        with patch.object(trainer, "evaluate", self._validation):
            return super().fit(resume=resume)

    def _save_epoch(self, payload, improved):
        start = time.perf_counter()
        super()._save_epoch(payload, improved)
        saved = time.perf_counter() - start
        record = dict(epoch=payload["epoch"], train=self.train_stats, validation=self.val_stats, checkpoint_s=saved)
        self.timings.append(record)
        t = self.train_stats
        wait = f" (host input wait {t['host_loader_wait_s']:.1f}s)" if "host_loader_wait_s" in t else ""
        print(
            f"Time | train {t['seconds']:.1f}s{wait} | validation {self.val_stats['seconds']:.1f}s | checkpoint {saved:.1f}s",
            flush=True,
        )
        if "forward_loss_ms" in t:
            print("GPU sampled median ms", {k: round(v, 2) for k, v in t.items() if k.endswith("_ms")}, flush=True)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.timings = []


def fingerprint(model, optimizer, train, val):
    """Compare all weights, buffers, optimizer moments, metrics and validation rows."""
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    for group in optimizer.param_groups:
        for param in group["params"]:
            for key, value in sorted(optimizer.state.get(param, {}).items()):
                digest.update(key.encode())
                digest.update(value.detach().cpu().numpy().tobytes() if torch.is_tensor(value) else repr(value).encode())
    clean = dict(val)
    predictions = clean.pop("predictions")
    digest.update(predictions.to_csv(index=False).encode())
    digest.update(config_hash(dict(train=train, val=clean), 64).encode())
    state = capture_rng_state()
    for value in [state["torch"], *(state["cuda"] or [])]:
        digest.update(value.cpu().numpy().tobytes())
    return digest.hexdigest()


def synthetic_batch(spec, cfg, age, device):
    size = cfg["training"]["batch_size"]
    batches = []
    for n in range(3):
        b = dict(
            images=torch.randn(size, 2, 3, spec.input_size, spec.input_size),
            sample_id=[f"synthetic-{n}-{i}" for i in range(size)],
        )
        if age:
            b["age"] = torch.randn(size, 2)
        for name, k in NUM_CLASSES.items():
            b[name] = (torch.arange(size) + n) % k
            b[name + "_mask"] = torch.ones(size, dtype=torch.bool)
            if n == 1:
                b[name + "_mask"][0] = False
            if n == 2 and name == "density":
                b[name + "_mask"].fill_(False)
        if device.type == "cuda":
            b = {k: (v.pin_memory() if torch.is_tensor(v) else v) for k, v in b.items()}
        batches.append(b)
    return batches


def trial(cls, cfg, name, age, device, local):
    """No pretrained weights, clinical records or disk checkpoints in the speed gate."""
    training.set_global_seed(cfg.get("probe_seed", 123), True)
    spec = get_backbone_spec(cfg, name)
    batches = synthetic_batch(spec, cfg, age, device)
    model = training.build_model(spec, cfg["training"], age, pretrained=False).to(device)
    criterion = MultiTaskLoss(torch.arange(1, 6).float(), torch.arange(1, 5).float(), cfg["training"]["loss"]["task_weights"])
    runner = cls(model, cfg, batches * 2, batches, criterion, device, local, {})
    runner._enter_phase(2)
    model.unfreeze_top_fraction(1.0)
    check = runner._validation if cls is MeasuredTrainer else evaluate

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    # Warm kernels, memory pools and AdamW state before timing.
    runner.train_loader = batches[:2]
    runner._train_epoch()
    check(model, batches[:1], criterion, device, False)
    runner.train_loader = batches * 2
    sync()
    start = time.perf_counter()
    train = runner._train_epoch()
    val = check(model, batches, criterion, device, False)
    sync()
    elapsed = time.perf_counter() - start
    require(math.isfinite(train["train_loss"]) and math.isfinite(val["loss"]), "Non-finite synthetic comparison")
    return fingerprint(model, runner.optimizer, train, val), elapsed


@contextmanager
def preserve_runtime():
    old = capture_rng_state()
    precision = torch.get_float32_matmul_precision()
    flags = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark, torch.backends.cudnn.allow_tf32)
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    keys = ("PYTHONHASHSEED", "CUBLAS_WORKSPACE_CONFIG")
    env = {k: os.environ.get(k) for k in keys}
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        torch.set_float32_matmul_precision(precision)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark, torch.backends.cudnn.allow_tf32 = flags
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        for k, v in env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        restore_rng_state(old)


def qualify(cfg, name, age, device, local):
    print("Synthetic FP32 benchmark", name, "| no target images or weight downloads", flush=True)
    speeds = {"original": [], "candidate": []}
    digests = set()
    with preserve_runtime():
        for cls in (training.RollingTrainer, MeasuredTrainer, MeasuredTrainer, training.RollingTrainer):
            sig, elapsed = trial(cls, cfg, name, age, device, local)
            speeds["candidate" if cls is MeasuredTrainer else "original"].append(elapsed)
            digests.add(sig)
            gc.collect()
    ratio = median(speeds["original"]) / median(speeds["candidate"])
    match = len(digests) == 1
    use = match and ratio >= 1.05
    print(
        f"{name} | exact parity {match} | synthetic train + validation {ratio:.2f}x | "
        + ("optimized FP32" if use else "original FP32"),
        flush=True,
    )
    return dict(model=name, timings=speeds, ratio=ratio, parity=match, optimized=use)


def prepare(b, run_local):
    """Select per model, retain the existing cache, prefetch, consent and publication controls."""
    require(b.checked and b.record["commit"] == PIN and not b.cfg["training"]["amp"], "Use the pinned FP32 local notebook")
    require(not hasattr(run_local, "compute_tests"), "Compute benchmark already installed")
    require(hasattr(run_local, "fast_cache") and run_local.fast_cache.td is b.data, "Enable the input cache first")
    require(torch.cuda.is_available(), "GPU required")
    device = torch.device("cuda")
    code = sha256_file(__file__)
    results = {}

    def check(name):
        if name not in results:
            try:
                results[name] = qualify(b.cfg, name, b.data.age_enabled, device, b.local)
            except torch.cuda.OutOfMemoryError:
                results[name] = dict(model=name, optimized=False, reason="Synthetic benchmark out of memory")
                print("Insufficient benchmark memory. Keeping original FP32.", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        return results[name]

    with b.lock:
        b.verify()
        todo = b.pending()
        require(todo, "No pending jobs")
        print("Verified completed runs", len(b.plan) - len(todo), "| next", todo[0])
        check(todo[0][0])
    original = benchmark.train_one

    def run_one(cfg, td, name, seed, protocol, folder, local, device, *, pretrained):
        require(protocol == b.key and td is b.data and pretrained and device.type == "cuda", "Unexpected run context")
        decision = check(name)
        rows = []

        class Timed(MeasuredTrainer):
            accelerated = decision["optimized"]

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.timings = rows

        stamp = b.root / "input_timing" / f"compute-{time.time_ns()}.json"
        meta = dict(protocol=b.key, helper_sha256=code, benchmark=decision, seed=seed, device=torch.cuda.get_device_name(device))
        save_json(meta, stamp)
        start = time.perf_counter()
        with patch.object(training, "RollingTrainer", Timed):
            original(cfg, td, name, seed, protocol, folder, local, device, pretrained=pretrained)
        save_json(dict(meta, epoch_timings=rows, run_wall_s=time.perf_counter() - start), stamp)

    def run(current, answer, limit):
        require(current is b and current.checked and answer == "TRAIN CLEAN STAGE 1", "Explicit start required")
        require(benchmark.train_one is original, "Unexpected trainer change")
        with patch.object(benchmark, "train_one", run_one):
            return run_local(current, answer, limit)

    run.compute_tests = results
    run.original = run_local
    run.fast_cache = run_local.fast_cache
    if hasattr(run_local, "lookahead"):
        run.lookahead = run_local.lookahead
    print("COMPUTE CHECK COMPLETE | no real training started", flush=True)
    return run
