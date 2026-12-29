"""AMP training with immutable effective windows and epoch boundary journals."""

import math
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from filelock import FileLock
from tqdm.auto import tqdm

from sanvia.stage2.stage1_artifacts import require
from sanvia.stage3.checkpointing import Journal, journal, seal
from sanvia.stage3.config import digest
from sanvia.stage3.engine import amp_type, move, optimizer, phase, predict, windows
from sanvia.stage3.localization import localization
from sanvia.stage3.profiling import sync
from sanvia.training.checkpointing import capture_rng_state, restore_rng_state
from sanvia.utils.io import load_json, save_json, sha256_file

from .cohort import exposure
from .dataset import loader
from .evaluation import evaluate, summary
from .objective import Objective, probabilities


def transition(m, c, e):
    if c["schedule"] == "standard":
        info = phase(m, c, e)
    else:
        require(len(m.encoders) == 1 and c["encoder"] == "F0", "Historical schedule is ConvNeXt-Tiny only")
        info = phase(m, c, 1 if e <= 4 else 6)
        if e > 4:
            net = m.encoders[0]
            net.set_phase(4)
            params = list(net.parameters())
            n = round(len(params) * min(1, (e - 4) / 3))
            for j, p in enumerate(params):
                p.requires_grad_(j >= len(params) - n)
            info["phase"] = 1 if e < 7 else 2
    m.train()
    for layer in m.modules():
        if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in layer.parameters()):
            layer.eval()
    active = lambda mod: sum(p.numel() for p in mod.parameters() if p.requires_grad)
    total = sum(p.numel() for p in m.parameters())
    a = active(m)
    details = []
    for net in m.encoders:
        stages = net.stages()
        blocks = [f"{i}.{j}" for i, s in enumerate(stages) for j, b in enumerate(getattr(s, "blocks", s)) if active(b)]
        details.append(
            dict(
                active=len(blocks),
                blocks=blocks,
                stages=[i for i, s in enumerate(stages) if active(s)],
                norms=[n for n, x in net.named_modules() if "norm" in type(x).__name__.lower() and active(x)],
                transitions=[
                    n for n, x in net.named_modules() if (n in ("body.2", "body.4", "body.6") or "downsample" in n) and active(x)
                ],
            )
        )
    return dict(phase=info["phase"], total=total, trainable=a, frozen=total - a, percent=100 * a / total, encoders=details)


class Trainer:
    def __init__(self, m, td, c, device, steps):
        self.m, self.c, self.device, self.steps = m, c, device, steps
        if device.type == "cuda" and c["precision"] == "auto":
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
        else:
            self.dtype = amp_type(c, device)
        self.obj = Objective(td, c, device)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.dtype == torch.float16, init_scale=1024)
        self.retries = 0
        self.reset(1)

    def reset(self, epoch):
        c = self.c
        if c["schedule"] == "historical" and epoch <= 4:
            self.opt = torch.optim.AdamW(
                [dict(params=[p for n, p in self.m.named_parameters() if not n.startswith("encoders.")], name="heads")],
                lr=0.001,
                weight_decay=c["decay"],
            )
            self.sch = torch.optim.lr_scheduler.LambdaLR(self.opt, lambda _: 1.0)
        else:
            self.opt, self.sch = optimizer(self.m, dict(c, epochs=20) if c["schedule"] == "historical" else c, self.steps)

    def forward(self, raw):
        b = move(raw, self.device)
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.dtype != torch.float32):
            out = predict(self.m, b)
        return out, b

    def step(self, window):
        d = self.obj.denominators(window)
        for _ in range(6):
            self.opt.zero_grad(set_to_none=True)
            sums = {}
            for raw in window:
                out, b = self.forward(raw)
                loss, parts = self.obj(out, b, d)
                self.scaler.scale(loss).backward()
                for k, v in parts.items():
                    sums[k] = sums.get(k, 0) + v
            self.scaler.unscale_(self.opt)
            norm = torch.nn.utils.clip_grad_norm_(self.m.parameters(), self.c["clip"])
            if not bool(torch.isfinite(norm) & torch.isfinite(sums["total"])):
                if not self.scaler.is_enabled():
                    raise FloatingPointError("Nonfinite gradient or loss")
                self.scaler.update(new_scale=self.scaler.get_scale() / 2)
                self.retries += 1
                continue
            self.scaler.step(self.opt)
            self.scaler.update()
            self.sch.step()
            return sums
        raise FloatingPointError("Unresolved overflow")

    @torch.no_grad()
    def validate(self, val, curves=False):
        self.m.eval()
        ids = []
        studies = []
        rows = []
        probs = {}
        loss = 0.0
        loc = []
        attention = []
        for _j, window in enumerate(windows(val, self.c), 1):
            den = self.obj.denominators(window)
            for raw in window:
                out, b = self.forward(raw)
                loss = loss + self.obj(out, b, den)[0]
                if "heat" in out:
                    attention.append(out["heat"].float().flatten(2).std(-1).flatten())
                    for ref, regions in zip((r for pair in raw["refs"] for r in pair), out["regions"], strict=True):
                        loc.append((val.dataset.boxes.get(ref["id"], []), regions))
                for k, v in probabilities(out, self.c).items():
                    probs.setdefault(k, []).append(v)
                rows.extend(zip(raw["y3"].tolist(), raw["y5"].tolist(), raw["density"].tolist(), strict=True))
                ids.extend(raw["sample_id"])
                studies.extend(raw["study_id"])
        f = pd.DataFrame(rows, columns=["y3", "y5", "density"])
        f["study_id"], f["sample_id"] = studies, ids
        require(f.sample_id.is_unique and len(f) == len(val.dataset), "Incomplete validation")
        for k, parts in probs.items():
            for i, col in enumerate(torch.cat(parts).cpu().numpy().T):
                f[f"{k}_{i}"] = col
        metrics = evaluate(f, curves)
        metrics["validation_loss"] = float(loss) / _j
        require(math.isfinite(metrics["validation_loss"]), "Nonfinite validation")
        if attention:
            metrics["localization"] = localization(loc)
            metrics["heat_std"] = float(torch.cat(attention).mean())
            require(metrics["heat_std"] > 1e-7 and np.isfinite(metrics["heat_std"]), "Collapsed attention")
        return metrics, f


def peak(device):
    return torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0.0


def benchmark(m, td, datasets, c, device, rate=None):
    """Use a disposable model only. Benchmark never edits the caller's batch size."""
    start = perf_counter()
    attempts = []
    config = c.copy()
    from contextlib import contextmanager

    @contextmanager
    def restore():
        original = {k: v.detach().to("cpu", copy=True) for k, v in m.state_dict().items()}
        rng = capture_rng_state()
        try:
            yield
        finally:
            m.zero_grad(set_to_none=True)
            m.load_state_dict(original)
            restore_rng_state(rng)

    while True:
        attempts.append(config["physical"])
        try:
            with restore():
                return _probe(m, td, datasets, config, device, start, attempts, rate)
        except torch.cuda.OutOfMemoryError:
            if config["physical"] == 1:
                raise
            config["physical"] //= 2
        m.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()


def _probe(m, td, ds, c, device, start, attempts, rate):
    model = m
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    status = transition(model, c, 7)
    train = loader(ds[0], c, True)
    eng = Trainer(model, td, c, device, len(train.batch_sampler.groups()))
    if c["schedule"] == "historical":
        eng.reset(7)
    it = windows(train, c)
    seen = 0
    load = 0.0
    compute = 0.0
    for j in range(2 + c["benchmark_batches"]):
        t = perf_counter()
        w = next(it, None)
        if not w:
            break
        a = perf_counter()
        eng.step(w)
        sync(device)
        if j >= min(2, eng.steps - 1):
            seen += sum(len(b["age"]) for b in w)
            load += a - t
            compute += perf_counter() - a
    model.eval()
    val = loader(ds[1], c, False)
    n = 0
    t = perf_counter()
    with torch.no_grad():
        for j, b in enumerate(val):
            eng.forward(b)
            n += len(b["age"])
            if j + 1 >= c["benchmark_batches"]:
                break
    sync(device)
    vs = n / (perf_counter() - t)
    ts = seen / (load + compute)
    import os
    from tempfile import TemporaryFile

    before = perf_counter()
    with TemporaryFile() as tmp:
        torch.save(
            dict(
                model=model.state_dict(),
                optimizer=eng.opt.state_dict(),
                scheduler=eng.sch.state_dict(),
                scaler=eng.scaler.state_dict(),
            ),
            tmp,
        )
        tmp.flush()
        os.fsync(tmp.fileno())
        size = tmp.tell()
    checkpoint_s = perf_counter() - before
    seconds = sum(map(len, train.batch_sampler.groups())) / ts + len(ds[1]) / vs + checkpoint_s
    return dict(
        physical_attempts=attempts,
        physical=c["physical"],
        accumulation=c["effective"] // c["physical"],
        status=status,
        load_samples_s=seen / max(load, 1e-9),
        train_samples_s=ts,
        val_samples_s=vs,
        epoch_s=seconds,
        fit_s=seconds * c["epochs"],
        peak_mib=peak(device),
        probe_s=perf_counter() - start,
        rate=rate,
        checkpoint_s=checkpoint_s,
        checkpoint_bytes=size,
        backup_s=None,
    )


def done(folder, identity):
    if not (folder / "complete.json").exists():
        return False
    marker = load_json(folder / "complete.json")
    require(
        marker["key"] == digest(identity) and marker["files"] and digest(marker["files"]) == marker["checksum"],
        "Different or corrupt run",
    )
    for n, sha in marker["files"].items():
        require(Path(n).name == n and sha256_file(folder / n) == sha, "Damaged result")
    if marker["weights"]:
        slots = journal(folder, identity)
        require({"last", "best_birads3", "best_density", "best_overall"} <= slots.keys(), "Incomplete backup")
        for entry in slots.values():
            require(sha256_file(folder / entry["file"]) == entry["sha256"], "Damaged backup")
    return True


def train(
    m,
    td,
    ds,
    device,
    identity,
    root,
    archive,
    *,
    resume=True,
    skip=True,
    backup=False,
    interrupt=None,
    rate=None,
    quiet=False,
    overhead=0,
):
    root.mkdir(parents=True, exist_ok=True)
    archive.mkdir(parents=True, exist_ok=True)
    with FileLock(archive / ".writer.lock", timeout=0):
        if done(archive, identity):
            require(skip, "Completed run is immutable")
            return "SKIPPED"
        for folder in (root, archive):
            if (folder / "identity.json").exists():
                require(load_json(folder / "identity.json") == identity, "Incompatible existing run")
            save_json(identity, folder / "identity.json")
        book = Journal(root, identity, archive if backup else None)
        require(resume or not book.slots, "Existing checkpoint, enable resume")
        require(
            book.slots or not (archive / "progress.json").exists(), "Lost local weights. Choose a new protocol or recover backup."
        )
        c = identity["config"]
        tr, val = loader(ds[0], c, True), loader(ds[1], c, False)
        eng = Trainer(m, td, c, device, len(tr.batch_sampler.groups()))
        best = {}
        hist = []
        stale = 0
        stop = False
        backup_s = 0
        if book.slots:
            state = book.load()
            eng.reset(state["epoch"])
            for k, obj in [("model", m), ("optimizer", eng.opt), ("scheduler", eng.sch), ("scaler", eng.scaler)]:
                obj.load_state_dict(state[k])
            best, hist, stale, stop, eng.retries = (
                state["best"],
                state["history"],
                state["stale"],
                state["done"],
                state["retries"],
            )
            restore_rng_state(state["rng"])
            del state
        if not quiet:
            print("Recovery", len(hist), "completed epochs. Private backup", backup)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        previous = sum(h["seconds"] for h in hist)
        for e in range(len(hist) + 1, c["epochs"] + 1):
            if stop:
                break
            t = perf_counter()
            if c["schedule"] == "historical" and e == 5:
                eng.reset(e)
            tr.batch_sampler.epoch = e
            status = transition(m, c, e)
            lr = {g["name"]: g["lr"] for g in eng.opt.param_groups}
            if not quiet:
                print(c["name"], e, status, lr)
            sums = {}
            bar = tqdm(windows(tr, c), desc=f"{c['name']} {e}/{c['epochs']}", total=eng.steps, disable=quiet)
            supervised = 0
            for j, w in enumerate(bar, 1):
                if c["supervise"]:
                    supervised += sum(int(b["loc_valid"].sum()) for b in w)
                for k, v in eng.step(w).items():
                    sums[k] = sums.get(k, 0) + v
                if not quiet and j % 25 == 0:
                    bar.set_postfix({k: round(float(v) / j, 4) for k, v in sums.items()})
            require(j == eng.steps and (not c["supervise"] or supervised > 0), "Incomplete training or no verified labels")
            metrics, _ = eng.validate(val)
            scores = summary(metrics)
            labels = []
            for k in ("birads3", "density", "overall", "birads5"):
                if k in scores and (k not in best or scores[k] > best[k]["value"]):
                    best[k] = dict(value=scores[k], epoch=e)
                    labels.append("best_" + k)
            stale = 0 if "best_birads3" in labels or e <= c["transition"] else stale + 1
            stop = e == c["epochs"] or (not c["screen"] and stale >= c["patience"])
            hist.append(
                dict(
                    epoch=e,
                    **status,
                    lr=lr,
                    seconds=perf_counter() - t,
                    stale=stale,
                    **scores,
                    supervised=supervised,
                    exposure=exposure(td.train_df, tr.batch_sampler.groups()) if c["balance"] == "G5" else None,
                    head_disagreement=metrics.get("head_disagreement"),
                    losses={k: float(v) / j for k, v in sums.items()},
                    val_loss=metrics["validation_loss"],
                    peak_mib=peak(device),
                )
            )
            state = dict(
                epoch=e,
                optimizer=eng.opt.state_dict(),
                scheduler=eng.sch.state_dict(),
                scaler=eng.scaler.state_dict(),
                model=m.state_dict(),
                best=best,
                history=hist,
                stale=stale,
                done=stop,
                retries=eng.retries,
                rng=capture_rng_state(),
                sampler=dict(epoch=e, seed=c["seed"], algorithm="v1", updates=j),
                accumulation_boundary=0,
            )
            save_remote = backup and (stop or e % c["backup_interval"] == 0)
            ts = perf_counter()
            book.commit(state, labels, save_remote)
            backup_s += perf_counter() - ts
            if interrupt == e:
                raise InterruptedError("Simulated interruption")
            elapsed = perf_counter() - start + previous + overhead
            progress = dict(
                epoch=e,
                best=best,
                stale=stale,
                patience=c["patience"],
                elapsed_s=elapsed,
                eta_s=0 if stop else (elapsed - overhead) / e * (c["epochs"] - e),
                units=elapsed * rate / 3600 if rate else None,
                backup="synced" if save_remote else "local",
                latest=scores,
                peak_mib=peak(device),
            )
            save_json(progress, archive / "progress.json")
            if not quiet:
                print(progress)
        selected = book.load("best_birads3")
        m.load_state_dict(selected["model"])
        metrics, f = eng.validate(val, True)
        require(abs(metrics["y3"]["macro_f1"] - best["birads3"]["value"]) < 1e-7, "Best checkpoint replay failed")
        metrics.update(best=best, epoch=selected["epoch"], official_test_used=False, selection="birads3")
        elapsed = previous + perf_counter() - start + overhead
        resource = dict(
            wall_s=elapsed,
            units=elapsed * rate / 3600 if rate else None,
            peak_mib=peak(device),
            checkpoint_and_backup_s=backup_s,
            private_backup=backup,
            overflow_retries=eng.retries,
            epochs=len(hist),
        )
        files = ["identity.json", "metrics.json", "history.csv", "resources.json"]
        for folder in [root, archive]:
            save_json(metrics, folder / "metrics.json")
            save_json(resource, folder / "resources.json")
            pd.DataFrame(hist).to_csv(folder / "history.csv", index=False)
            private = folder == root or backup
            if private:
                f.to_csv(folder / "predictions.csv", index=False)
            seal(folder, identity, files + (["predictions.csv"] if private else []), private)
        return summary(metrics)
