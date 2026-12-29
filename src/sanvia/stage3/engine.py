"""Effective-batch optimization, phase transitions and validation."""

import math
from itertools import islice
from time import perf_counter

import pandas as pd
import torch
from tqdm.auto import tqdm

from sanvia.stage2.stage1_artifacts import require

from .config import R1, R2
from .evaluation import TASKS, evaluate
from .localization import localization, stratified
from .losses import denominators, effective_weights, loss


def phase(model, c, epoch):
    stage = 0 if c["screen"] or epoch <= 2 else 1 if epoch <= 5 else 2
    # Keep the phase boundaries shared with P0. Four F0
    # stages start at body[0], including the stem and all downsamplers.
    full = stage == 2 and c["name"] in (R1, R2)
    for net in model.encoders:
        net.set_phase(len(net.depths) if full else stage)
        if full:
            require(all(p.requires_grad for p in net.parameters()), f"{c['name']} encoder is partially frozen")
    model.train()
    total = sum(p.numel() for p in model.parameters())
    active = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return dict(
        phase=stage,
        trainable=active,
        frozen=total - active,
        percent=100 * active / total,
        blocks=[
            dict(
                total=sum(n.depths),
                trainable_norms=[
                    name
                    for name, m in n.named_modules()
                    if "norm" in type(m).__name__.lower() and any(p.requires_grad for p in m.parameters())
                ],
                trainable_transitions=[
                    name
                    for name, m in n.named_modules()
                    if ("downsample" in name or name in ("body.2", "body.4", "body.6") and n.arm in ("F0", "F2", "F3"))
                    and any(p.requires_grad for p in m.parameters())
                ],
                active=sum(n.depths) if full else sum(n.depths[-stage:]) if stage else 0,
                parameters=sum(p.numel() for p in n.parameters() if p.requires_grad),
            )
            for n in model.encoders
        ],
    )


def optimizer(model, c, steps):
    groups = [
        dict(params=[p for n, p in model.named_parameters() if not n.startswith("encoders.")], lr=c["head_lr"], name="heads")
    ]
    if not c["screen"]:
        groups.append(dict(params=list(model.encoders.parameters()), lr=c["encoder_lr"], name="encoders"))
    opt = torch.optim.AdamW(groups, weight_decay=c["decay"])

    # Keep a one-epoch warm-up and decouple the decay horizon from the fit budget.
    horizon = c.get("cosine_horizon", c["epochs"])
    decay_steps = max(1, steps * (horizon - 1))

    def factor(step):
        if step < steps:
            return (step + 1) / steps
        return 0.01 + 0.99 * (1 + math.cos(math.pi * (step - steps) / decay_steps)) / 2

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, factor)


def amp_type(c, device):
    name = c["precision"]
    if device.type == "cpu" or name == "fp32":
        return torch.float32
    if name == "bf16":
        require(torch.cuda.is_bf16_supported(), "BF16 unavailable")
    return torch.bfloat16 if name != "fp16" and torch.cuda.is_bf16_supported() else torch.float16


def windows(loader, c):
    it = iter(loader)
    while batch := list(islice(it, c["effective"] // c["physical"])):
        yield batch


def move(b, device):
    def send(x):
        return x.to(device, non_blocking=True) if torch.is_tensor(x) else x

    return {k: [send(x) for x in v] if k == "features" else send(v) for k, v in b.items()}


def predict(model, b):
    return model(images=b.get("images"), age=b["age"], refs=b.get("refs"), features=b.get("features"))


class Engine:
    def __init__(self, model, c, td, device):
        self.model, self.c, self.device = model, c, device
        self.cpu = {k: torch.as_tensor(w, dtype=torch.float32) for k, w in td.class_weights.items()}
        if c["focal"]:
            self.cpu["birads"] = effective_weights(td.train_df, c["focal_beta"])
        self.weights = {k: w.to(device) for k, w in self.cpu.items()}
        self.dtype = amp_type(c, device)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.dtype == torch.float16, init_scale=1024)
        self.opt, self.schedule = optimizer(model, c, math.ceil(len(td.train_df) / c["effective"]))
        self.retries = 0

    def forward(self, raw, den):
        b = move(raw, self.device)
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.dtype != torch.float32):
            out = predict(self.model, b)
        total, parts = loss(out, b, self.weights, den, self.c)
        return out, total, parts

    def step(self, batches):
        den = denominators(batches, self.cpu)
        for _ in range(6):
            self.opt.zero_grad(set_to_none=True)
            sums = {}
            for raw in batches:
                _, total, parts = self.forward(raw, den)
                self.scaler.scale(total).backward()
                for k, v in parts.items():
                    sums[k] = sums.get(k, 0) + v
            self.scaler.unscale_(self.opt)
            norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.c["clip"])
            if not bool(torch.isfinite(norm) & torch.isfinite(sums["total"])):
                if not self.scaler.is_enabled():
                    raise FloatingPointError("Nonfinite effective batch")
                self.scaler.update(new_scale=self.scaler.get_scale() / 2)
                self.retries += 1
                continue
            self.scaler.step(self.opt)
            self.scaler.update()
            self.schedule.step()
            return sums
        raise FloatingPointError("Unresolved FP16 overflow")

    def train_epoch(self, loader, epoch, status, rate, quiet=False):
        loader.dataset.epoch.fill_(epoch)
        # Seed the sampler independently of worker creation on persistent and resumed runs.
        loader.sampler.generator = torch.Generator().manual_seed(self.c["seed"] + epoch)
        sums = {}
        lost = clipped = images = lesions = 0
        start = perf_counter()
        with tqdm(
            total=len(loader),
            desc=f"{self.c['name']} {self.c['encoder']} phase {status['phase']} {epoch}/{self.c['epochs']}",
            disable=quiet,
            mininterval=2,
            leave=False,
        ) as bar:
            for n, batches in enumerate(windows(loader, self.c), 1):
                for batch in batches:
                    if "loc_valid" in batch:
                        images += int(batch["loc_valid"].sum())
                        lesions += int(batch["lesions"].sum())
                        lost += int(batch["clipping"][:, :, 0].sum())
                        clipped += int(batch["clipping"][:, :, 1].sum())
                parts = self.step(batches)
                for k, v in parts.items():
                    sums[k] = sums.get(k, 0) + v
                bar.update(len(batches))
                if n == 1 or n % 20 == 0:
                    elapsed = perf_counter() - start
                    bar.set_postfix(
                        loss=round(sums["total"].item() / n, 4),
                        remaining=len(loader) - bar.n,
                        lr=[f"{g['lr']:.1e}" for g in self.opt.param_groups],
                        MiB=round(torch.cuda.memory_allocated() / 2**20),
                        units=round(elapsed * rate / 3600, 3) if rate else "—",
                    )
        return dict(
            {k: float(v) / n for k, v in sums.items()},
            augmented_boxes_lost=lost,
            augmented_boxes_clipped=clipped,
            supervised_images=images,
            supervised_lesions=lesions,
        )

    @torch.no_grad()
    def validate(self, loader, calibrate=False):
        self.model.eval()
        ids, studies, regions, heat = [], [], [], []
        labels = []
        prob = {t: [] for t in TASKS}
        truth = {t: [] for t in TASKS}
        sums = {}
        for _n, batches in enumerate(windows(loader, self.c), 1):
            den = denominators(batches, self.cpu)
            for b in batches:
                out, _, parts = self.forward(b, den)
                for k, v in parts.items():
                    sums[k] = sums.get(k, 0) + v
                ids.extend(b["sample_id"])
                studies.extend(b["study_id"])
                for t in TASKS:
                    prob[t].append(out[t].float().softmax(1))
                    truth[t].append(b[t])
                if "heat" in out:
                    heat.append(out["heat"].flatten(2).std(-1).flatten())
                    for ref, r in zip((x for pair in b["refs"] for x in pair), out["regions"], strict=True):
                        labels.append(
                            loader.dataset.categories.get(
                                ref["id"], ["unspecified"] * len(loader.dataset.boxes.get(ref["id"], ()))
                            )
                        )
                        regions.append((loader.dataset.boxes.get(ref["id"], ()), r))
        frame = pd.DataFrame(dict(sample_id=ids, study_id=studies))
        for t, k in TASKS.items():
            p = torch.cat(prob[t]).cpu().numpy()
            y = torch.cat(truth[t]).numpy()
            frame[t + "_valid"] = y >= 0
            frame[t + "_true"] = y
            frame[t + "_pred"] = p.argmax(1)
            frame[[f"{t}_prob_{i}" for i in range(k)]] = p
        m = evaluate(frame, calibrate)
        m["loss"] = {k: float(v) / _n for k, v in sums.items()}
        require(math.isfinite(m["loss"]["total"]), "Nonfinite validation loss")
        if heat:
            spread = torch.cat(heat)
            require(torch.isfinite(spread).all() and spread.median() > 1e-5, "Attention collapsed")
            m["localization"] = dict(
                localization(regions),
                strata=stratified([(b, r, left) for (b, r), left in zip(regions, labels, strict=True)]),
                median_spread=float(spread.median()),
                fallback=sum(not r for _, r in regions),
            )
        return m, frame
