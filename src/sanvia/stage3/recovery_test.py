"""An isolated CPU interruption drill, including non-empty AMP scaler state."""

import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from sanvia.stage2.stage1_artifacts import require
from sanvia.training.checkpointing import capture_rng_state, restore_rng_state

from .checkpointing import Journal, select


def drill():
    initial = capture_rng_state()
    try:
        with TemporaryDirectory() as tmp:
            return exercise(Path(tmp))
    finally:
        restore_rng_state(initial)


def exercise(root):
    identity = {"synthetic": True, "version": 1}

    def run(folder, stop, backup=None):
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Dropout(0.3))
        opt = torch.optim.AdamW(model.parameters(), lr=0.01)
        scheduler = torch.optim.lr_scheduler.StepLR(opt, 1, 0.8)
        scaler = torch.amp.GradScaler("cpu", growth_interval=2)
        journal = Journal(root / folder, identity, backup)
        start, best = 1, {}
        if journal.slots:
            prior = journal.load()
            for name, obj in zip(("model", "optimizer", "scheduler", "scaler"), (model, opt, scheduler, scaler), strict=True):
                obj.load_state_dict(prior[name])
            best = prior["best"]
            start = prior["epoch"] + 1
            restore_rng_state(prior["rng"])
        for epoch in range(start, stop + 1):
            opt.zero_grad()
            x = torch.randn(6, 3) * random.random() + np.random.random()
            with torch.autocast("cpu", dtype=torch.bfloat16):
                loss = model(x).float().square().mean()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            scheduler.step()
            labels = select(best, dict(birads=-epoch, density=epoch, overall=-abs(epoch - 2)), epoch)
            journal.commit(
                dict(
                    epoch=epoch,
                    model=model.state_dict(),
                    optimizer=opt.state_dict(),
                    scheduler=scheduler.state_dict(),
                    scaler=scaler.state_dict(),
                    rng=capture_rng_state(),
                    best=best,
                ),
                labels,
                backup is not None,
            )
        return journal

    control = run("control", 4)
    backup = root / "private"
    run("lost", 2, backup)
    random.random()
    np.random.random()
    torch.rand(7)
    restored = run("fresh", 4, backup)
    for key in ("last", "best_birads", "best_density", "best_overall"):
        a, b = control.load(key), restored.load(key)
        for field in ("model", "optimizer", "scheduler", "scaler", "best", "epoch"):
            torch.testing.assert_close(a[field], b[field], rtol=0, atol=0)
        for rng in ("python", "numpy"):
            np.testing.assert_equal(a["rng"][rng], b["rng"][rng])
        torch.testing.assert_close(a["rng"]["torch"], b["rng"]["torch"], rtol=0, atol=0)
    require(bool(b["scaler"]), "Empty scaler state")
    return dict(status="PASS", backup="local synthetic only", epochs=4, interrupted_after=2, amp="CPU BF16", best=b["best"])
