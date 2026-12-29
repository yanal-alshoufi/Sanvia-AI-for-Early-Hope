"""Local CPU fixtures. No Drive access or model downloads."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn

from sanvia.stage2.stage1_artifacts import require
from sanvia.stage3.checkpointing import Journal
from sanvia.stage3.dataset import store_array
from sanvia.training.checkpointing import capture_rng_state, restore_rng_state
from sanvia.utils.seed import set_global_seed

from .cohort import encode
from .dataset import BreastDataset
from .images import canonical, unpad
from .objective import model_for
from .registry import plan
from .training import train


class Tiny(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.mid = self.dim = 8
        self.body = nn.Sequential(*[nn.Sequential(nn.Conv2d(3 if not i else 8, 8, 3, 2, 1), nn.GELU()) for i in range(4)])
        self.depths = [1] * 4
        self.info = {"pretrained": False, "arm": arm}
        self.set_phase(0)

    def set_phase(self, count):
        self.requires_grad_(False)
        for layer in list(self.body)[4 - count :]:
            layer.requires_grad_(True)

    def stages(self):
        return list(self.body)

    def forward(self, x):
        z = self.body(x)
        return z.mean((2, 3)), z, z


def fixture(root, c):
    spec = dict(
        resolution=32,
        pre="PRE0",
        margin=0.05,
        standard=dict(
            interpolation="bilinear",
            antialias=True,
            pad_value=0.0,
            imagenet_mean=[0.485, 0.456, 0.406],
            imagenet_std=[0.229, 0.224, 0.225],
        ),
    )
    rng = np.random.default_rng(9)
    idx = {}
    boxes = {}
    frames = []
    for split, n in [("train", 21), ("validation", 10)]:
        rows = []
        for i in range(n):
            k = f"{split}-{i}"
            rows.append(
                dict(
                    study_id=f"{split}-{i // 2}",
                    sample_id=k,
                    birads_original=i % 5 + 1,
                    birads_encoded=i % 5,
                    birads_valid=i != 20,
                    density_encoded=i % 4,
                    density_valid=i != 19,
                    cc_image_id=k + "cc",
                    mlo_image_id=k + "mlo",
                    final_split=split,
                    official_split="training",
                )
            )
            for v in ("cc", "mlo"):
                key = k + v
                raw = rng.integers(0, 255, (48, 36), dtype="uint8")
                x, m = canonical(raw, "L", spec)
                path = root / (key + ".npy")
                native = root / (key + "-native.npy")
                store_array(native, raw)
                store_array(path, unpad(x, m).flatten())
                idx[key] = dict(m, path=str(path), native=str(native), offset=0)
                if i % 4 == 0:
                    boxes[key] = [(7, 9, 21, 23)]
        frames.append(encode(pd.DataFrame(rows)))
    td = SimpleNamespace(
        train_df=frames[0],
        val_df=frames[1],
        age_enabled=False,
        normalizer=lambda a: a.astype("float32") / 255,
        extras=dict(protocol=dict(preprocessing=spec["standard"], augmentation=dict(c["augmentation"], enabled=True))),
    )
    return td, [BreastDataset(td, p, idx, c, boxes, spec) for p in ("train", "validation")]


def drill(approved_remote=None):
    init = capture_rng_state()
    try:
        with TemporaryDirectory() as tmp:
            return _exercise(Path(tmp), approved_remote)
    finally:
        restore_rng_state(init)


def _exercise(root, remote):
    c = dict(plan("T3", balance="G3", workers=0, physical=4, epochs=4), resolution=32, backup_interval=1)
    td, ds = fixture(root, c)
    ident = dict(config=c, synthetic=True)

    def run(name, archive, stop=None):
        set_global_seed(42)
        model = model_for(c, td, Tiny)
        return train(model, td, ds, torch.device("cpu"), ident, root / name, archive, backup=True, interrupt=stop, quiet=True)

    run("full", root / "base")
    dest = remote or root / "remote"
    try:
        run("first", dest, 2)
    except InterruptedError:
        pass
    else:
        raise AssertionError("No interruption")
    run("resume", dest)
    a, b = [Journal(root / n, ident).load() for n in ["full", "resume"]]
    require(
        all(torch.equal(v, b["model"][k]) for k, v in a["model"].items())
        and a["best"] == b["best"]
        and a["scheduler"] == b["scheduler"],
        "Recovery drift",
    )
    require(run("resume", dest) == "SKIPPED", "Duplicate fit")
    return dict(
        status="PASS",
        synthetic=True,
        epochs=4,
        interruption=2,
        private_drive=bool(remote),
        slots=list(Journal(root / "resume", ident).slots),
    )
