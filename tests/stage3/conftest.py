from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch import nn

from sanvia.data.age_processing import AgeProcessor
from sanvia.data.preprocessing import IntensityNormalizer
from sanvia.stage3.config import ROOT, plan
from sanvia.stage3.dataset import Pairs, build
from sanvia.utils.config import load_config
from sanvia.utils.io import sha256_file


class Tiny(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.dim, self.mid = 12, 8
        self.body = nn.ModuleList([nn.Sequential(nn.Conv2d(3, 8, 3, 2, 1), nn.GELU()), nn.Conv2d(8, 12, 1)])
        self.depths = [1, 1]
        self.info = dict(arm=arm, pretrained=False)
        self.set_phase(0)

    def set_phase(self, n):
        self.requires_grad_(False)
        if n:
            for m in list(self.body)[-n:]:
                m.requires_grad_(True)

    def forward(self, x):
        mid = torch.nn.functional.avg_pool2d(self.body[0](x), 8)
        z = self.body[1](mid)
        return z.mean((2, 3)), mid, z


@pytest.fixture
def data(tmp_path):
    cfg = load_config(ROOT / "configs")["data"]
    hashes, dims, boxes, rows = {}, {}, {}, []
    for i in range(20):
        r = dict(
            study_id=str(i // 2),
            sample_id=str(i),
            laterality="LR"[i % 2],
            official_split="training",
            final_split="train" if i < 10 else "validation",
            birads_encoded=i % 5,
            density_encoded=i % 4,
            birads_valid=i != 2,
            density_valid=i != 3,
            age=45 if i else np.nan,
        )
        for v in ["cc", "mlo"]:
            name = f"{i}-{v}"
            p = tmp_path / (name + ".png")
            raw = np.zeros((96, 80), np.uint8 if v == "cc" else np.uint16)
            y, x = np.ogrid[:96, :80]
            raw[((x - 35) / 24) ** 2 + ((y - 48) / 40) ** 2 < 1] = (50 + i) * (1 if v == "cc" else 256)
            raw[33:42, 20:28] = np.iinfo(raw.dtype).max
            Image.fromarray(raw).save(p)
            hashes[str(p)] = sha256_file(p)
            dims[name] = (80, 96)
            r.update({v + "_image_id": name, v + "_image_path": str(p), v + "_image_relpath": name, v + "_series_id": "s"})
            if i % 2:
                boxes[name] = [(20, 33, 28, 42), (33, 55, 40, 63)]
        rows.append(r)
    td = SimpleNamespace(
        train_df=pd.DataFrame(rows[:10]),
        val_df=pd.DataFrame(rows[10:]),
        dataset_manifest_hash="synthetic",
        split_id="fixed",
        class_weights=dict(birads=np.arange(1, 6), density=np.ones(4)),
        normalizer=IntensityNormalizer(),
        age_enabled=True,
        age_processor=AgeProcessor().fit(np.array([35, 45, 55])),
        extras=dict(root=tmp_path, paths=cfg["paths"], protocol=cfg, dimensions=dims, verified_png_hashes=hashes),
    )
    cfg["fitted"] = dict(normalizer=td.normalizer.to_dict(), age_processor=td.age_processor.to_dict())
    return td, boxes


@pytest.fixture
def setup(data, tmp_path):
    td, boxes = data

    def make(name="P2", **kw):
        c = plan(name, **kw)
        c.update(resolution=64, workers=0, physical=2, effective=4, epochs=3, patch=32, benchmark_batches=2)
        index, audit, _ = build(td, c, tmp_path / "cache", "code", boxes)
        return c, td, [Pairs(td, p, index, c, boxes) for p in ("train", "validation")]

    return make
