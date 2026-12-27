from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from sanvia.models.backbone_factory import FeatureBackbone, get_backbone_spec
from sanvia.models.multitask_model import MultiViewMultiTaskModel
from sanvia.stage2.export import verify_initialization
from sanvia.stage2.synthetic import smoke_inputs
from sanvia.stage2b.cache import LocalSource
from sanvia.stage2b.config import BACKBONES, NAMES, ROOT, protocol
from sanvia.stage2b.recovery import Run
from sanvia.utils.io import sha256_file
from sanvia.utils.seed import set_global_seed


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Identity(),
            *[nn.Sequential(*[nn.Identity() for _ in range(n)]) if n else nn.Linear(3, 3) for n in [3, 0, 3, 0, 9, 0, 3]],
        )
        self.features[-1][-1] = nn.Linear(3, 3)
        self.features[-3][-1] = nn.Linear(3, 3)
        self.classifier = nn.Sequential(nn.LayerNorm(3))

    def forward(self, x):
        return self.classifier(self.features(x.mean((2, 3))))


def tiny(spec, pretrained=False):
    assert not pretrained
    return FeatureBackbone(Toy(), spec)


def data(root, name):
    rows = []
    images = {}
    tasks = {"pathology": dict(classes=["benign", "malignant"], scope="breast", weight=1.0, loss="ce")}
    for j in range(12):
        split = "train" if j < 8 else "validation"
        sid = f"{name}-private-{j}"
        ids = []
        for k, view in enumerate(("CC", "MLO")):
            file = root / f"{sid}-{view}.png"
            if not file.exists():
                Image.fromarray(np.random.default_rng(j * 2 + k).integers(0, 255, (12, 8), dtype=np.uint8)).save(file)
            h = sha256_file(file)
            ids.append(file.name)
            images[file.name] = dict(
                image_id=file.name,
                dataset_id=name,
                patient_id=sid,
                study_id=sid,
                breast_id=sid,
                laterality="L",
                view_position=view,
                image_type="full",
                final_split=split,
                official_split="train",
                sha256=h,
                decoded_sha256=h,
                image_path=file.name,
            )
        rows.append(
            dict(
                sample_id=sid,
                patient_id=sid,
                study_id=sid,
                views=ids,
                eligible=True,
                split=split,
                official_split="train",
                tasks={"pathology": [dict(y=j % 2, mask=True)]},
            )
        )
    return dict(samples=rows, images=images, tasks=tasks, fingerprint=name)


class Fast(LocalSource):
    def __getitem__(self, item):
        i = item[0] if isinstance(item, tuple) else item
        return self.ready[i]


@pytest.fixture
def toy(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    from sanvia.stage2b import source, target

    monkeypatch.setattr(source, "build_backbone", tiny)
    monkeypatch.setattr(target, "build_model", lambda s, t, a, pretrained: MultiViewMultiTaskModel(tiny(s, pretrained), t, a))
    snapshot = smoke_inputs(tmp_path / "fixtures", ROOT, dict(clean_smoke=True, backbones=list(BACKBONES)))
    cfg = snapshot.config
    for spec in cfg["backbones"]:
        spec.update(input_size=8, feature_dim=3)
    spec = get_backbone_spec(cfg, BACKBONES[0])
    td = snapshot.data
    td.extras["verified_png_hashes"] = {
        path: sha256_file(path) for df in (td.train_df, td.val_df) for v in ("cc", "mlo") for path in df[v + "_image_path"]
    }
    pre = cfg["data"]["preprocessing"]
    records = {n: data(tmp_path, n) for n in NAMES}

    def dataset(n, split, fast=True):
        ds = (Fast if fast else LocalSource)(records[n], tmp_path, split, 8, pre, dict(enabled=False), None)
        if fast:
            ds.ready = [LocalSource.__getitem__(ds, j) for j in range(len(ds))]
        return ds

    train = {n: dataset(n, "train") for n in NAMES}
    val = {n: dataset(n, "validation") for n in NAMES}
    set_global_seed(42)
    init = verify_initialization(tiny(spec), dict(weights_identifier="synthetic"), tmp_path)

    def run(arm, group="main", mirror=None):
        return Run(
            tmp_path / group,
            dict(
                scope="synthetic",
                schema=protocol()["schema"],
                seed=42,
                backbone=spec.name,
                strategy=arm,
                code="fixture",
                weights_identifier="synthetic",
                imagenet=init,
            ),
            mirror,
        )

    return SimpleNamespace(
        root=tmp_path,
        records=records,
        snapshot=snapshot,
        spec=spec,
        run=run,
        train=train,
        val=val,
        dataset=dataset,
        device=torch.device("cpu"),
    )
