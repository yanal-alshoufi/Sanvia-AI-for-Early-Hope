import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from sanvia.clean_stage1.protocol import expand
from sanvia.models.backbone_factory import build_backbone, get_backbone_spec
from sanvia.stage2.source_model import SourceModel
from sanvia.stage2b import recovery
from sanvia.stage2b.benchmark import benchmark
from sanvia.stage2b.cache import Caches, fingerprint, source_jobs
from sanvia.stage2b.config import ARMS, AUTH, NAMES, ROOT, Options, protocol, schedule
from sanvia.stage2b.contrastive import Queue, pairs, projection
from sanvia.stage2b.recovery import Run
from sanvia.stage2b.source import optimize
from sanvia.stage2b.trainability import activate, inspect, inventory
from sanvia.utils.io import load_json, save_json


@pytest.mark.parametrize("arm", ARMS)
def test_budget(arm):
    cfg, plan = schedule(arm)
    assert len(plan) == 600 and sum(p["phase"] == "head" for p in plan) == 24
    names = [p["source"] for p in plan]
    assert Counter(names) == dict(zip(NAMES, [296, 224, 80]))
    assert names == (
        [NAMES[0]] * 296 + [NAMES[1]] * 224 + [NAMES[2]] * 80 if arm == "A1" else [p["source"] for p in schedule("A2")[1]]
    )
    if arm == "B2":
        assert [p["phase"] for p in plan] == ["head"] * 24 + ["last"] * 192 + ["tail"] * 384


@pytest.mark.parametrize(
    "options",
    [
        dict(mode="PILOT"),
        dict(mode="CHECK", training=True),
        dict(official_test=True),
        dict(backup=True),
        dict(arms=("B1",)),
        dict(backbone="ResNet50"),
        dict(repeat=".."),
        dict(arms=("A2", "A2")),
    ],
)
def test_reject(options):
    with pytest.raises(ValueError):
        Options(**options)


@pytest.mark.parametrize("mode", AUTH)
def test_approvals(mode):
    opt = Options(mode=mode, training=True, backup=True, reconstructed=mode == "REBUILD_A0")
    with pytest.raises(ValueError):
        opt.approve(lambda p: "START SANVIA FULL 42")
    with pytest.raises(ValueError):
        opt.approve(lambda p: "APPROVED PRIVATE BACKUP")
    answers = iter(["APPROVED PRIVATE BACKUP", "START SANVIA STAGE2B " + AUTH[mode] + " 42"])
    opt.approve(lambda p: next(answers))


@pytest.mark.parametrize(
    "name,blocks,counts",
    [
        ("ConvNeXt-Tiny", [18, 3, 6], [14290944, 19077888, 27820128]),
        ("Swin-V2-T", [12, 2, 5], [14204976, 20732628, 27582570]),
        ("ResNet50", [16, 3, 6], [14964736, 18316288, 23508032]),
    ],
)
def test_architecture(base_cfg, name, blocks, counts):
    cfg = expand(base_cfg)
    report = inspect(cfg, name)
    assert [report["encoder-" + k]["full_blocks"] for k in ("full", "last", "tail")] == blocks
    assert [report["encoder-" + k]["trainable"] for k in ("head", "last", "tail", "full")] == [0, *counts]
    assert report["target-4"]["trainable"] == 0 and report["target-7"]["trainable"] == counts[-1]
    assert report["target-6"]["partial_blocks"] == 1
    if name == "ResNet50":
        model = SourceModel(build_backbone(get_backbone_spec(cfg, name), False), {})
        activate(model, "last")
        assert not model.backbone.net.layer3[-1].bn1.training and model.backbone.net.layer4[0].bn1.training


def test_moments_and_new_gradients(toy):
    from sanvia.stage2b.source import build_backbone

    model = SourceModel(build_backbone(toy.spec), {})
    activate(model, "last")
    s, plan = schedule("B2")
    opt, sched = optimize(model, plan[24], s)
    fixed = model.backbone.net.features[2].weight
    new = model.backbone.net.features[6].weight
    last = model.backbone.net.features[7][-1].weight
    initial = fixed.detach().clone()
    for i in range(2):
        opt.zero_grad(set_to_none=True)
        model.backbone(torch.randn(4, 3, 8, 8))[:, 0].sum().backward()
        assert (new.grad is None) == (i == 0)
        opt.step()
        sched.step()
        activate(model, "tail")
    assert opt.state[last]["step"] == 2 and opt.state[new]["step"] == 1 and sched.last_epoch == 2
    assert fixed.grad is None and torch.equal(initial, fixed)


@pytest.mark.parametrize(
    "field,wrong",
    [
        ("patient_id", "other"),
        ("study_id", "other"),
        ("laterality", "R"),
        ("final_split", "validation"),
        ("official_split", "test"),
        ("view_position", "CC"),
        ("breast_id", "other"),
        ("dataset_id", "VinDr"),
    ],
)
def test_pair_exclusion(toy, field, wrong):
    ds = toy.train["CMMD"]
    assert len(pairs(ds)[0]) == 8
    with pytest.raises(ValueError):
        pairs(toy.val["CMMD"])
    ds.index[ds.rows[0]["views"][1]][field] = wrong
    assert len(pairs(ds)[0]) == 7


def test_queue_exclusions():
    q = Queue(3)
    a, b, c = [frozenset(x) for x in (("p1", "d"), ("p1", "e"), ("p2", "d"))]
    head = projection(5)
    x = torch.randn(3, 2, 5, requires_grad=True)
    loss, item, ns = q.loss(head, x, [a, b, c])
    assert ns == [1, 1] and not q.keys
    loss.backward()
    assert x.grad.norm() > 0
    q.commit([item, item])
    assert len(q.keys) == 3 and not q.z.requires_grad
    assert q.loss(head, x[:1], [a])[0] is None


def test_backup_interruption_and_corruption(tmp_path, monkeypatch):
    data = dict(schema=protocol()["schema"], budget=600, strategy="A2")
    private = tmp_path / "private"
    run = Run(tmp_path / "local", data, private)
    run.commit("source", 16, dict(value=1))
    with monkeypatch.context() as mp:

        def fail(*args):
            raise OSError("lost mount")

        mp.setattr(recovery, "copy_checked", fail)
        with pytest.raises(OSError):
            run.commit("source", 32, dict(value=2))
    assert run.record["durable"]["source"] == 16
    assert run.restore("source")["step"] == 32
    restart = Run(tmp_path / "new", data, private)
    assert restart.restore("source")["step"] == 32
    assert restart.restore("source", "previous")["step"] == 16
    path = restart.root / "source/state-32.pt"
    path.write_bytes(b"damage")
    assert restart.restore("source")["step"] == 32
    marker = restart.root / "source/journal.json"
    rec = load_json(marker)
    rec["identity"]["budget"] = 216
    save_json(rec, marker)
    with pytest.raises(ValueError):
        restart.restore("source")


@pytest.mark.parametrize("age_enabled", [False, True])
def test_cache(toy, monkeypatch, age_enabled):
    from sanvia.data.dataset import PairedAugmenter
    from sanvia.models.multitask_model import MultiViewMultiTaskModel
    from sanvia.stage2b import benchmark as bm
    from sanvia.stage2b.source import build_backbone

    monkeypatch.setattr(bm, "build_backbone", build_backbone)
    monkeypatch.setattr(bm, "build_model", lambda s, t, a, pretrained: MultiViewMultiTaskModel(build_backbone(s), t, a))
    train, val = [{n: toy.dataset(n, p, False) for n in NAMES} for p in ("train", "validation")]
    ds = train["CMMD"]
    ds.aug = PairedAugmenter(dict(toy.snapshot.config["data"]["augmentation"], p_noise=1.0))
    before = fingerprint(ds[(0, 42)])
    caches = Caches()
    args = (toy.snapshot, toy.spec, train, val, toy.root)
    caches.prepare(*args, dict(free=0, cache_bytes=100, reserve=1))
    assert caches.bank is None
    caches.prepare(*args, dict(free=1000, cache_bytes=100, reserve=1))
    assert fingerprint(ds[(0, 42)]) == before != fingerprint(ds[(0, 43)])
    with monkeypatch.context() as m:

        def fail(*x):
            raise AssertionError("Unexpected raw read")

        m.setattr(Path, "read_bytes", fail)
        assert fingerprint(ds[(0, 42)]) == before
    # CMMD supplies only images even when the VinDr classifier requires age.
    monkeypatch.setattr(toy.snapshot.data, "age_enabled", age_enabled)
    out = benchmark(toy.snapshot, toy.spec, ds, toy.device, toy.root)
    assert out["trials"][0]["images_s"] > 0 and out["loaders"][0]["compatible"]
    ds.rows[0]["official_split"] = "test"
    with pytest.raises(ValueError):
        source_jobs(train, val)
    caches.close()


def test_source_probe_excludes_padded_views(toy):
    from sanvia.stage2b.benchmark import qualify

    ds = toy.train["CMMD"]
    ds.ready[0]["view_mask"][1] = False
    ds.ready[0]["images"][1].fill_(float("nan"))

    def encoder(views):
        assert views.shape == (15, 3, 8, 8) and torch.isfinite(views).all()
        return views.mean((2, 3))

    rows, _ = qualify(ds, encoder, toy.device, batches=1)
    assert rows[0]["images_s"] * rows[0]["seconds"] == pytest.approx(15)


def test_default_notebook(monkeypatch):
    import sys

    import nbformat

    from sanvia.stage2b import pipeline

    book = nbformat.read(ROOT / "notebooks/Sanvia_Stage2B_Adaptation_Comparison.ipynb", as_version=4)
    nbformat.validate(book)
    monkeypatch.chdir(ROOT)
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.delitem(sys.modules, "google.colab", raising=False)

    def forbidden(*args):
        raise AssertionError("No real action allowed")

    monkeypatch.setattr(pipeline, "execute", forbidden)
    env = {}
    for cell in book.cells:
        if cell.cell_type == "code":
            exec(cell.source, env)
    assert env["options"] == Options()
    assert book.metadata.colab.private_outputs and env["result"] is None
