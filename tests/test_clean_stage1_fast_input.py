"""Local cache equivalence tests. No clinical images, network calls or GPU required."""

import importlib.util
import os
import random
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from filelock import FileLock

from sanvia.clean_stage1 import training
from sanvia.clean_stage1.protocol import cache_images
from sanvia.models.backbone_factory import get_backbone_spec
from sanvia.stage2.synthetic import smoke_inputs
from sanvia.utils.io import sha256_file

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fast_inputs", ROOT / "scripts/clean_stage1_fast_input.py")
fast = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fast)
NAME = "MobileNetV3-Large"


@pytest.fixture
def setup(tmp_path):
    snap = smoke_inputs(tmp_path / "native", ROOT, {})
    snap.config["data"]["augmentation"]["enabled"] = True
    snap.data.extras["verified_png_hashes"] = {str(p): sha256_file(p) for p in (tmp_path / "native").glob("target-*.png")}
    local = tmp_path / "local"
    return SimpleNamespace(
        cfg=snap.config,
        data=cache_images(snap.data, local / "png"),
        local=local,
        root=tmp_path / "reports",
        checked=True,
        lock=FileLock(tmp_path / "test.lock"),
        pending=lambda: [(NAME, 42)],
        verify=lambda: None,
        target=SimpleNamespace(snapshot=snap),
        key="fixture",
        record={"commit": fast.PIN},
    )


@pytest.mark.parametrize("ram", [False, True])
def test_exact_inputs_and_integrity(setup, ram):
    b = setup
    cache = fast.BoxCache(b.data, b.cfg, 64, b.local, ram=ram)
    cache.build(2)
    initial = torch.get_rng_state(), random.getstate()
    fast.compare(cache, get_backbone_spec(b.cfg, NAME), b.cfg)
    assert torch.equal(initial[0], torch.get_rng_state()) and initial[1] == random.getstate()
    path = Path(next(iter(cache.index)))
    buf = path.read_bytes()
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="PNG changed"):
        cache.read(path)
    path.write_bytes(buf)
    offset = cache.index[str(path)][0]
    if ram:
        cache.buffers[offset // cache.stride] = b"damaged"
    else:
        os.pwrite(cache.file.fileno(), b"damaged", offset)
    with pytest.raises(ValueError, match="tensor changed"):
        cache.read(path)
    cache.close()
    b.data.val_df["official_split"] = "test"
    with pytest.raises(ValueError, match="Non-development"):
        fast.BoxCache(b.data, b.cfg, 64, b.local, ram=ram)


@pytest.mark.parametrize("free", [0, 30 * 2**30])
def test_scoped_cache_auto_storage_and_confirmation(setup, monkeypatch, free):
    b = setup
    monkeypatch.setattr(fast, "available_ram", lambda: free)
    monkeypatch.setattr(fast, "compare", lambda *args: dict(original_seconds=2.0, cached_seconds=1.0))

    def run(bench, answer, limit):
        assert training.make_dataloaders is not fast.make_dataloaders
        with b.lock:
            raise InterruptedError()

    wrapped = fast.prepare(b, run)
    assert (wrapped.fast_cache.file is None) == bool(free)
    with pytest.raises(ValueError, match="Explicit"):
        wrapped(b, "", 1)
    assert not b.root.exists()
    with pytest.raises(InterruptedError):
        wrapped(b, "TRAIN CLEAN STAGE 1", 1)
    assert training.make_dataloaders is fast.make_dataloaders
    assert len(list((b.root / "input_timing").glob("*.json"))) == 1
    wrapped.fast_cache.close()


def test_interrupt_before_cache_resume_after_cache(setup, monkeypatch):
    b = setup
    folder = b.local / "report_mirror" / NAME / "42"
    args = (b.cfg, b.data, NAME, 42, b.key)
    original = training.RollingTrainer._save_epoch

    def stop(self, payload, improved):
        original(self, payload, improved)
        raise InterruptedError()

    with monkeypatch.context() as m:
        m.setattr(training.RollingTrainer, "_save_epoch", stop)
        with pytest.raises(InterruptedError):
            training.train_one(*args, folder, b.local / "before", torch.device("cpu"), pretrained=False)
    assert fast.resume_epoch(b, NAME, 42) == 1
    cache = fast.BoxCache(b.data, b.cfg, 64, b.local, ram=True)
    cache.build(2)
    with cache.active():
        training.train_one(*args, folder, b.local / "after", torch.device("cpu"), pretrained=False)
    direct = b.local / "reference" / NAME / "42"
    training.train_one(*args, direct, b.local / "normal", torch.device("cpu"), pretrained=False)
    assert (folder / "predictions.csv").read_bytes() == (direct / "predictions.csv").read_bytes()
    a, b = [torch.load(b.local / name / "best.pt", weights_only=True)["model_state_dict"] for name in ("after", "normal")]
    assert a.keys() == b.keys() and all(torch.equal(a[key], b[key]) for key in a)
    cache.close()
