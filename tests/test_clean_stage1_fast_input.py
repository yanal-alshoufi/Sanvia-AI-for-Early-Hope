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


@pytest.mark.parametrize("prefetch", [False, True])
def test_interrupt_before_cache_resume_after_cache(setup, monkeypatch, prefetch):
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
    if prefetch:
        original_loaders = cache.loaders
        cache.loaders = lambda *args: tuple(ahead.Lookahead(loader, 2) for loader in original_loaders(*args))
    with cache.active():
        training.train_one(*args, folder, b.local / "after", torch.device("cpu"), pretrained=False)
    direct = b.local / "reference" / NAME / "42"
    training.train_one(*args, direct, b.local / "normal", torch.device("cpu"), pretrained=False)
    assert (folder / "predictions.csv").read_bytes() == (direct / "predictions.csv").read_bytes()
    a, b = [torch.load(b.local / name / "best.pt", weights_only=True)["model_state_dict"] for name in ("after", "normal")]
    assert a.keys() == b.keys() and all(torch.equal(a[key], b[key]) for key in a)
    cache.close()


module = importlib.util.spec_from_file_location("prefetch", ROOT / "scripts/clean_stage1_prefetch.py")
ahead = importlib.util.module_from_spec(module)
module.loader.exec_module(ahead)


@pytest.mark.parametrize("shared", [False, True])
def test_prefetch_exact_order_noise_and_checkpoint_rng(setup, shared):
    b = setup
    b.cfg["data"]["augmentation"].update(share_params_across_views=shared, p_noise=1.0, p_geometric=1.0, p_photometric=1.0)
    cache = fast.BoxCache(b.data, b.cfg, 64, b.local, ram=True)
    cache.build(2)
    spec = get_backbone_spec(b.cfg, NAME)
    start = fast.capture_rng_state()
    ahead.benchmark(cache, spec, b.cfg, (0, 2, 4))
    assert random.getstate() == start["python"] and torch.equal(torch.get_rng_state(), start["torch"])

    def replay(workers):
        fast.restore_rng_state(start)
        loader = cache.loaders(b.data, spec, b.cfg)[0]
        if workers:
            loader = ahead.Lookahead(loader, workers)
        out = []
        for _ in range(2):
            for batch in loader:
                out.append((batch["sample_id"], batch["images"], random.random(), torch.rand(3)))
            out.append((None, loader.generator.get_state(), random.random(), torch.get_rng_state()))
        return out

    serial, concurrent = replay(0), replay(2)
    for a, c in zip(serial, concurrent, strict=True):
        assert a[0] == c[0] and a[2] == c[2] and torch.equal(a[1], c[1]) and torch.equal(a[3], c[3])
    cache.close()


def test_prefetch_guard_and_cleanup(setup, monkeypatch):
    b = setup
    b.plan = b.pending()
    monkeypatch.setattr(fast, "compare", lambda *args: dict(original_seconds=2.0, cached_seconds=1.0))

    def interrupt(*args):
        train, _ = training.make_dataloaders(b.data, get_backbone_spec(b.cfg, NAME), b.cfg)
        assert isinstance(train, ahead.Lookahead)
        next(iter(train))
        raise InterruptedError()

    cached = fast.prepare(b, interrupt, prefer_ram=False)
    monkeypatch.setattr(ahead, "benchmark", lambda *args: (0, 1.0, {}))
    assert ahead.prepare(b, cached) is cached
    monkeypatch.setattr(ahead, "benchmark", lambda *args: (2, 1.5, {}))
    wrapped = ahead.prepare(b, cached)
    with pytest.raises(ValueError, match="confirmation"):
        wrapped(b, "", 1)
    with pytest.raises(InterruptedError):
        wrapped(b, "TRAIN CLEAN STAGE 1", 1)
    assert training.make_dataloaders is fast.make_dataloaders
    assert cached.fast_cache.loaders.__func__ is fast.BoxCache.loaders
    path = Path(b.data.val_df.iloc[-1].cc_image_path)
    path.write_bytes(b"bad")
    _, val = cached.fast_cache.loaders(b.data, get_backbone_spec(b.cfg, NAME), b.cfg)
    with pytest.raises(ValueError, match="PNG changed"):
        list(ahead.Lookahead(val, 2))
    cached.fast_cache.close()
