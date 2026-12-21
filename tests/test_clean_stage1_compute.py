"""Exercise optional FP32 execution without patient data or pretrained downloads."""

import importlib.util
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from filelock import FileLock

from sanvia.clean_stage1 import benchmark, training
from sanvia.stage2.synthetic import smoke_inputs
from sanvia.utils.io import load_json

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("compute", ROOT / "scripts/clean_stage1_compute.py")
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
NAME = "MobileNetV3-Large"
CPU = torch.device("cpu")


@pytest.mark.parametrize("mask", [[True] * 4, [True, False, True, False], [False] * 4])
def test_weighted_objective_and_gradients(mask):
    loss = c.MultiTaskLoss(torch.arange(1, 6), torch.arange(1, 5), {"density": 0.55})
    out = {t: torch.randn(4, k, requires_grad=True) for t, k in c.NUM_CLASSES.items()}
    batch = {t: torch.arange(4) for t in out}
    for t in out:
        batch[t + "_mask"] = torch.tensor(mask)
        batch[t][~batch[t + "_mask"]] = -1
    ref, parts = loss(out, batch)
    actual, items = c.objective(out, c.targets(batch, CPU), loss)
    assert torch.equal(ref, actual) and all(torch.equal(parts[t], items[t]) for t in out)
    for a, b in zip(torch.autograd.grad(ref, list(out.values())), torch.autograd.grad(actual, list(out.values())), strict=True):
        assert torch.equal(a, b)


def test_benchmark_parity_and_runtime_restore(tmp_path):
    snap = smoke_inputs(tmp_path, ROOT, {})
    snap.config["training"]["effective_batch_size"] = 8
    state = c.capture_rng_state()
    deterministic = torch.are_deterministic_algorithms_enabled()
    result = c.qualify(snap.config, NAME, True, CPU, tmp_path)
    assert result["parity"] and result["optimized"] == (result["ratio"] >= 1.05)
    assert random.getstate() == state["python"] and torch.equal(torch.get_rng_state(), state["torch"])
    np.testing.assert_array_equal(state["numpy"][1], np.random.get_state()[1])
    assert torch.are_deterministic_algorithms_enabled() == deterministic
    assert not list(tmp_path.glob("*.pt"))


@pytest.mark.parametrize("match,gain,expected", [(False, 2, False), (True, 1.02, False), (True, 1.1, True)])
def test_gate(monkeypatch, match, gain, expected):
    def trial(cls, *args):
        fast = cls is c.MeasuredTrainer
        return ("ok" if match or not fast else "mismatch", 1 if fast else gain)

    monkeypatch.setattr(c, "trial", trial)
    monkeypatch.setattr(c.gc, "collect", lambda: None)
    assert c.qualify({}, NAME, False, CPU, None)["optimized"] is expected


def test_reference_resume_and_fast_validation(tmp_path, monkeypatch):
    snap = smoke_inputs(tmp_path / "fixture", ROOT, {})
    snap.config["data"]["augmentation"]["enabled"] = True
    snap.config["training"]["effective_batch_size"] = 8
    snap.data.train_df.loc[0, "birads_valid"] = False
    snap.data.val_df.loc[0, "density_valid"] = False
    args = (snap.config, snap.data, NAME, 42, "synthetic")
    direct, folder = tmp_path / "direct", tmp_path / "resumed"
    training.train_one(*args, direct, tmp_path / "baseline", CPU, pretrained=False)

    class Interrupt(c.MeasuredTrainer):
        accelerated = False

        def _save_epoch(self, payload, improved):
            super()._save_epoch(payload, improved)
            assert self.timings[0]["checkpoint_s"] > 0
            raise InterruptedError

    monkeypatch.setattr(training, "RollingTrainer", Interrupt)
    with pytest.raises(InterruptedError):
        training.train_one(*args, folder, tmp_path / "before", CPU, pretrained=False)
    assert c.trainer.evaluate is c.evaluate
    monkeypatch.setattr(training, "RollingTrainer", c.MeasuredTrainer)
    training.train_one(*args, folder, tmp_path / "after", CPU, pretrained=False)
    assert c.trainer.evaluate is c.evaluate
    assert (direct / "predictions.csv").read_bytes() == (folder / "predictions.csv").read_bytes()
    frames = [pd.read_csv(p / "history.csv").drop(columns=["epoch_time_s"]) for p in (direct, folder)]
    pd.testing.assert_frame_equal(*frames, check_exact=True)
    a, b = [torch.load(tmp_path / path / "best.pt", weights_only=True)["model_state_dict"] for path in ("after", "baseline")]
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_compute_consent_and_patch_scope(tmp_path, monkeypatch):
    b = SimpleNamespace(
        checked=True,
        record={"commit": c.PIN},
        cfg={"training": {"amp": False}},
        lock=FileLock(tmp_path / "lock"),
        verify=lambda: None,
        pending=lambda: [(NAME, 42)],
        plan=[(NAME, 42)],
        key="fixture",
        local=tmp_path,
        root=tmp_path,
        data=SimpleNamespace(age_enabled=False),
    )

    def run(current, answer, limit):
        benchmark.train_one(b.cfg, b.data, NAME, 42, b.key, None, None, torch.device("cuda"), pretrained=True)

    run.fast_cache = SimpleNamespace(td=b.data)
    baseline = training.RollingTrainer

    def stop(*args, **kwargs):
        assert training.RollingTrainer is not baseline and training.RollingTrainer.accelerated
        raise InterruptedError

    monkeypatch.setattr(benchmark, "train_one", stop)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *_: "mock")
    monkeypatch.setattr(c, "qualify", lambda *args: dict(optimized=True))
    wrapped = c.prepare(b, run)
    with pytest.raises(ValueError, match="Explicit"):
        wrapped(b, "", 1)
    assert not (b.root / "input_timing").exists()
    with pytest.raises(InterruptedError):
        wrapped(b, "TRAIN CLEAN STAGE 1", 1)
    assert benchmark.train_one is stop and training.RollingTrainer is baseline
    assert load_json(next((b.root / "input_timing").glob("*.json")))["benchmark"]["optimized"]
