"""Exercise the recovery notebook without any patient data, GPU, network, or ImageNet downloads."""

import shutil
from pathlib import Path
from types import SimpleNamespace

import nbformat
import pytest
from filelock import FileLock

from sanvia.clean_stage1 import benchmark as bm
from sanvia.utils.io import load_json, save_json, sha256_file

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/Sanvia_Stage1_Local_Resume.ipynb"
START = "TRAIN CLEAN STAGE 1"


def result(b, job):
    name, seed = job
    folder = b.root / name / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    init = {"weights": "test_fixture", "tensor_sha256": "fixture"}
    for parent in (folder, folder.parent):
        save_json(init, parent / "imagenet_initialization.json")
    save_json(
        dict(
            protocol=b.key,
            backbone=name,
            seed=seed,
            best_score=0.5,
            official_test_used=False,
            identity=dict(initialization=init, split_id="dev", dataset_manifest_hash="reviewed"),
        ),
        folder / "metrics.json",
    )
    for file in ("predictions.csv", "history.csv"):
        (folder / file).write_text("test\n")
    files = {
        file: sha256_file(folder / file)
        for file in ("predictions.csv", "history.csv", "metrics.json", "imagenet_initialization.json")
    }
    save_json(dict(protocol=b.key, files=files), folder / "complete.json")


@pytest.fixture
def recovery(tmp_path):
    book = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(book)
    cells = [c for c in book.cells if c.cell_type == "code"]
    assert all(not c.outputs for c in cells)
    assert "bd307cc3d78e457409f27f4d735b87ba70022529" in cells[0].source
    for c in cells:
        compile(c.source, str(NOTEBOOK), "exec")
    b = bm.CleanBenchmark.__new__(bm.CleanBenchmark)
    b.key = "fixture"
    b.root = tmp_path / "drive"
    b.local = tmp_path / "local"
    b.local.mkdir()
    b.lock = FileLock(b.root / ".writer.lock", timeout=0)
    b.plan = [("ResNet50", 42), ("DenseNet121", 42), ("ResNet50", 123)]
    b.checked = True
    b.cfg = {}
    b.data = SimpleNamespace(split_id="dev", dataset_manifest_hash="reviewed")
    b.verify = lambda: None
    save_json(dict(key=b.key), b.root / "protocol.json")
    result(b, b.plan[0])
    ns = dict(bench=b)
    exec(cells[3].source, ns)
    return b, ns, cells[4].source


def test_low_drive_verified_handoff_and_next_runtime(recovery, monkeypatch):
    b, ns, _ = recovery
    calls = []

    def train(cfg, td, name, seed, key, folder, local, *args, **kwargs):
        assert folder.is_relative_to(b.local / "report_mirror") and local.is_relative_to(b.local)
        calls.append((name, seed))
        result(SimpleNamespace(key=key, root=folder.parents[1]), (name, seed))
        (folder / "epoch-0.pt").write_bytes(b"synthetic checkpoint")
        (folder / "best.pt").write_bytes(b"local only")

    monkeypatch.setattr(bm, "train_one", train)
    monkeypatch.setattr(bm.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(bm.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(bm, "summarize", lambda *args: None)
    monkeypatch.setattr(shutil, "disk_usage", lambda p: SimpleNamespace(free=140 * 2**20 if p == b.root else 10 * 2**30))
    initial = sha256_file(b.root / "ResNet50/42/complete.json")
    ns["run_local"](b, START, 1)
    assert calls == b.plan[1:2] and b.pending() == b.plan[2:]
    assert not list(b.root.rglob("*.pt"))
    assert sha256_file(b.root / "ResNet50/42/complete.json") == initial
    b.local = b.local.parent / "another_runtime"
    ns["run_local"](b, START, 0)
    assert calls == b.plan[1:] and not b.pending()
    assert not list(b.root.rglob("*.pt"))


def test_resume_failed_transfer_commit_marker_last(recovery, monkeypatch):
    b, ns, cell = recovery
    worker = ns["stage_reports"](b)
    result(worker, b.plan[1])
    transfer = ns["copy_verified"]

    def fail(src, dst):
        if dst.is_relative_to(b.root) and dst.name == "predictions.csv":
            raise OSError("simulated Drive interruption")
        transfer(src, dst)

    with monkeypatch.context() as m:
        m.setitem(ns, "copy_verified", fail)
        with pytest.raises(OSError, match="interruption"):
            ns["stage_reports"](b)
    assert b.pending() == b.plan[1:]
    exec(cell.replace("SYNC_ONLY=False", "SYNC_ONLY=True"), ns)
    assert b.pending() == b.plan[2:]
    (b.root / "DenseNet121/42/history.csv").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        ns["stage_reports"](b)


def test_recovery_refuses_wrong_state(recovery, monkeypatch):
    b, ns, cell = recovery
    ns["input"] = lambda _: ""
    exec(cell, ns)
    assert not (b.local / "report_mirror").exists()
    with pytest.raises(ValueError, match="confirm"):
        ns["run_local"](b, "", 1)
    monkeypatch.setattr(shutil, "disk_usage", lambda p: SimpleNamespace(free=1))
    with pytest.raises(ValueError, match="report space"):
        ns["run_local"](b, START, 1)
    stale = b.root / "DenseNet121/42/resume.json"
    save_json({}, stale)
    with pytest.raises(ValueError, match="checkpoint state"):
        ns["stage_reports"](b)
    assert stale.exists()
