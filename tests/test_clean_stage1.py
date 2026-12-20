from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from sanvia.clean_stage1.benchmark import CleanBenchmark, read_completed
from sanvia.clean_stage1.protocol import NAMES, cache_images, expand
from sanvia.clean_stage1.selection import SEEDS, compare, shortlist
from sanvia.clean_stage1.training import RollingTrainer, clear_resume, train_one
from sanvia.models.backbone_factory import get_backbone_spec, weights_metadata
from sanvia.models.multitask_model import build_model
from sanvia.stage2.synthetic import smoke_inputs
from sanvia.utils.config import load_config
from sanvia.utils.io import sha256_file

ROOT = Path(__file__).resolve().parents[1]


def results(scores):
    return [
        dict(protocol="same", backbone=name, seed=seed, birads=score, density=score, gap=0.1)
        for name, score in zip(NAMES, scores)
        for seed in SEEDS
    ]


@pytest.mark.parametrize("scores,count", [([0.7] + [0.6] * 7, 1), ([0.7, 0.699, 0.68, 0.67999] + [0.6] * 4, 3), ([0.8] * 8, 8)])
def test_no_fixed_top_k(scores, count):
    r = shortlist(results(scores), NAMES)
    assert set(r["selected"]) == set(NAMES[:count])
    assert len(r["sensitivity"]["0.01"]) <= count <= len(r["sensitivity"]["0.03"])


def test_guards_apply_before_leader_and_allow_empty():
    rows = results([0.75] * 8)
    rows[0]["gap"] = 0.31
    for row in rows[3:6]:
        row.update(birads=0.6, density=0.96)
    selected = shortlist(rows, NAMES)
    assert set(selected["selected"]) == set(NAMES[2:])
    for row in rows:
        row["gap"] = 0.301
    assert shortlist(rows, NAMES)["status"] == "blocked_no_eligible_model"
    for bad in [
        rows[:-1],
        rows + [rows[0]],
        [dict(rows[0], protocol="other"), *rows[1:]],
        [dict(rows[0], density=np.nan), *rows[1:]],
    ]:
        with pytest.raises(ValueError):
            shortlist(bad, NAMES)


def test_paired_validation_including_masks_and_identical_predictions():
    val = pd.DataFrame(dict(study_id=np.arange(50) // 2, sample_id=np.arange(50)))
    pred = val.copy()
    for task, width in [("birads", 5), ("density", 4)]:
        valid = np.arange(50) != 2
        val[task + "_valid"] = pred[task + "_valid"] = valid
        val[task + "_encoded"] = pred[task + "_true"] = pred[task + "_pred"] = np.arange(50) % width
        pred.loc[2, task + "_pred"] = 1
    frames = {key: pred.copy() for key in product(NAMES, SEEDS)}
    rows = results([1.0] * 8)
    result = compare(rows, val, frames, NAMES)
    assert len(result["selected"]) == 8 and all(r["leader_minus_model_ci95"] == [0.0, 0.0] for r in result["ranking"])
    frames[NAMES[1], 42].loc[0, "study_id"] = 300
    with pytest.raises(ValueError, match="studies"):
        compare(rows, val, frames, NAMES)


def test_cache_rejects_test_before_read_and_verifies_input(tmp_path):
    file = tmp_path / "train.png"
    file.write_bytes(b"fake bytes")
    df = pd.DataFrame(
        [dict(study_id="a", final_split="train", official_split="training", cc_image_path=str(file), mlo_image_path=str(file))]
    )
    td = SimpleNamespace(
        train_df=df,
        val_df=df.assign(study_id="b", final_split="validation", official_split="test"),
        extras={"verified_png_hashes": {str(file): sha256_file(file)}},
    )
    with pytest.raises(ValueError, match="Non-development"):
        cache_images(td, tmp_path / "cache")
    assert not (tmp_path / "cache").exists()
    td.val_df = td.val_df.assign(official_split="training")
    other = tmp_path / "val.png"
    other.write_bytes(b"val")
    td.val_df = td.val_df.assign(cc_image_path=str(other), mlo_image_path=str(other))
    td.extras["verified_png_hashes"][str(other)] = sha256_file(other)
    cached = cache_images(td, tmp_path / "cache")
    assert cached.train_df.cc_image_path.iloc[0] != str(file)
    file.write_bytes(b"tamper")
    with pytest.raises(ValueError, match="changed"):
        cache_images(td, tmp_path / "cache")


def test_protocol_is_separate_and_opt_in():
    cfg = load_config(ROOT / "configs")
    clean = expand(cfg)
    assert len(cfg["backbones"]) == 6 and len(clean["backbones"]) == 8
    assert not clean["training"]["amp"] and clean["training"]["effective_batch_size"] == 16
    for name in NAMES:
        spec = get_backbone_spec(clean, name)
        assert spec.input_size == 384 and "IMAGENET1K" in weights_metadata(spec)["weights_identifier"]
    with pytest.raises(ValueError, match="Explicit"):
        CleanBenchmark.run(SimpleNamespace(checked=True), "PILOT")


@pytest.mark.parametrize("name", NAMES[-2:])
def test_new_backbones_dual_view_at_comparison_size(name):
    cfg = expand(load_config(ROOT / "configs"))
    model = build_model(get_backbone_spec(cfg, name), cfg["training"], False, pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 2, 3, 384, 384))
    assert out["birads"].shape == (1, 5) and out["density"].shape == (1, 4)


def test_cpu_interruption_restores_best_and_shuffle(tmp_path, monkeypatch):
    snap = smoke_inputs(tmp_path / "synth", ROOT, {})
    name = "MobileNetV3-Large"
    folder = tmp_path / "persistent" / "42"
    args = (snap.config, snap.data, name, 42, "test", folder)
    original = RollingTrainer._save_epoch

    def stop(self, payload, improved):
        original(self, payload, improved)
        raise InterruptedError()

    with monkeypatch.context() as m:
        m.setattr(RollingTrainer, "_save_epoch", stop)
        with pytest.raises(InterruptedError):
            train_one(*args, tmp_path / "old", torch.device("cpu"), pretrained=False)
    train_one(*args, tmp_path / "new", torch.device("cpu"), pretrained=False)
    restored = read_completed(folder, "test", name, 42)
    direct = tmp_path / "direct" / "42"
    train_one(*args[:-1], direct, tmp_path / "clean", torch.device("cpu"), pretrained=False)
    assert restored["epochs_run"] == 2
    assert (folder / "predictions.csv").read_bytes() == (direct / "predictions.csv").read_bytes()
    clear_resume(folder)
    assert not list(folder.glob("*.pt"))
    (folder / "predictions.csv").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        read_completed(folder, "test", name, 42)


def test_reuse_verified_cache_repairs_only_bad_or_missing_files(tmp_path, monkeypatch):
    train, val = tmp_path / "train.png", tmp_path / "val.png"
    train.write_bytes(b"train")
    val.write_bytes(b"validation")
    hashes = {str(f): sha256_file(f) for f in (train, val)}

    def frame(part, path):
        return pd.DataFrame(
            [dict(study_id=part, final_split=part, official_split="training", cc_image_path=path, mlo_image_path=path)]
        )

    td = SimpleNamespace(train_df=frame("train", train), val_df=frame("validation", val), extras={"verified_png_hashes": hashes})
    root = tmp_path / "cache"
    cached = cache_images(td, root)
    local = Path(cached.val_df.cc_image_path.iloc[0])
    reads = []
    read = Path.read_bytes

    def tracked(path):
        reads.append(path)
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", tracked)
    assert cache_images(td, root, reuse_verified=True).extras == cached.extras
    assert reads == []
    for damage in (local.unlink, lambda: local.write_bytes(b"corrupt")):
        damage()
        cache_images(td, root, reuse_verified=True)
        assert reads == [val] and sha256_file(local) == hashes[str(val)]
        reads.clear()
    local.write_bytes(b"corrupt")
    val.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        cache_images(td, root, reuse_verified=True)
    local.unlink()
    local.symlink_to(val)
    with pytest.raises(ValueError, match="Unsafe local"):
        cache_images(td, root, reuse_verified=True)
    td.val_df["official_split"] = "test"
    with pytest.raises(ValueError, match="Non-development"):
        cache_images(td, root, reuse_verified=True)


def test_notebook_rechecks_recreated_benchmark_before_confirmation():
    import nbformat

    book = nbformat.read(ROOT / "notebooks/Sanvia_Stage1_Clean_Expanded.ipynb", as_version=4)
    nbformat.validate(book)
    cells = [compile(c.source, "colab", "exec") for c in book.cells if c.cell_type == "code"]
    events = []

    class Session:
        checked = False
        key = "same"

        def pending(self):
            return [("model", 42)]

        def prepare(self, cache, reuse_verified):
            assert cache and reuse_verified
            events.append("prepare")
            self.checked = True

        def run(self, answer, limit):
            assert self.checked and answer == "TRAIN CLEAN STAGE 1" and limit is None
            events.append("run")

    ns = {"bench": Session(), "input": lambda _: events.append("prompt") or "TRAIN CLEAN STAGE 1"}
    with pytest.raises(RuntimeError, match="section 4"):
        exec(cells[4], ns)
    assert not events
    exec(cells[3], ns)
    ns["bench"] = Session()
    exec(cells[4], ns)
    assert events == ["prepare", "prepare", "prompt", "run"]
    events.clear()
    ns["input"] = lambda _: ""
    exec(cells[4], ns)
    assert not events
    ns["bench"].key = "changed"
    with pytest.raises(RuntimeError, match="section 4"):
        exec(cells[4], ns)
    assert not events
    with pytest.raises(ValueError, match="section 4"):
        CleanBenchmark.run(SimpleNamespace(checked=False), "TRAIN CLEAN STAGE 1")
