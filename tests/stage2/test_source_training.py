from collections import Counter
from pathlib import Path

import pytest
import torch
import yaml
from torch import nn
from torch.utils.data import Dataset

from sanvia.stage2.source_model import SourceModel, masked_loss
from sanvia.stage2.source_training import plan_sources, run_stage
from sanvia.training.checkpointing import load_checkpoint
from sanvia.utils.seed import set_global_seed

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = {
    **yaml.safe_load((ROOT / "configs/stage2/default.yaml").read_text())["source_training"],
    "warmup_updates": 1,
    "train_updates": 2,
    "batch_size": 2,
    "accumulation": 2,
    "eval_every": 2,
}
TASKS = {"p": {"scope": "breast", "classes": ["a", "b"], "loss": "ce", "weight": 1.0}}


class Backbone(nn.Sequential):
    feature_dim = 3

    def __init__(self):
        super().__init__(nn.Conv2d(3, 3, 1), nn.BatchNorm2d(3), nn.AdaptiveAvgPool2d(1), nn.Flatten())


class Samples(Dataset):
    tasks = TASKS

    def __len__(self):
        return 5

    def __getitem__(self, i):
        if isinstance(i, tuple):
            i = i[0]
        return dict(
            images=torch.full((2, 3, 4, 4), float(i)),
            view_mask=torch.tensor([True, i % 2 == 0]),
            p=i % 2,
            p_mask=True,
            sample_id=str(i),
        )


@pytest.mark.parametrize("strategy", ["sequential", "multi-dataset"])
def test_update_boundary_resume(tmp_path, strategy):
    identity = {"seed": 7}
    ds = {s: Samples() for s in ("A", "B")}
    stages = plan_sources(list(ds), SETTINGS, strategy, 7)
    assert Counter(s for _, steps, _ in stages for s, _, _ in steps) == {"A": 3, "B": 3}

    def train(path, resume, stop=None):
        set_global_seed(7)
        model = SourceModel(Backbone(), {s: TASKS for s in ds})
        for stage in stages:
            run_stage(
                model,
                ds,
                ds,
                {s: {} for s in ds},
                SETTINGS,
                torch.device("cpu"),
                stage,
                identity,
                path,
                resume,
                {},
                interrupt_after=stop,
            )
        return model

    ref = train(tmp_path / "ref", False)
    folder = tmp_path / "resumed"
    with pytest.raises(InterruptedError):
        train(folder, False, (stages[0][0], 1))
    restored = train(folder, True)
    for k, v in ref.state_dict().items():
        assert torch.equal(v, restored.state_dict()[k]), k
    last = load_checkpoint(folder / stages[-1][0] / "last_checkpoint.pt")
    assert last["accumulation_pending"] == 0
    with pytest.raises(ValueError, match="resume"):
        train(folder, False)


def test_freezing_masking_and_invalid_batches():
    model = SourceModel(Backbone(), {"A": TASKS, "B": TASKS})
    x = torch.rand(2, 2, 3, 4, 4)
    mask = torch.tensor([[True, True], [True, False]])
    model.set_phase(True)
    before = model.backbone[1].running_mean.clone()
    logits = model(x, mask, "A")
    x[~mask] = 1000
    assert torch.equal(logits["p"], model(x, mask, "A")["p"])
    assert torch.equal(before, model.backbone[1].running_mean)
    with pytest.raises(ValueError, match="valid image"):
        model(x, mask & False, "A")
    b = dict(p=torch.tensor([1, 0]), p_mask=torch.tensor([True, False]))
    loss, _ = masked_loss(logits, b, TASKS, {})
    loss.backward()
    assert all(p.grad is None for p in model.heads["B"].parameters())
    b["p_mask"][:] = False
    assert masked_loss(logits, b, TASKS, {}) == (None, {})
    pred = torch.tensor([[1.0, -3.0]], requires_grad=True)
    b = dict(f=torch.ones_like(pred), f_mask=torch.tensor([[True, False]]))
    loss, _ = masked_loss({"f": pred}, b, {"f": {"loss": "bce", "weight": 1}}, {})
    loss.backward()
    assert pred.grad[0, 1] == 0 and pred.grad[0, 0] < 0


def test_accumulated_weighted_gradients_equal_one_effective_batch():
    from sanvia.stage2.source_model import label_mass

    x = torch.randn(5, 2, requires_grad=True)
    y = torch.tensor([0, 1, 0, -1, 1])
    w = {"p": torch.tensor([2.0, 0.3])}
    full = {"p": y, "p_mask": y >= 0}
    expected, _ = masked_loss({"p": x}, full, TASKS, w)
    expected.backward()
    ref = x.grad.clone()
    x.grad = None
    blocks = [{k: v[start:end] for k, v in full.items()} for start, end in [(0, 2), (2, 5)]]
    denominator = label_mass(blocks, TASKS, w)
    for b, z in zip(blocks, [x[:2], x[2:]]):
        partial, _ = masked_loss({"p": z}, b, TASKS, w, denominator)
        partial.backward()
    torch.testing.assert_close(x.grad, ref)


@pytest.mark.parametrize("strategy", ["sequential", "multi-dataset"])
def test_replay_unsaved_updates_is_exact(tmp_path, strategy):
    cfg = dict(SETTINGS, warmup_updates=1, train_updates=17, eval_every=9, checkpoint_every=8)
    datasets = {"A": Samples(), "B": Samples()}
    stage = plan_sources(list(datasets), cfg, strategy, 42)[0]

    def execute(path, interval, stop=None):
        set_global_seed(42)
        model = SourceModel(Backbone(), {k: TASKS for k in datasets})
        history, _ = run_stage(
            model,
            datasets,
            datasets,
            {s: {} for s in datasets},
            dict(cfg, checkpoint_every=interval),
            torch.device("cpu"),
            stage,
            dict(seed=42),
            path,
            True,
            {},
            interrupt_after=stop,
        )
        final = load_checkpoint(path / stage[0] / "last_checkpoint.pt")
        return model.state_dict(), final["model"], [(r["loss"], r["sample_ids"]) for r in history]

    before = execute(tmp_path / "every", 1)
    with pytest.raises(InterruptedError):
        execute(tmp_path / "sparse", 8, (stage[0], 15))
    after = execute(tmp_path / "sparse", 8)
    for a, b in zip(before[:2], after[:2]):
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert before[-1] == after[-1]


@pytest.mark.parametrize("arm", ["sequential", "multi-dataset"])
def test_approved_source_schedule(arm):
    from sanvia.stage2.pipeline import configuration
    from sanvia.stage2.runtime import boundaries

    cfg = configuration(ROOT, {"mode": "full"})
    settings = cfg["source_training"]
    names = cfg["enabled_sources"]
    assert names == ["CBIS-DDSM", "CMMD", "INbreast"]
    stages = plan_sources(names, settings, arm, 42)
    assert [len(seq) for _, seq, _ in stages] == ([104, 80, 32] if arm == "sequential" else [216])
    steps = [step for _, seq, _ in stages for step in seq]
    assert Counter(x for x, f, _ in steps if f) == dict.fromkeys(names, 8)
    assert Counter(x for x, f, _ in steps if not f) == dict(zip(names, [96, 72, 24]))
    assert len(steps) * settings["batch_size"] * settings["accumulation"] == 3456
    assert sum(len(boundaries(seq, settings)) for _, seq, _ in stages) == 27
    assert sum((len(seq) + 15) // 16 for _, seq, _ in stages) == 14
    assert all(not seq[-1][1] for _, seq, _ in stages)
    pilot = configuration(ROOT, {"mode": "pilot"})["source_training"]
    assert sum(len(seq) for _, seq, _ in plan_sources(names, pilot, arm, 42)) == 9


@pytest.mark.parametrize(
    "change",
    [
        {"quotas": {"CMMD": 64}},
        {"train_updates": 64},
        {"warmup_updates": 7},
        {"batch_size": 4},
        {"transfer_checkpoint": "best"},
        {"amp": True},
    ],
)
def test_reject_wrong_full_protocol(change):
    from sanvia.stage2.pipeline import configuration

    with pytest.raises(ValueError, match="FULL requires|completed stage"):
        configuration(ROOT, dict(mode="full", source_training=change))


@pytest.mark.parametrize("arm", ["sequential", "multi-dataset"])
def test_frozen_best_cannot_replace_final_even_after_resume(tmp_path, monkeypatch, arm):
    from sanvia.stage2 import source_training
    from sanvia.utils.io import load_json, sha256_file

    set_global_seed(42)
    ds = {"A": Samples(), "B": Samples()}
    cfg = dict(SETTINGS, eval_every=1, checkpoint_every=1)
    stages = plan_sources(list(ds), cfg, arm, 42)
    model = SourceModel(Backbone(), {s: TASKS for s in ds})

    def score(model, datasets, names, settings, device):
        frozen = not next(model.backbone.parameters()).requires_grad
        return {s: {"score": 1.0 if frozen else 0.25} for s in names}

    monkeypatch.setattr(source_training, "source_scores", score)
    for stage in stages:
        name, steps, _ = stage
        path = tmp_path / name

        def go(stop=None, stage=stage):
            return run_stage(
                model,
                ds,
                ds,
                {s: {} for s in ds},
                cfg,
                torch.device("cpu"),
                stage,
                dict(seed=42),
                tmp_path,
                True,
                {},
                interrupt_after=stop,
            )

        with pytest.raises(InterruptedError):
            go((name, len(steps)))
        # Simulate losing the process after the final journal commit.
        with torch.no_grad():
            next(model.backbone.parameters()).zero_()
        history, metrics = go()
        assert len(history) == len(steps) and metrics[name if name != "joint" else "A"]["score"] == 0.25
        transfer = load_json(path / "transfer.json")
        assert transfer["step"] == len(steps) and transfer["selected_by"] == "stage_end"
        assert transfer["sha256"] == sha256_file(path / transfer["file"])
        assert load_json(path / "best.json")["step"] == 1
        best = load_checkpoint(path / "best-1.pt")
        final = load_checkpoint(path / transfer["file"])
        assert not final["frozen"] and final["final_validation"] == metrics
        assert all(torch.equal(t, final["model"][k]) for k, t in model.state_dict().items())
        assert any(not torch.equal(t, best["model"][k]) for k, t in model.named_parameters() if k.startswith("backbone."))
