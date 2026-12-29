"""Schedule and aggregate-only comparison tests. All data and weights are synthetic."""

import pytest
import torch

from sanvia.stage3.analysis import compare, comparison, historical_p0_delta, records
from sanvia.stage3.backbones import Encoder
from sanvia.stage3.config import R1, R2, digest, plan
from sanvia.stage3.engine import optimizer, phase
from sanvia.stage3.models import build_model
from sanvia.stage3.training import fit
from sanvia.stage3.workflow import validate_mode
from sanvia.utils.seed import set_global_seed

from .conftest import Tiny


def test_r1_profile():
    base = plan("P0", physical=16, precision="fp16")
    trial = plan(R1, accepted="P1")
    assert trial == dict(base, name=R1, arm=R1)
    assert trial["encoder"] == "F0" and not trial["crop"] and not trial["local"]
    assert (trial["resolution"], trial["epochs"], trial["effective"]) == (384, 14, 16)
    assert digest(base) != digest(trial)
    validate_mode("BENCHMARK", [R1], 42, False, False, False, False, None)
    validate_mode("TRAIN", [R1], 42, True, False, False, False, None)
    with pytest.raises(ValueError):
        validate_mode("TRAIN", [R1], 42, False, False, False, False, None)


@pytest.mark.parametrize("name, rate", [(R1, 1e-5), (R2, 2e-5)])
def test_unfreeze_stem_and_all_blocks_at_six(setup, name, rate):
    c, td, _ = setup(name)
    model = build_model(c, td, lambda arm: Encoder(arm, pretrained=False))
    encoder = model.encoders[0]
    opt, _ = optimizer(model, c, 1)
    assert {id(p) for p in opt.param_groups[1]["params"]} == {id(p) for p in encoder.parameters()}
    assert [g["initial_lr"] for g in opt.param_groups] == [3e-4, rate]
    for epoch, active in [(1, 0), (2, 0), (3, 3), (5, 3), (6, 18), (14, 18)]:
        info = phase(model, c, epoch)
        assert info["blocks"][0]["active"] == active
        if epoch < 6:
            flags = [(m.training, p.requires_grad) for m in encoder.modules() for p in m.parameters(recurse=False)]
            assert info == phase(model, plan("P0"), epoch)
            assert flags == [(m.training, p.requires_grad) for m in encoder.modules() for p in m.parameters(recurse=False)]
        else:
            assert info["phase"] == 2 and info["frozen"] == 0
            assert all(m.training for m in encoder.modules())
            assert all(p.requires_grad for p in encoder.parameters())
    model(torch.randn(1, 2, 3, 64, 64))["birads"].sum().backward()
    assert encoder.body[0][0].weight.grad.abs().sum() > 0
    assert phase(model, plan("P0"), 6)["blocks"][0]["active"] == 12
    assert not encoder.body[0][0].weight.requires_grad and not encoder.body[0].training


@pytest.mark.parametrize(
    "control, candidate, pin",
    [
        ("P0", R1, "8995421a2a9e58202bb6f241187e25966c4145b6"),
        (R1, R2, "273dd37f1958649bcb1a96a8c1211c1a4ba6e680"),
    ],
)
def test_aggregate_reference_and_strict_matching(setup, tmp_path, control, candidate, pin):
    root, local = tmp_path / "aggregate", tmp_path / "local"
    for name in (control, candidate):
        c, td, ds = setup(name, physical=16, precision="fp16")
        c["epochs"] = 6
        prior = name == control
        identity = dict(
            config=c,
            protocol="old" if prior else "new",
            code="v1" if prior else "v2",
            commit=pin if prior else "new",
            gpu="cpu",
            precision="fp32",
            versions=[],
            initialization=["test"],
            split="fixed",
            manifest="mock",
            cache="shared",
            official_test_used=False,
        )
        folder = f"experiments/{name}/42/{digest(identity)}"
        set_global_seed(42)
        model = build_model(c, td, Tiny)
        assert fit(model, td, ds, c, torch.device("cpu"), identity, local / folder, root / folder, quiet=True) == "COMPLETED"
    assert not list(root.rglob("*.pt")) and not list(root.rglob("predictions.csv"))
    trial = records(root, tmp_path / "empty", "new")[candidate, 42]
    base = records(root, tmp_path / "empty", "old")[control, 42]
    assert trial["prediction"] is base["prediction"] is None
    desc = historical_p0_delta(root, trial)
    assert desc["delta"]["birads"] == trial["birads"] - base["birads"] and "decision" not in desc
    assert historical_p0_delta(root, dict(trial, identity=dict(trial["identity"], split="other")))["matches"] == 0
    with pytest.raises(ValueError, match="Unmatched code"):
        comparison(trial, base)
    matched = dict(base, identity=dict(base["identity"], code="v2"))
    assert "decision" in comparison(trial, matched)
    decisions = compare({(control, 42): matched, (candidate, 42): trial}, tmp_path / "stats")["decisions"]
    assert list(decisions) == [f"{candidate}-{control}-42"]
    if candidate == R2:
        assert desc["contrast"] == "P0-R2 minus P0-R1"
        for change in (dict(cosine_horizon=14), dict(encoder_lr=1e-5), dict(head_lr=1e-4)):
            with pytest.raises(ValueError, match="Unmatched P0-R2 settings"):
                comparison(dict(trial, config=dict(trial["config"], **change)), matched)
        with pytest.raises(ValueError, match="requires P0-R1"):
            comparison(trial, dict(matched, name="P0"))
    for field in ("cache", "initialization"):
        with pytest.raises(ValueError):
            comparison(trial, dict(matched, identity=dict(matched["identity"], **{field: "other"})))
    with pytest.raises(ValueError, match=f"Unmatched {candidate} settings"):
        comparison(trial, dict(matched, config=dict(base["config"], crop=True)))
    (base["path"] / "metrics.json").write_text("{}")
    with pytest.raises(ValueError, match="Modified aggregate"):
        historical_p0_delta(root, trial)


@pytest.mark.parametrize("experiment", [R1, R2])
def test_colab_revision_dispatch_only(monkeypatch, experiment):
    import sys
    from types import SimpleNamespace

    import nbformat

    from sanvia.stage3.config import ROOT

    monkeypatch.chdir(ROOT)
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.delitem(sys.modules, "google.colab", raising=False)
    nb = nbformat.read(ROOT / "notebooks/Sanvia_Stage3_Architecture.ipynb", as_version=4)
    cells = {c.id: c.source for c in nb.cells if c.cell_type == "code"}
    env, calls = {}, []
    exec(cells["sanvia3-02"], env)
    assert env["MODE"] == "CHECK" and env["EXPERIMENT"] == "P0" and env["EXPERIMENTS"] == []
    assert not any(env[k] for k in ("START_TRAINING", "ENABLE_PRIVATE_BACKUP", "APPROVE_PRIVATE_BACKUP", "COMPARE_P0_BATCHES"))
    env.update(MODE="TRAIN", EXPERIMENT=experiment, START_TRAINING=True)
    exec(cells["sanvia3-03"], env)
    env.update(
        DRIVE=ROOT,
        Workflow=lambda *_args, **_kw: SimpleNamespace(
            runs={}, check=lambda: None, td=None, protocol="mock", run=lambda c, **kw: calls.append((c, kw))
        ),
        space=lambda *_: 0,
    )
    for key, src in cells.items():
        if key not in ("sanvia3-02", "sanvia3-03", "sanvia3-05"):
            exec(src, env)
    assert len(calls) == 1
    c, kw = calls[0]
    assert c == plan(experiment) and kw["mode"] == "TRAIN" and kw["approval"]
    assert not kw["backup"] and not kw["backup_ok"] and not c["official_test_used"]


def test_r2_cosine_horizon_and_budget():
    base, trial = plan(R1), plan(R2, accepted="P1")
    assert trial == dict(base, name=R2, arm=R2, encoder_lr=2e-5, cosine_horizon=20)
    assert trial["epochs"] == 14 and trial["patience"] == 4
    assert digest(trial) != digest(base)
    with pytest.raises(ValueError, match="Fixed encoder LR"):
        plan(R2, encoder_lr=1e-5)

    def rates(c):
        m = torch.nn.Module()
        m.encoders = torch.nn.Linear(1, 1)
        m.head = torch.nn.Linear(1, 1)
        opt, sched = optimizer(m, c, 4)
        result = []
        for _ in range(4 * c["epochs"]):
            result.append([lr / g["initial_lr"] for lr, g in zip(sched.get_last_lr(), opt.param_groups, strict=True)])
            opt.step()
            sched.step()
        result.append([lr / g["initial_lr"] for lr, g in zip(sched.get_last_lr(), opt.param_groups, strict=True)])
        return torch.tensor(result)

    fast, slow = rates(base), rates(trial)
    torch.testing.assert_close(slow[:5], fast[:5])
    assert torch.all(slow[5:] > fast[5:]) and torch.all(slow[5:] < slow[4:-1])
    assert slow[-1].tolist() == pytest.approx([0.23426] * 2, abs=1e-5)
    assert fast[-1].tolist() == pytest.approx([0.01] * 2)


def test_r2_requires_explicit_training_and_matched_confirmation():
    validate_mode("TRAIN", [R2], 42, True, False, False, False, None)
    validate_mode("CONFIRM", [R1, R2], 123, True, False, False, True, R2)
    with pytest.raises(ValueError):
        validate_mode("TRAIN", [R2], 42, False, False, False, False, None)
    with pytest.raises(ValueError):
        validate_mode("CONFIRM", ["P0", R2], 123, True, False, False, True, R2)
