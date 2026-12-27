"""Exercise FP16 scaling without requiring a GPU or a medical dataset."""

import pytest
import torch
from torch import nn

from sanvia.data.pipeline import make_dataloaders
from sanvia.stage2b.cache import DEFAULT
from sanvia.stage2b.config import ARMS
from sanvia.stage2b.precision import make_scaler, update
from sanvia.stage2b.recovery import Run
from sanvia.stage2b.source import fit_source
from sanvia.stage2b.target import fit_target


def test_overflow_replays_the_same_window():
    model = nn.Sequential(nn.BatchNorm1d(4), nn.Dropout(), nn.Linear(4, 1))
    opt = torch.optim.AdamW(model.parameters())
    scaler = make_scaler(torch.device("cpu"), True)
    x = torch.randn(8, 4)
    seen = []

    def backward():
        y = model(x)
        seen.append(y.detach())
        scaler.scale(y.mean()).backward()
        if len(seen) == 1:
            model[-1].weight.grad.fill_(torch.inf)
        return len(seen)

    value, norm, retries = update(model, opt, scaler, 1.0, backward)
    assert value == 2 and retries == 1 and norm > 0
    assert torch.equal(*seen) and model[0].num_batches_tracked == 1
    assert scaler.get_scale() == 512 and all(s["step"] == 1 for s in opt.state.values())


def mixed(toy, arm, group):
    toy.snapshot.config["training"]["amp"] = True
    return Run(toy.root / group, dict(toy.run(arm).identity, precision="fp16", reconstructed=True))


@pytest.mark.parametrize("arm", ["A0", *ARMS])
def test_fp16_recovery(toy, arm):
    paths = []
    for restart in (False, True):
        run = mixed(toy, arm, f"amp-{restart}")
        path = None
        if arm != "A0":
            args = (run, toy.spec, toy.train, toy.val, toy.device, DEFAULT)
            if restart:
                with pytest.raises(InterruptedError):
                    fit_source(*args, interrupt=217)
            path = fit_source(*args)
            state = run.restore("source")["state"]
            assert len(state["history"]) == 600 and state["scaler"]["scale"] > 0
            if arm == "B3":
                assert state["queue"][1].dtype == torch.float32
        args = (run, toy.snapshot, toy.spec, path, toy.device, make_dataloaders)
        if restart:
            with pytest.raises(InterruptedError):
                fit_target(*args, interrupt=1)
        fit_target(*args)
        paths.append(run)
    for part in ["target"] if arm == "A0" else ["source", "target"]:
        a, b = [r.restore(part)["state"] for r in paths]
        key = "model" if part == "source" else "model_state_dict"
        assert all(torch.equal(v, b[key][k]) for k, v in a[key].items())
        for k in ("scaler", "scheduler", "sampling") if part == "source" else ("scaler_state_dict", "successful_updates"):
            assert a[k] == b[k]


def test_precision_groups_and_approvals():
    from sanvia.stage2b.config import Options, protocol
    from sanvia.stage2b.pipeline import group

    defaults = Options()
    assert defaults.precision == protocol()["precision"] == "fp16" and defaults.reconstructed
    assert defaults.mode == "CHECK" and not defaults.training and not defaults.official_test
    with pytest.raises(ValueError, match="fresh matched"):
        Options(precision="fp16", reconstructed=False)
    with pytest.raises(ValueError):
        Options(precision="bf16")
    for rebuilt in (True, False):
        older = Options(precision="fp32", reconstructed=rebuilt)
        assert group("screening", defaults, "ConvNeXt-Tiny") != group("screening", older, "ConvNeXt-Tiny")


def test_repeated_overflow_never_commits():
    model = nn.Linear(2, 1)
    opt = torch.optim.AdamW(model.parameters())
    scaler = make_scaler(torch.device("cpu"), True)
    saved = model.weight.detach().clone()

    def backward():
        scaler.scale(model(torch.ones((1, 2))).sum()).backward()
        model.weight.grad.fill_(torch.inf)

    with pytest.raises(FloatingPointError):
        update(model, opt, scaler, 1.0, backward)
    assert not opt.state and torch.equal(saved, model.weight)


def test_block_archived_control_in_amp(toy):
    from sanvia.stage2b.evidence import Evidence
    from sanvia.stage2b.pipeline import analyze

    toy.snapshot.config["training"]["amp"] = True
    ev = Evidence(toy.snapshot, toy.root, {}, toy.records, toy.train, toy.val, "audit", "fixture", "synthetic")
    with pytest.raises(ValueError, match="matched A0"):
        analyze(ev, toy.spec.name, {}, ARMS)
    with pytest.raises(ValueError, match="excludes FP32"):
        analyze(ev, toy.spec.name, {"A0": None}, ARMS, old={"Sequential216": None})


def test_matched_target_analysis(toy):
    from sanvia.stage2b.evidence import Evidence
    from sanvia.stage2b.pipeline import analyze

    ev = Evidence(toy.snapshot, toy.root, {}, toy.records, toy.train, toy.val, "audit", "fixture", "synthetic")
    runs = {}
    for arm in ("A0", "B3"):
        run = mixed(toy, arm, "paired")
        src = None if arm == "A0" else fit_source(run, toy.spec, toy.train, toy.val, toy.device, DEFAULT)
        fit_target(run, toy.snapshot, toy.spec, src, toy.device, make_dataloaders)
        runs[arm] = run
    report, _ = analyze(ev, toy.spec.name, runs, ARMS)
    assert report["precision"] == "fp16" and report["decision"]["winner"] == "INCOMPLETE"
    assert "B3-A0" in report["contrasts"]
    toy.snapshot.config["training"]["amp"] = False
    with pytest.raises(ValueError, match="Mixed precision"):
        analyze(ev, toy.spec.name, runs, ARMS)


def test_swin_padded_attention_is_finite_and_preserves_export_keys():
    from torchvision.models.swin_transformer import ShiftedWindowAttentionV2

    from sanvia.stage2b.precision import protect_attention

    layer = ShiftedWindowAttentionV2(16, [4, 4], [0, 0], 2)
    x = torch.randn(2, 3, 3, 16, requires_grad=True)
    keys = list(layer.state_dict())
    ref = layer(x).detach()
    protect_attention(layer, True)
    with torch.autocast("cpu", dtype=torch.float16):
        out = layer(x)
    assert out.dtype == torch.float32 and torch.equal(ref, out)
    out.square().mean().backward()
    assert list(layer.state_dict()) == keys
    assert all(torch.isfinite(p.grad).all() for p in layer.parameters())
