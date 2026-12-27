import pytest
import torch

from sanvia.data.pipeline import make_dataloaders
from sanvia.stage2b.cache import DEFAULT
from sanvia.stage2b.config import ARMS
from sanvia.stage2b.source import fit_source
from sanvia.stage2b.target import fit_target


def source(t, run, interrupt=None):
    return fit_source(run, t.spec, t.train, t.val, t.device, DEFAULT, interrupt)


def target(t, run, path, interrupt=None):
    return fit_target(run, t.snapshot, t.spec, path, t.device, make_dataloaders, interrupt)


@pytest.mark.parametrize("arm", ARMS)
def test_recover_every_arm(toy, arm):
    ref = toy.run(arm)
    complete = source(toy, ref)
    run = toy.run(arm, "restart", toy.root / "mirror")
    for i in [5, 31, 216, 217, 296, 520]:
        with pytest.raises(InterruptedError):
            source(toy, run, i)
    path = source(toy, run)
    assert source(toy, run) == path
    a, b = [r.restore("source")["state"] for r in (ref, run)]
    assert a["schedule"] == b["schedule"] and a["scheduler"] == b["scheduler"]
    assert a["phases"] == b["phases"] and a["seen"] == b["seen"]
    assert a["sampling"] == b["sampling"]
    assert len(a["history"]) == 600 and [x["loss"] for x in a["history"]] == [x["loss"] for x in b["history"]]
    assert all(torch.equal(v, b["model"][k]) for k, v in a["model"].items())
    assert sum(x["samples"] for x in a["history"]) == 9600
    assert all("projection" not in k and "heads" not in k for k in torch.load(path, weights_only=True))
    if arm == "B3":
        assert a["queue"][0] == b["queue"][0] and torch.equal(a["queue"][1], b["queue"][1])
        assert len(a["queue"][0]) == 256 and any(x["feature_grad_norm"] > 0 for x in a["history"])
    original = target(toy, ref, complete)
    with pytest.raises(InterruptedError):
        target(toy, run, path, 1)
    recovered = target(toy, run, path)
    assert original["best_score"] == recovered["best_score"]
    va, vb = [r.restore("target")["state"] for r in (ref, run)]
    assert all(torch.equal(v, vb["model_state_dict"][k]) for k, v in va["model_state_dict"].items())
    assert va["scheduler_state_dict"] == vb["scheduler_state_dict"]


def test_matrix_to_public_report(toy):
    from sanvia.stage2b.config import NONE
    from sanvia.stage2b.evidence import Evidence
    from sanvia.stage2b.pipeline import analyze
    from sanvia.stage2b.reporting import publish
    from sanvia.utils.io import load_json, sha256_file

    a0 = toy.run("A0")
    ref = target(toy, a0, None)
    archive = toy.root / "archive"
    p = archive / toy.spec.name / "42" / "predictions.csv"
    p.parent.mkdir(parents=True)
    p.write_bytes((a0.root / "target/predictions.csv").read_bytes())
    ref.update(best_local_sha256="none", predictions_sha256=sha256_file(p))
    ev = Evidence(toy.snapshot, archive, {toy.spec.name: ref}, toy.records, toy.train, toy.val, "audit", "fixture", "synthetic")
    runs = {}
    for arm in ARMS:
        r = toy.run(arm)
        runs[arm] = r
        if arm == "B3":
            with pytest.raises(InterruptedError):
                source(toy, r, 50)
        target(toy, r, source(toy, r))
    report, frames = analyze(ev, toy.spec.name, runs, ARMS)
    assert report["decision"]["winner"] == NONE
    assert len(report["contrasts"]) == 8
    dest = toy.root / "public"
    publish(dest, report, frames, runs, ev)
    assert len(list(dest.glob("*.svg"))) >= 22
    assert all(b"synthetic-breast" not in p.read_bytes() and b"-private-" not in p.read_bytes() for p in dest.iterdir())
    assert load_json(dest / "research.json")["official_test_used"] is False
    p.write_text("altered")
    with pytest.raises(ValueError):
        ev.baseline(toy.spec.name)


@pytest.mark.parametrize("name", ["Swin-V2-T", "ResNet50"])
def test_confirmation_with_small_secondary_encoders(toy, name, monkeypatch):
    from torch import nn

    from sanvia.models.backbone_factory import FeatureBackbone, get_backbone_spec
    from sanvia.models.multitask_model import MultiViewMultiTaskModel
    from sanvia.stage2.export import verify_initialization
    from sanvia.stage2b import source as source_module
    from sanvia.stage2b import target as target_module
    from sanvia.stage2b.evidence import Evidence
    from sanvia.stage2b.pipeline import analyze, confirmation
    from sanvia.stage2b.recovery import Run
    from sanvia.utils.seed import set_global_seed

    class Secondary(nn.Module):
        def __init__(self):
            super().__init__()

            def stage(n):
                return nn.Sequential(*([nn.Identity() for _ in range(n - 1)] + [nn.Linear(3, 3)]))

            if name == "ResNet50":
                self.layer1, self.layer2, self.layer3, self.layer4 = map(stage, [3, 4, 6, 3])
            else:
                self.features = nn.Sequential(
                    nn.Identity(), stage(2), nn.Identity(), stage(2), nn.Identity(), stage(6), nn.Linear(3, 3), stage(2)
                )
                self.norm = nn.LayerNorm(3)

        def forward(self, x):
            z = x.mean((2, 3))
            return self.layer4(self.layer3(self.layer2(self.layer1(z)))) if name == "ResNet50" else self.norm(self.features(z))

    def build(spec, pretrained=False):
        assert not pretrained
        return FeatureBackbone(Secondary(), spec)

    monkeypatch.setattr(source_module, "build_backbone", build)
    monkeypatch.setattr(target_module, "build_model", lambda s, t, a, pretrained: MultiViewMultiTaskModel(build(s), t, a))
    spec = get_backbone_spec(toy.snapshot.config, name)
    toy.spec = spec
    set_global_seed(42)
    base = toy.root / name
    init = verify_initialization(build(spec), dict(weights_identifier="synthetic"), base)
    arms = dict(confirmation("B2"))[name]
    runs = {}
    for a in ("A0", *arms):
        r = Run(base, dict(toy.run(a).identity, backbone=name, imagenet=init))
        runs[a] = r
        target(toy, r, None if a == "A0" else source(toy, r))
    ev = Evidence(toy.snapshot, base, {}, toy.records, toy.train, toy.val, "audit", "fixture", "synthetic")
    report, _ = analyze(ev, name, runs, arms)
    assert list(report["contrasts"]) == ["B2-A0"]
    assert report["decision"]["winner"] in ("NO_ADAPTATION_WINNER", "B2")
