import pytest
import torch

from sanvia.stage3.backbones import Encoder
from sanvia.stage3.dataset import collate
from sanvia.stage3.engine import phase, predict
from sanvia.stage3.localization import localization, patches
from sanvia.stage3.losses import denominators, loss, ordinal
from sanvia.stage3.models import build_model

from .conftest import Tiny


@pytest.mark.parametrize("name,opts", [("P2", {}), ("P3", {}), ("H3", {}), ("P4", {"advanced": "H3", "local_advanced": True})])
def test_no_teacher(setup, name, opts):
    c, td, (_, ds) = setup(name, **opts)
    model = build_model(c, td, Tiny).eval()
    b = collate([ds[1], ds[2]])
    result = predict(model, b)
    assert result["density"].shape == (2, 4)
    ds.boxes = {}
    clean = predict(model, collate([ds[1], ds[2]]))
    assert torch.equal(result["birads"], clean["birads"])
    result["birads"].sum().backward()
    if c["local"]:
        assert result["heat"].shape == (2, 2, 4, 4)
        assert len(result["regions"]) == 4 and any(result["regions"])
        assert model.attention[-1].weight.grad.abs().sum() > 0
        assert model.patch[-1].weight.grad.abs().sum() > 0
    if c["cross"]:
        assert model.cross.attend.in_proj_weight.grad.abs().sum() > 0


def test_fallback(setup):
    c, td, (_, ds) = setup()
    refs = ds[1]["refs"]
    crops, owners, regions = patches(torch.ones(1, 2, 4, 4), refs, c, td.normalizer, ds.pre)
    assert crops is None and not owners
    assert localization([([], regions[0])])["pointing_game"] is None
    assert localization([([(1, 1, 4, 4)], [dict(point=(2, 2), box=(1, 1, 4, 4))])])["topk_recall"] == 1


def test_ordinal_mask(setup):
    logits = torch.tensor([[10.0, 0, 0, 0, 0]] * 3, requires_grad=True)
    x = ordinal(logits, torch.tensor([0, 1, 4]))
    assert x[0] < x[1] < x[2]
    c, td, (ds, _) = setup("P2")
    b = collate([ds[0]])
    for t in ("birads", "density"):
        b[t + "_mask"].fill_(False)
    weights = {t: torch.tensor(w).float() for t, w in td.class_weights.items()}
    out = predict(build_model(c, td, Tiny), b)
    _, parts = loss(out, b, weights, denominators([b], weights), c)
    assert parts["birads"] == parts["density"] == parts["localization"] == 0


def test_real_structure(setup):
    c, td, _ = setup("P0")
    m = build_model(c, td, lambda arm: Encoder(arm, False))
    assert not m.encoders[0].info["pretrained"]
    for e, n in [(1, 0), (3, 3), (6, 12)]:
        assert phase(m, c, e)["blocks"][0]["active"] == n
        assert not m.encoders[0].body[1].training
        if e == 1:
            assert not m.encoders[0].training
    with torch.no_grad():
        assert m(torch.randn(1, 2, 3, 64, 64))["birads"].shape == (1, 5)
