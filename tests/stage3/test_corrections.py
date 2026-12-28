import csv
import hashlib
from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from sanvia.stage3 import spatial, workflow
from sanvia.stage3.analysis import localization_comparison
from sanvia.stage3.config import digest, plan
from sanvia.stage3.conversion import longest, reconstruct
from sanvia.stage3.dataset import collate, key
from sanvia.stage3.engine import Engine
from sanvia.stage3.environment import check
from sanvia.stage3.geometry import prepare, transform
from sanvia.stage3.localization import stratified
from sanvia.stage3.losses import denominators, loss
from sanvia.stage3.models import build_model
from sanvia.stage3.quality import retention, sample
from sanvia.stage3.recovery_test import drill
from sanvia.stage3.reporting import attention_plot
from sanvia.utils.io import save_json, sha256_file

from .conftest import Tiny


def test_interface(monkeypatch):
    assert check()[-1] == "1.0.22"
    monkeypatch.delattr(torch.jit, "interface")
    with pytest.raises(RuntimeError, match="Restart"):
        check()


def test_conversion_geometry(data):
    a = np.zeros((170, 120), dtype=np.uint16)
    a[10:160, 15:105] = np.random.default_rng(42).integers(100, 300, (150, 90))
    bounds, png = reconstruct(a, "MONOCHROME2")
    assert bounds == [15, 10, 105, 160] and png.shape == (1520, 912)
    assert np.array_equal(reconstruct(500 - a, "MONOCHROME1")[1], png)
    assert longest([True, False, True]) is None
    mat = spatial.matrix(bounds)
    src = [24, 25, 60, 85]
    np.testing.assert_allclose(transform(src, mat), [91.2, 152, 456, 760])
    assert spatial.infer(src, transform(src, mat).tolist(), [120, 170]) == bounds
    td, _ = data
    image, m = prepare(png, "L", td.normalizer, td.extras["protocol"]["preprocessing"], plan("P0"))
    assert image.shape == (1, 384, 384)
    np.testing.assert_allclose(transform([0, 0, 912, 1520], np.array(m["matrix"])), [77, 0, 307, 384])


def source():
    r = dict(
        study_id="s",
        series_id="z",
        view_position="CC",
        laterality="L",
        finding_categories="Mass",
        xmin="15",
        ymin="15",
        xmax="35",
        ymax="35",
    )
    ref = dict(
        r,
        patient_id="s",
        image_id="a.png",
        split="training",
        view="CC",
        width="110",
        height="110",
        resized_xmin="91.2",
        resized_ymin="152",
        resized_xmax="273.6",
        resized_ymax="456",
    )
    return r, ref


def test_reference_and_join(tmp_path, monkeypatch):
    r, ref = source()
    f = tmp_path / "ref.csv"
    with f.open("w") as stream:
        w = csv.DictWriter(stream, fieldnames=ref)
        w.writeheader()
        w.writerows([ref, dict(ref, image_id="b.png"), dict(ref, split="test")])
    with pytest.raises(ValueError, match="checksum"):
        spatial.read_reference({"a"}, f)
    monkeypatch.setattr(spatial, "SHA", sha256_file(f))
    assert spatial.read_reference({"a"}, f) == {"a": [ref]}
    assert spatial.lesion(r, [ref, ref], (110, 110))["status"] == "ambiguous"
    for k in ("patient_id", "series_id", "view", "laterality", "width", "xmin"):
        assert spatial.lesion(r, [dict(ref, **{k: "999"})], (110, 110))["status"] == "unmatched"


def test_recovery_requires_complete_view():
    r, ref = source()
    wh = (110, 110)
    a = spatial.lesion(r, [ref], wh)
    assert a["status"] == "candidate_only"
    assert not spatial.resolve([a], wh)[0]
    evidence = dict(bounds=[5, 5, 105, 105])
    assert spatial.resolve([a], wh, evidence)[0]
    broken = spatial.lesion(dict(r, xmin="-1"), [ref], wh)
    assert not spatial.resolve([a, broken], wh, evidence)[0]
    assert a["status"] == "review_whole_image"
    outside = spatial.lesion(r, [dict(ref, resized_xmin="-9")], wh)
    assert not spatial.resolve([outside], wh)[0]
    assert spatial.resolve([outside], wh, evidence)[0]
    assert outside["corrected"][0] == pytest.approx(91.2)
    assert not spatial.resolve([outside], wh, dict(bounds=[20, 5, 105, 105]))[0]
    assert retention([[0, 0, 5, 5], [1, 2, 15, 15], [11, 12, 15, 15]], [10, 10, 25, 25]) == (1, 1)


def test_stratification_and_metrics():
    images = {
        str(i): dict(
            side="LR"[i % 2],
            view=("CC", "MLO")[i % 3 == 0],
            source_wh=[100 + i % 3, 80],
            split="train" if i < 42 else "validation",
            lesions=[dict(category="Mass", corrected=[10, 10, 30, 30], status="candidate_only" if i else "invalid_source")],
        )
        for i in range(60)
    }
    selected = sample(images, 1)
    assert len(set(selected)) == 32 and selected == sample(images) and "0" in selected and max(map(int, selected)) < 42
    m = stratified([([(10, 10, 30, 30)], [dict(box=(5, 5, 35, 35), point=(20, 21))], ["Mass"])])
    assert m["size/small"]["hit_lesions"] == m["category/Mass"]["covered_lesions"] == 1


@pytest.mark.parametrize("views", [0, 1, 2])
def test_partial_gradient(setup, views):
    c, td, (train, val) = setup()
    train.aug = None
    assert not val[1]["loc_valid"].any()
    b = collate([train[1], train[0]])
    b["loc_valid"][0, views:] = False
    weights = {t: torch.as_tensor(v).float() for t, v in td.class_weights.items()}
    out = dict(heat=torch.zeros_like(b["loc"], requires_grad=True), birads=torch.zeros(2, 5), density=torch.zeros(2, 4))
    den = denominators([b], weights)
    assert den["localization"] == max(1, views)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        total, parts = loss(out, b, weights, den, c)
    total.backward()
    assert torch.equal(out["heat"].grad.flatten(2).abs().sum(2) > 0, b["loc_valid"])
    assert parts["localization"] == pytest.approx(np.log(2) if views else 0)
    assert sum(
        loss({k: v[i : i + 1] for k, v in out.items()}, {k: v[i : i + 1] for k, v in b.items()}, weights, den, c)[0]
        for i in range(2)
    ).item() == pytest.approx(total.item())


def test_focal_and_missing(setup):
    c, td, (train, _) = setup("L2")
    td.val_df["birads_encoded"] = 4
    model = build_model(c, td, Tiny)
    e = Engine(model, c, td, torch.device("cpu"))
    assert e.cpu["birads"][2] > e.cpu["birads"][4]
    batch = collate([train[1], train[2]])
    for missing in [False, True]:
        if missing:
            batch["birads_mask"].fill_(False)
        _, total, parts = e.forward(batch, denominators([batch], e.cpu))
        assert torch.isfinite(total) and "birads" not in parts and (parts["focal"] == 0).item() == missing


@pytest.mark.parametrize("name", ["P0", "P1"])
def test_projection_independent(name, data, tmp_path, monkeypatch):
    td, _ = data
    td.extras["protocol"]["retained"] = {}
    monkeypatch.setattr(workflow, "reviewed", lambda drive: td)
    monkeypatch.setattr(workflow, "annotations", lambda td, mode, *args, **kw: ({}, dict(fingerprint=digest(mode))))
    drive = tmp_path / "drive"
    drive.mkdir()
    a, b = [workflow.Workflow(drive, tmp_path / "local", projection=m) for m in ("stretch", "mammo_clip_verified")]
    assert a.protocol == b.protocol and a.audit != b.audit
    assert key(td, plan(name), a.code) == key(td, plan(name), b.code)
    with pytest.raises(ValueError, match="Localization mismatch"):
        localization_comparison(dict(identity=dict(geometry="a")), dict(identity=dict(geometry="b")))


def test_spatial_gate(setup, tmp_path, monkeypatch):
    c, td, (train, val) = setup()
    w = workflow.Workflow.__new__(workflow.Workflow)
    w.td, w.output, w.protocol, w.boxes = td, tmp_path, "demo", train.boxes
    td.extras["spatial"] = {k: dict(split="train", lesions=[]) for k in train.boxes}
    w.audit = dict(fingerprint="first")
    report = dict(protocol=w.protocol, annotations=w.audit, geometry=dict(cache="fixed"))
    review = digest(report)
    save_json(report, tmp_path / "audits/demo/spatial" / (review + ".json"))
    monkeypatch.setattr(w, "stage", lambda c: (train.index, report["geometry"], []))
    w.approve_spatial = False
    with pytest.raises(ValueError):
        w.datasets(c, review)
    w.approve_spatial = True
    assert w.datasets(c, review)[0][0].boxes
    w.audit = dict(fingerprint="changed")
    with pytest.raises(ValueError):
        w.datasets(c, review)


def test_drill_and_cam(setup):
    assert drill()["status"] == "PASS"
    c, td, (_, val) = setup("P2_K3")
    assert c["topk"] == 3
    assert {k for k, v in plan("P2").items() if plan("P2_K3")[k] != v} == {"arm", "name", "topk"}
    fig = attention_plot(val, build_model(c, td, Tiny), torch.device("cpu"))
    assert "Grad-CAM" in fig.axes[2].get_title()
    plt.close(fig)


def test_primary_endpoint_and_correction():
    import pandas as pd

    from sanvia.stage3.evaluation import contrasts

    df = pd.DataFrame(dict(sample_id=np.arange(40), study_id=np.arange(40) // 2))
    for name, k in (("density", 4), ("birads", 5)):
        df[name + "_valid"] = True
        df[name + "_true"] = np.arange(40) % k
        df[name + "_pred"] = df[name + "_true"]
    b = df.copy()
    b["density_pred"] = 0
    c = df.copy()
    c["birads_pred"] = 0
    results = contrasts({"a-42": (df, b), "b-123": (df, c)})
    assert results["a-42"]["overall"]["delta"] > 0 and results["a-42"]["holm_birads_p"] == 1
    assert results["b-123"]["family"] == "confirmation" and results["b-123"]["holm_birads_p"] < 0.05
    assert results["b-123"]["recall3"]["ci95"] == [1, 1]


def test_cost_gate():
    from sanvia.stage3.profiling import recommend

    reports = [
        dict(end_to_end_s=500, units=units, profile=dict(hardware=dict(gpu=name)), match="same")
        for name, units in [("T4", 1), ("A100", 3)]
    ]
    assert recommend(reports)["gpu"] == "T4"
    reports[1]["match"] = "other"
    with pytest.raises(ValueError):
        recommend(reports)
