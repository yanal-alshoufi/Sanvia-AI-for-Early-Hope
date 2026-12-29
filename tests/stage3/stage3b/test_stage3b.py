from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from sanvia.data.preprocessing import IntensityNormalizer
from sanvia.stage3.backbones import Encoder
from sanvia.stage3.config import digest
from sanvia.stage3.engine import predict
from sanvia.stage3.geometry import points, target, transform
from sanvia.stage3.stage3b import audit
from sanvia.stage3.stage3b import cohort as co
from sanvia.stage3.stage3b import images as im
from sanvia.stage3.stage3b.dataset import BreastDataset, augment, loader, policy
from sanvia.stage3.stage3b.decision import compare, planner, records
from sanvia.stage3.stage3b.evaluation import correct, evaluate, historical, map_confusion, paired, posthoc, promote
from sanvia.stage3.stage3b.export import export
from sanvia.stage3.stage3b.objective import Objective, hierarchy, model_for, ordinal, probabilities, terms
from sanvia.stage3.stage3b.registry import comparable, dependencies, plan
from sanvia.stage3.stage3b.synthetic import Tiny, drill, fixture
from sanvia.stage3.stage3b.training import Trainer, benchmark, done, train, transition
from sanvia.stage3.stage3b.workflow import Workflow, authorize
from sanvia.utils.io import load_json, sha256_file

CPU = torch.device("cpu")


def sample(root, n="G1", **kwargs):
    c = dict(plan(n, workers=0, **kwargs), resolution=32)
    td, ds = fixture(root, c)
    td.normalizer = IntensityNormalizer()
    return c, td, ds


def test_labels_and_masks():
    f = pd.DataFrame(
        dict(
            birads_original=list("abcdefghi"),
            birads_encoded=[0, 1, 2, 3, 4, None, 1, 88, 1.5],
            birads_valid=[True] * 6 + [False, True, True],
            density_valid=True,
            density_encoded=1,
        )
    )
    g = co.encode(f)
    assert g.birads_3class.tolist() == [0, 0, 1, 2, 2, -1, -1, -1, -1]
    assert g.birads_5class.tolist() == [0, 1, 2, 3, 4, -1, -1, -1, -1]
    assert g[f.columns].equals(f)


def test_invalid_distribution_and_split(tmp_path):
    c, td, ds = sample(tmp_path)
    with pytest.raises(ValueError):
        co.distribution(td.train_df, "train")
    with pytest.raises(ValueError):
        co.fit(td.val_df, c)
    with pytest.raises(ValueError):
        co.batches(td.val_df, 42, 1)
    with pytest.raises(ValueError):
        BreastDataset(td, "official_test", {}, c, {}, ds[0].spec)
    td.train_df.loc[0, "official_split"] = "test"
    with pytest.raises(ValueError):
        BreastDataset(td, "train", {}, c, {}, ds[0].spec)
    with pytest.raises(ValueError):
        im.decode(dict(split="official_test"))


def test_sampler_full_protocol():
    y = np.repeat([0, 1, 2, -1], [5727, 298, 283, 8])
    f = pd.DataFrame(
        dict(final_split="train", birads_3class=y, study_id=np.arange(len(y)) // 2, density_4class=np.arange(len(y)) % 4)
    )
    all_epochs = co.simulate(f)
    assert len(all_epochs) == 84 and all(r["last"] == 12 and r["unique"] == 6316 and not r["repeats"] for r in all_epochs)
    assert all(r["no_minority"] == r["study_collisions"] == 0 for r in all_epochs[1::2])
    g5 = co.exposure(f, co.batches(f, 42, 1, "G5"))
    assert g5["repeats"] > 0 and set(g5["repeat_histogram"]) == {1}
    assert co.batches(f, 42, 1) == co.batches(f, 42, 1)


def test_workers_and_augmentation(tmp_path):
    c, td, (ds, val) = sample(tmp_path, physical=4)
    a, b = loader(ds, c, True), loader(ds, dict(c, workers=2), True)
    for epoch in (1, 2):
        a.batch_sampler.epoch = b.batch_sampler.epoch = epoch
        for x, y in zip(a, b, strict=True):
            assert x["sample_id"] == y["sample_id"] and torch.equal(x["images"], y["images"])
    assert torch.equal(val[(1, 0, 1)]["images"], val[(1, 3, 9)]["images"])
    assert not torch.equal(ds[(1, 0, 1)]["images"], ds[(1, 3, 9)]["images"])


def test_weighting():
    n = np.array([5727, 298, 283])
    np.testing.assert_allclose(co.weights(n), [0.7594, 3.3291, 3.4162], atol=0.0001)
    np.testing.assert_allclose(co.weights(n, "effective"), [0.7862, 3.0398, 3.1781], atol=0.0001)
    np.testing.assert_allclose(co.weights([30, 591, 4828, 862]), [8.958, 2.018, 0.706, 1.671], atol=0.001)
    assert np.isfinite(co.weights([0, 1, 10**10], "effective", 0.999999999)).all()
    with pytest.raises(ValueError):
        co.weights([0, 0])


def test_canonical_and_geometry(tmp_path):
    c, td, ds = sample(tmp_path)
    spec = dict(ds[0].spec, resolution=384)
    raw = np.zeros((1520, 912), "uint8")
    raw[240:420, 400:650] = 220
    x, m = im.canonical(raw, "R", spec)
    assert m["hw"] == [384, 230] and x[:, :, :77].sum() == 0 and x[:, :, 307:].sum() == 0
    for pre in ["PRE0", "PRE1", "PRE2", "PRE3", "PRE4"]:
        a, h = im.canonical(raw, "R", dict(spec, pre=pre, window=[2, 230]))
        assert a.isfinite().all()
        corners = np.array([[0, 0], [912, 1520]])
        np.testing.assert_allclose(points(points(corners, np.array(h["matrix"])), np.array(h["inverse"])), corners, atol=1e-6)
    aug = policy(c, None)
    aug.update(p_geometric=1, p_photometric=0)
    y, mat = augment(x, m, c, aug, 3, "sample", "cc", 0, True)
    box = [400, 240, 650, 420]
    mask, lost = target([box], mat, 384, 384)
    assert not lost and (y[0] > 0.5).sum() > 0 and not ((y[0] > 0.5) & (mask == 0)).any()
    assert im.backend_delta(raw, spec)["max_abs"] < 1e-3
    with pytest.raises(ValueError):
        im.canonical(raw * 0, "L", spec)


def test_cache_and_corruption(tmp_path):
    c, td, ds = sample(tmp_path)
    spec = dict(ds[0].spec, resolution=384, chunk=1)
    raw = np.arange(1520 * 912, dtype=np.uint8).reshape(1520, 912)
    file = tmp_path / "example.png"
    Image.fromarray(raw).save(file)
    job = dict(key="sample", path=file, sha=sha256_file(file), side="R", split="train", view="cc", y3=2, y5=4, density=1)
    assert im.fit_window([job, dict(job, path="no", split="validation")])[0] > 0
    remote = tmp_path / "remote"
    idx, s = im.stage([job], spec, tmp_path / "local", remote, True, True)
    assert s["rebuilt"] == 1
    m = idx["sample"]
    assert torch.equal(im.read(m, 384), im.canonical(raw, "R", spec)[0])
    p = Path(m["path"])
    p.write_bytes(b"damaged")
    assert im.stage([job], spec, tmp_path / "local", remote, quiet=True)[1]["restore_s"] > 0
    p.unlink()
    assert im.stage([job], spec, tmp_path / "local", quiet=True)[1]["rebuilt"] == 1
    assert im.stage([job], dict(spec, backend="different"), tmp_path / "local", quiet=True)[1]["cache"] != s["cache"]
    assert audit.panel([job], idx, spec, dict(c, resolution=384), {}, display=False)["inverse_error"] < 1e-5
    with pytest.raises(ValueError):
        im.decode(dict(job, sha="bad"))


@pytest.mark.parametrize("mode", ["G0", "G1", "G2", "G3", "G4", "G5", "T0", "T2", "T3", "T4", "S1", "S2", "S3", "H2", "H3", "X1"])
def test_model_objectives(tmp_path, mode):
    c, td, ds = sample(tmp_path, mode)
    m = model_for(c, td, Tiny)
    transition(m, c, 6)
    b = next(iter(loader(ds[0], c, True)))
    obj = Objective(td, c, CPU)
    out = predict(m, b)
    p = probabilities(out, c)
    assert p["y3"].shape == (16, 3) and p["density"].shape == (16, 4)
    assert ("y5" in p) == (mode in ["T0", "T3"])
    torch.testing.assert_close(p["y3"].sum(1), torch.ones(16))
    loss, _ = obj(out, b, obj.denominators([b]))
    loss.backward()
    assert all(x.grad is None or x.grad.isfinite().all() for x in m.parameters())
    if c["local"]:
        assert all("boxes" not in ref for pair in b["refs"] for ref in pair)
        assert out["regions"] and "heat" in out
        b["loc_valid"].zero_()
        assert obj(out, b, obj.denominators([b]))[1].get("loc", 0) == 0


@pytest.mark.parametrize("mode", ["G1", "G2", "G3", "G4", "T2", "T3", "T4"])
def test_exact_window(tmp_path, mode):
    c, td, ds = sample(tmp_path, mode)
    fn = Objective(td, c, CPU)
    k = {"T2": 2, "T3": 8}.get(mode, 3)
    y = torch.tensor([0, 1, 1, 2, 0, -1, 1])
    b = dict(y3=y, y5=y, density=y)
    z = dict(birads=torch.randn(7, k, requires_grad=True), density=torch.randn(7, 4, requires_grad=True))
    loss = fn(z, b, fn.denominators([b]))[0]
    a = torch.autograd.grad(loss, list(z.values()))
    for parts in [[slice(0, 4), slice(4, None)], [slice(0, 1), slice(1, 5), slice(5, None)]]:
        w = [{key: v[s] for key, v in b.items()} for s in parts]
        d = fn.denominators(w)
        reduced = sum(fn({key: v[s] for key, v in z.items()}, micro, d)[0] for s, micro in zip(parts, w, strict=True))
        torch.testing.assert_close(torch.autograd.grad(reduced, list(z.values())), a)
    if mode == "T2":
        assert torch.equal(a[0][y <= 0, 1], torch.zeros_like(a[0][y <= 0, 1]))
    if mode == "G4":
        ref = torch.nn.functional.cross_entropy(z["birads"] + fn.w["y3_prior"].log(), y, ignore_index=-1)
        torch.testing.assert_close(fn(z, b, fn.denominators([b]))[1]["birads3"], ref)
    for t in b:
        b[t] = torch.full_like(y, -1)
    zero = fn(z, b, fn.denominators([b]))[0]
    assert zero == 0 and all(not g.any() for g in torch.autograd.grad(zero, list(z.values())))


def test_focal_ordinal_and_soft():
    y = torch.tensor([0, 1])
    w = torch.tensor([2.0, 0.5])
    z = torch.tensor([[1.0, -1.0], [0.5, 0.5]], requires_grad=True)
    pt = z.softmax(1).diagonal()
    torch.testing.assert_close(terms(z, y, w, 2), (-w * (1 - pt) ** 2 * pt.log()).sum())
    with torch.autocast("cpu", dtype=torch.bfloat16):
        prob = hierarchy(z)
        torch.testing.assert_close(prob.sum(1), torch.ones(2))
        for k in [3, 5]:
            assert ordinal(torch.eye(k), torch.arange(k)).sum() == 0
            assert ordinal(torch.eye(k)[-1:], torch.tensor([0])).item() == 1


def test_posthoc_history_and_cluster():
    p = np.array([[0.25, 0.2, 0.35, 0.1, 0.1]] * 15)
    a, b = posthoc(p)
    assert a[0] == 1 and b[0].argmax() == 0
    assert map_confusion(np.eye(5))["macro_f1"] == 1
    f = pd.DataFrame(
        dict(
            sample_id=range(15),
            study_id=np.arange(15) // 2,
            y3=np.tile([0, 0, 1, 2, 2], 3),
            y5=np.arange(15) % 5,
            density=np.arange(15) % 4,
        )
    )
    for i in range(3):
        f[f"y3_{i}"] = b[:, i]
    f2 = f.copy()
    for i in range(5):
        f2[f"birads_prob_{i}"] = p[:, i]
    ref = f.assign(final_split="validation", official_split="training", birads_5class=f.y5, birads_3class=f.y3)
    assert historical(f2, ref)["A"]["confusion_matrix"][1, 1] == 3
    m = paired(f, f.sample(frac=1), 2000)
    assert m["studies"] == 8 and m["p"] == 1 and np.allclose(m["macro_f1"]["ci95"], 0)
    assert correct({"a": dict(p=0.01), "b": dict(p=0.08)})["a"] == 0.02
    bad = f.copy()
    bad.loc[0, "study_id"] = 999
    with pytest.raises(ValueError):
        paired(f, bad)


def test_drill():
    r = drill()
    assert r["status"] == "PASS" and "best_birads5" in r["slots"]


def test_fit_export_and_skip(tmp_path):
    c, td, ds = sample(tmp_path, "G3", epochs=2, benchmark_batches=1)
    spec = ds[0].spec
    ident = dict(config=c, spec=spec, official_test_used=False, protocol="test")
    m = model_for(c, td, Tiny)
    r = benchmark(m, td, ds, c, CPU)
    assert r["train_samples_s"] > 0 and r["val_samples_s"] > 0
    root = tmp_path / "local" / "experiments/test/G3/42"
    out = tmp_path / "public" / "experiments/test/G3/42"
    train(m, td, ds, CPU, ident, root, out, quiet=True)
    assert done(out, ident) and not list(out.glob("*.pt")) and not (out / "predictions.csv").exists()
    assert not (root / "best_birads5.pt").exists()
    run = records(tmp_path / "public", tmp_path / "local", "test")["G3", 42]
    raw = np.ones((48, 36), dtype=np.uint8)
    raw[0] = 0
    dest = export(run, root, None, tmp_path / "output", td, spec, (raw, raw, "R", [0.0, 1.0]), Tiny)
    assert dest.exists() and load_json(dest.with_suffix(".json"))["verified"]
    with pytest.raises(ValueError):
        done(out, dict(ident, protocol="different"))
    (out / "metrics.json").write_text("{}")
    with pytest.raises(ValueError):
        done(out, ident)


def test_plan_and_gates(tmp_path):
    assert plan("T1", balance="G2") == plan("G2") == plan("S0", balance="G2")
    assert dependencies(plan("S3")) == ["S2"]
    assert planner({}, {}, {})["next"] == "G0"
    with pytest.raises(ValueError):
        authorize("TRAIN", plan("G0"))
    with pytest.raises(ValueError):
        authorize("TRAIN", plan("S2"), True)
    with pytest.raises(ValueError):
        authorize("TRAIN", plan("G5"), True)
    with pytest.raises(ValueError):
        Workflow(tmp_path, tmp_path / "local", private_cache=True)
    with pytest.raises(ValueError):
        comparable(plan("G1"), plan("G0", pre="PRE1"))
    x = dict(birads3=0.6, density=0.65, sensitivity=0.5, followup=0.2, specificity=0.95, severe=8)

    def decision(**kw):
        return promote(dict(x, **kw), x, plan("G1")["promotion"], 1)["decision"]

    assert decision() == "HOLD" and decision(birads3=0.61) == "PROMOTE" and decision(birads3=0.63, severe=9) == "REVIEW"


def test_real_encoder_phase_offline(tmp_path):
    c, td, ds = sample(tmp_path, "G0")
    m = model_for(c, td, lambda name: Encoder(name, pretrained=False))
    for epoch, num in [(1, 0), (3, 3), (6, 12)]:
        status = transition(m, c, epoch)
        assert status["encoders"][0]["active"] == num
    assert transition(m, plan("LR1"), 7)["frozen"] == 0


def test_compatibility_and_reference_gates(monkeypatch):
    from sanvia.stage3.stage3b.decision import controls
    from sanvia.stage3.stage3b.workflow import runtime_precision

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation: including_emulation)
    assert runtime_precision(plan("G0")) == "fp16"
    with pytest.raises(ValueError):
        runtime_precision(plan("G0", precision="bf16"))
    assert controls(plan("G5")) == ["G1"]
    assert controls(plan("F0")) == []
    assert controls(plan("H3")) == ["S1"]
    assert planner({}, {}, {})["next"] == "G0"


def test_cpu_orchestration_and_safe_default(tmp_path, monkeypatch):
    from sanvia.stage3.stage3b import workflow

    c, td, _ = sample(tmp_path)
    td.extras["protocol"]["target_id"] = "synthetic"
    td.dataset_manifest_hash = "manifest"
    td.split_id = "review"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(co, "load", lambda _: (td, {"fixture": True}))
    monkeypatch.setattr(audit, "historical_runs", lambda _: {})
    monkeypatch.setattr(audit, "spatial", lambda *args, **kwargs: ({}, {"eligible_train": 0}, digest({"eligible_train": 0})))

    def make_jobs(td):
        jobs = []
        for f in (td.train_df, td.val_df):
            for _i, row in f.iterrows():
                for v in ("cc", "mlo"):
                    jobs.append(
                        dict(
                            key=row[v + "_image_id"],
                            side="L",
                            view=v,
                            split=row.final_split,
                            sha="fixture",
                            y3=int(row.birads_3class),
                            y5=int(row.birads_5class),
                            density=int(row.density_4class),
                        )
                    )
        return jobs

    monkeypatch.setattr(im, "sources", make_jobs)
    monkeypatch.setattr(im, "decode", lambda j: np.arange(48 * 36, dtype="uint8").reshape(48, 36))
    monkeypatch.setattr(audit, "decode", im.decode)
    w = workflow.Workflow(tmp_path / "drive", tmp_path / "local", preview=False)
    assert w.execute("CHECK")["official_test_used"] is False
    assert not (tmp_path / "local/cache").exists()
    result = w.execute("PREPARE_ALL_CPU")
    assert result["cpu_ready"] and result["synthetic"]["status"] == "PASS"
    assert result["stage"]["images"] == 62 and result["train"] == [2, 3, 384, 384]
    assert result["spatial"]["eligible_train"] == 0
    assert not list(w.drive.rglob("*.pt")) and not list(w.drive.rglob("*.npy"))
    with pytest.raises(ValueError):
        w.execute("TRAIN", start=True)


def test_bfloat16_masked_gradients(tmp_path):
    c, td, ds = sample(tmp_path, "T3", balance="G3")
    m = model_for(c, td, Tiny)
    b = next(iter(loader(ds[0], c, True)))
    obj = Objective(td, c, "cpu")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = predict(m, b)
    loss, _ = obj(out, b, obj.denominators([b]))
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
