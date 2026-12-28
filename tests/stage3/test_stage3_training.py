import pytest
import torch

from sanvia.stage3.checkpointing import Journal, completed, select
from sanvia.stage3.dataset import loader
from sanvia.stage3.engine import Engine, phase, windows
from sanvia.stage3.models import build_model
from sanvia.stage3.profiling import benchmark
from sanvia.stage3.screening import extract
from sanvia.stage3.training import fit
from sanvia.utils.seed import set_global_seed

from .conftest import Tiny

CPU = torch.device("cpu")


def test_resume(tmp_path, setup):
    c, td, ds = setup()

    def run(path, out, interrupt=None):
        set_global_seed(42)
        m = build_model(c, td, Tiny)
        return fit(m, td, ds, c, CPU, c, path, out, backup=True, quiet=True, interrupt=interrupt)

    a, b = tmp_path / "a", tmp_path / "b"
    assert run(a, b) == "COMPLETED"
    assert run(a, b) == "SKIPPED"
    assert completed(b, c)
    with pytest.raises(InterruptedError):
        run(tmp_path / "lost", tmp_path / "remote", 2)
    dest = tmp_path / "fresh"
    run(dest, tmp_path / "remote")
    left, right = [Journal(p, c).load() for p in (a, dest)]
    assert all(torch.equal(v, right["model"][k]) for k, v in left["model"].items())
    with pytest.raises(ValueError):
        Journal(dest, dict(c, seed=1))
    (dest / "last.pt").write_bytes(b"broken")
    with pytest.raises(ValueError):
        Journal(dest, c).load()


def test_independent():
    best = {}
    for i, (a, b) in enumerate([(0.7, 0.2), (0.6, 0.6), (0.3, 0.8)]):
        select(best, dict(birads=a, density=b, overall=(a + b) / 2), i)
    assert [best[t]["epoch"] for t in ["birads", "overall", "density"]] == [0, 1, 2]


def test_profile_and_cache(tmp_path, setup):
    c, td, ds = setup("H3")
    m = build_model(c, td, Tiny)
    features = extract(m, ds, tmp_path, "cache", c, CPU)
    assert not any(x["reused"] for x in features)
    assert all(x["reused"] for x in extract(m, ds, tmp_path, "cache", c, CPU))
    before = {k: v.clone() for k, v in m.state_dict().items()}
    assert benchmark(m, td, ds, c, CPU, tmp_path)["units"] is None
    assert all(torch.equal(v, before[k]) for k, v in m.state_dict().items())
    assert fit(m, td, ds, c, CPU, c, tmp_path / "run", tmp_path / "agg", quiet=True) == "COMPLETED"
    assert not (tmp_path / "agg/predictions.csv").exists()


def test_accumulation(setup):
    c, td, ds = setup("P0")
    states = []
    for size in (2, 4):
        set_global_seed(42)
        c["physical"] = size
        model = build_model(c, td, Tiny)
        phase(model, c, 6)
        model.eval()
        e = Engine(model, c, td, CPU)
        e.step(next(windows(loader(ds[0], c, False), c)))
        states.append([p.grad.clone() for p in model.parameters() if p.grad is not None])
        assert [g["initial_lr"] for g in e.opt.param_groups] == [3e-4, 1e-5]
    for x, y in zip(*states):
        torch.testing.assert_close(x, y, atol=1e-6, rtol=1e-4)


def test_oom_retries(monkeypatch, setup, tmp_path):
    from sanvia.stage3 import profiling

    c, td, ds = setup("P0")
    m = build_model(c, td, Tiny)

    def fake(model, td, ds, config, device):
        if config["physical"] == 2:
            raise torch.cuda.OutOfMemoryError
        return dict(experiment_s=30)

    monkeypatch.setattr(profiling, "probe", fake)
    report = benchmark(m, td, ds, c, CPU, tmp_path, 2, 3)
    assert report["physical_attempts"] == [2, 1] and report["accumulation"] == 4 and report["units"] == 0.05


def test_analysis_and_export(setup, tmp_path, monkeypatch):
    import sanvia.stage3.workflow as workflow
    from sanvia.stage3.analysis import compare, records
    from sanvia.stage3.config import digest
    from sanvia.utils.io import load_json

    local, drive = tmp_path / "cpu", tmp_path / "private"
    c, td, ds = setup("P0")
    model = build_model(c, td, Tiny)
    identity = dict(
        config=c, protocol="demo", gpu="cpu", code="test", versions=[], precision="fp32", official_test_used=False, alignment=""
    )
    folder = "experiments/P0/42/" + digest(identity)
    fit(model, td, ds, c, CPU, identity, local / folder, drive / folder, quiet=True, backup=True)
    runs = records(drive, local, "demo")
    assert compare(runs, tmp_path / "stats")["decisions"] == {}
    w = workflow.Workflow.__new__(workflow.Workflow)
    w.td, w.device, w.local, w.runs = td, CPU, local, runs
    monkeypatch.setattr(w, "datasets", lambda c, a: (ds, "demo"))
    monkeypatch.setattr(workflow, "build_model", lambda c, td: build_model(c, td, Tiny))
    path = w.export("P0", 42)
    assert path.exists() and load_json(path.with_suffix(".json"))["official_test_used"] is False
