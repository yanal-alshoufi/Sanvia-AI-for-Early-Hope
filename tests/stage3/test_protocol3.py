import numpy as np
import pandas as pd
import pytest

from sanvia.stage3.config import FULL, SCREEN, digest, plan
from sanvia.stage3.evaluation import contrasts, evaluate, flat, promote
from sanvia.stage3.historical_results import c0, envelope
from sanvia.stage3.workflow import validate_mode
from sanvia.utils.io import save_json


def test_history(tmp_path):
    assert c0(tmp_path, {})["status"] == "INCOMPLETE"
    p = tmp_path / "C0_progress.json"
    x = dict(progress=dict(status="RUNNING", target_epochs=22))
    save_json(dict(payload=x, sha256=digest(x)), p)
    assert envelope(p) == x and c0(tmp_path, {})["epochs"] == 22
    save_json(dict(payload=x, sha256="wrong"), p)
    assert c0(tmp_path, {})["status"] == "UNVERIFIED"


def test_registry():
    for name in FULL + SCREEN:
        c = plan(name, advanced="H2")
        assert c["official_test_used"] is False
        assert c["epochs"] == (5 if name in SCREEN else 14)
    assert plan("H0") == plan("L0") == plan("F0")
    assert {k for k, v in plan("P0").items() if plan("P1")[k] != v} == {"name", "arm", "crop"}
    assert {k for k, v in plan("P2").items() if plan("P3")[k] != v} == {"name", "arm", "supervise"}


@pytest.mark.parametrize(
    "mode,n,seed,approval,private",
    [
        ("TRAIN", "P0", 42, False, True),
        ("SCREEN", "P2", 42, True, True),
        ("TRAIN", "P0", 42, True, False),
        ("CONFIRM", "P2", 42, True, True),
        ("TEST", "P0", 42, True, True),
    ],
)
def test_guard(mode, n, seed, approval, private):
    with pytest.raises(ValueError):
        validate_mode(mode, [n], seed, approval, True, private, True, "P2")


def test_statistics():
    df = pd.DataFrame(dict(sample_id=[str(i) for i in range(50)], study_id=[str(i // 2) for i in range(50)]))
    for t, k in [("birads", 5), ("density", 4)]:
        labels = np.arange(50) % k
        df[t + "_valid"] = True
        df[t + "_true"] = labels
        df[t + "_pred"] = labels
        for j in range(k):
            df[f"{t}_prob_{j}"] = (labels == j) * 0.9 + 0.1 / k
    m = evaluate(df, True)
    assert m["group"]["sensitivity"] == m["probability"]["npv"] == m["threshold_oof"]["specificity"] == 1
    assert m["four_as_low"] == 0 and m["birads"]["macro_f1"] == 1
    results = contrasts({"same": (df, df.sample(frac=1))})["same"]
    assert results["n_clusters"] == 25 and results["birads"]["ci95"] == [0, 0] and results["repetitions"] == 2000
    p = plan("P0")["promotion"]
    assert promote(flat(m), dict(flat(m), birads=0.9), p, 1)["decision"] == "PROMOTE"
    assert promote(flat(m), flat(m), p, 2)["decision"] == "HOLD"
    assert promote(flat(m), dict(flat(m), sensitivity=0.75), p, 1)["decision"] == "REVIEW"


def test_safe_notebook(monkeypatch):
    import sys

    import nbformat

    from sanvia.stage3.config import ROOT
    from sanvia.stage3.workflow import Workflow

    nb = nbformat.read(ROOT / "notebooks/Sanvia_Stage3_Architecture.ipynb", as_version=4)
    nbformat.validate(nb)
    monkeypatch.chdir(ROOT)
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.delitem(sys.modules, "google.colab", raising=False)

    def forbidden(*args, **kwargs):
        raise AssertionError("Training triggered during CHECK")

    monkeypatch.setattr(Workflow, "run", forbidden)
    env = {}
    for cell in nb.cells:
        if cell.cell_type == "code":
            assert not cell.outputs
            exec(cell.source, env)
    assert env["MODE"] == "CHECK" and not env["START_TRAINING"] and env["workflow"] is None


def test_short_followup():
    c = plan("S2")
    assert c["epochs"] == 5 and not c["screen"] and c["encoder"] == "F2"
    assert plan("F2")["screen"]
    validate_mode("SCREEN", ["S2"], 42, True, False, False, False, None)
