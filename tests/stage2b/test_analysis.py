import numpy as np
import pandas as pd
import pytest

from sanvia.stage2b.analysis import TASKS, align, compare, decide, holm, metrics, paired
from sanvia.stage2b.config import ARMS, NONE
from sanvia.stage2b.pipeline import confirmation


def sample(error=False):
    idx = np.arange(200)
    df = pd.DataFrame(dict(sample_id=idx, study_id=idx // 2))
    for task, k in TASKS.items():
        y = idx % k
        pred = (y + (idx % 3 == 0 if error else 0)) % k
        df[task + "_valid"] = idx != 3 if task == "density" else True
        df[task + "_true"] = y
        df[task + "_pred"] = pred
        for j in range(k):
            df[f"{task}_prob_{j}"] = (pred == j) * 0.9 + 0.1 / k
    return df


def test_metrics_and_clusters():
    f = sample()
    m = metrics(f, {"birads": [0], "density": [0]})
    assert m["overall"] == m["group"]["sensitivity"] == m["recall5"] == 1
    assert m["density"]["n_samples"] == 199
    assert m["birads"]["ece"] == pytest.approx(0.08)
    b = sample(True)
    r = paired(f, b)
    assert r == paired(f, b.sample(frac=1, random_state=7))
    assert r["overall"]["valid"] == 2000 and r["n_clusters"] == 100
    for x in (b, f):
        x["patient_id"] = x.study_id // 2
    assert paired(f, b, 50)["n_clusters"] == 50
    b.loc[0, "density_valid"] = False
    with pytest.raises(ValueError):
        align(f, b)
    subset = f[f.birads_true != 4]
    assert paired(subset, subset, 100)["recall5"]["valid"] == 0
    m = metrics(subset, {"birads": [0], "density": [0]})
    assert np.isnan(m["recall5"]) and np.isnan(m["birads"]["per_class"]["ap"][4])


def test_grouped_argmax():
    f = sample()
    f.loc[4, [f"birads_prob_{i}" for i in range(5)]] = [0.4, 0, 0, 0.3, 0.3]
    f.loc[4, "birads_pred"] = 0
    m = metrics(f, {"birads": [0], "density": [0]})
    assert m["group"]["sensitivity"] == pytest.approx(79 / 80)
    assert m["group"]["auc"] == 1


def test_selection_confirmation_and_null():
    frames = {arm: sample(arm != "B2") for arm in ("A0", *ARMS)}
    results = {a: dict(metrics(f, {"birads": [4], "density": [0]}), gap=0.1, eval_gap=0.1, seconds=5) for a, f in frames.items()}
    proof = {a: dict(integrity=True, artifacts=True, budget=True, target=True) for a in ARMS}
    tests = compare(frames)
    assert holm(dict(a=0.01, b=0.02, c=0.5), 4) == dict(a=0.04, b=0.06, c=1)
    winner = decide(results, tests, proof)["winner"]
    assert winner == "B2"
    for name, arms in confirmation(winner):
        assert name in ("Swin-V2-T", "ResNet50") and arms == ("B2",)
        assert (
            decide({k: results[k] for k in ("A0", winner)}, compare({k: frames[k] for k in ("A0", winner)}, arms), proof, arms)[
                "winner"
            ]
            == "B2"
        )
    for field in ("integrity", "artifacts", "budget", "target"):
        proof[winner][field] = False
        assert decide(results, tests, proof)["winner"] == NONE
        proof[winner][field] = True
    results[winner]["eval_gap"] = 0.31
    assert decide(results, tests, proof)["winner"] == NONE
    with pytest.raises(ValueError):
        confirmation(NONE)
    del results["B3"]
    assert decide(results, tests, proof)["winner"] == "INCOMPLETE"
