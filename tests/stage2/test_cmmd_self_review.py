"""Synthetic studies only. Check the author QC path cannot approve the experiment."""

import hashlib
import runpy
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from sanvia.stage2.source_review import SourceReview
from sanvia.utils.io import load_json, save_json

module = SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/cmmd_self_review.py")))


@pytest.fixture
def data(tmp_path):
    root = tmp_path / "cmmd"
    cfg = dict(mode="audit", sources={"CMMD": dict(root=str(root), image_dir="proj")}, vindr_images=str(tmp_path / "test"))
    review = SimpleNamespace(folder=tmp_path / "private", cfg=cfg, dev={}, partitions={})
    review._pixels = lambda r: SourceReview._pixels(review, r)
    inventory, matches, clinical, imaging = {}, {}, {}, {}
    for p in ("keep", "hold"):
        for side in ("L", "R"):
            if side == "R":
                clinical[p, side] = {"classification": "Malignant"}
            imaging[p, side] = {
                "classification": "Invisible" if side == "R" else "Normal",
                "BI-RADS Category": "4" if side == "R" else "",
            }
            for v in ("CC", "MLO"):
                name = f"{side}-{v}.png"
                key = p + "/" + name
                path = root / "proj" / key
                path.parent.mkdir(parents=True, exist_ok=True)
                pixels = np.tile(np.arange(128, dtype="uint8"), (175, 1))
                Image.fromarray(pixels if v == "CC" else pixels[:, ::-1]).save(path)
                sha = hashlib.sha256(path.read_bytes()).hexdigest()
                inventory[key] = dict(original_patient=p, image=key, partition="unspecified", sha256=sha, path="proj/" + key)
                matches[key] = (p, name, sha, side, v)
    report = dict(status="technical_checks_passed_pending_human_review", draft_id="a" * 64, csv_sha256="b" * 64)
    return review, (report, inventory, matches, clinical, imaging, {"hold": ["reversal note"]})


def make(data):
    review, checked = data
    return module.SelfReview(review, "author", checked)


def test_private_QC_resume_and_no_approval(data):
    qc = make(data)
    assert qc.queue("sample") == qc.queue("retained") == ["keep"]
    assert qc.queue("held") == ["hold"]
    with pytest.raises(ValueError):
        qc.record("hold", "no_visible_issue")
    panels = qc.preview("hold")
    assert [(s, c, t) for s, c, t, _, _ in panels] == [("L", "—", "Normal"), ("R", "Malignant", "Invisible")]
    for *_, png in panels:
        arr = np.asarray(Image.open(BytesIO(png)))
        assert arr.shape == (1120, 1528) and arr[500, 200] < arr[500, 550] and arr[500, 970] > arr[500, 1320]
    with pytest.raises(ValueError):
        qc.record("keep", "flag")
    with pytest.raises(ValueError):
        qc.record("hold", "approved")
    qc.record("hold", "no_visible_issue")
    resumed = make(data)
    assert resumed.summary("held")["pending"] == 0 and resumed.summary("sample")["pending"] == 1
    assert resumed.holds == {"hold": ["reversal note"]} and "correspondence" not in resumed.review.cfg["sources"]["CMMD"]
    assert "hold" not in qc.path.read_text() and not list(qc.root.glob("*.png"))
    assert not list(qc.review.folder.rglob("*.csv"))
    resumed.preview("keep")
    resumed.record("keep", "uncertain")
    assert make(data).summary("retained")["uncertain"] == 1


@pytest.mark.parametrize("field,value", [("mode", "full"), ("accepted_audit", "accepted"), ("synthetic", True)])
def test_mode_guard(data, field, value):
    data[0].cfg[field] = value
    with pytest.raises(ValueError):
        make(data)


def test_blocks_test_member(data):
    data[1][1]["keep/L-CC.png"]["partition"] = "test"
    with pytest.raises(ValueError):
        make(data)


def test_test_directory_cannot_be_opened(data):
    review, _ = data
    review.cfg["vindr_images"] = review.cfg["sources"]["CMMD"]["root"]
    qc = make(data)
    with pytest.raises(ValueError):
        qc.preview("keep")
    assert qc.displayed is None


def test_changed_file_and_stale_notes(data):
    first, second = make(data), make(data)
    first.preview("keep")
    second.preview("keep")
    first.record("keep", "flag")
    with pytest.raises(ValueError):
        second.record("keep", "no_visible_issue")
    path = Path(first.review.cfg["sources"]["CMMD"]["root"]) / "proj/hold/R-MLO.png"
    path.write_bytes(b"bad")
    with pytest.raises(ValueError):
        first.preview("hold")
    assert first.displayed is None
    state = load_json(first.path)
    state["notes"] = {}
    save_json(state, first.path)
    with pytest.raises(ValueError):
        make(data)


def test_widget_decisions_and_deferral(data, monkeypatch):
    pytest.importorskip("ipywidgets")
    ipython = pytest.importorskip("IPython.display")
    seen = []
    monkeypatch.setattr(ipython, "display", seen.append)
    qc = make(data)
    qc.panel("sample")
    _, panels, visible, buttons = seen[-1].children
    assert all(card.children[1].value for card in panels.children)
    assert all(b.disabled for b in buttons.children[:-1])
    buttons.children[-1].click()
    assert not qc.path.exists()
    qc.panel("sample")
    _, _, visible, buttons = seen[-1].children
    visible.value = True
    buttons.children[1].click()
    assert make(data).summary("retained")["flag"] == 1


def test_balanced_deterministic_subsample():
    obj = object.__new__(module.SelfReview)
    obj.bins = {"b": list(range(15, 25)), "a": list(range(10))}
    assert obj.queue("sample") == [0, 15, 1, 16, 2, 17, 3, 18]
