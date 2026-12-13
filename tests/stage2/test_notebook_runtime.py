"""Check Colab session boundaries before any source access or target scan."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
BOOK = json.loads((ROOT / "notebooks/Sanvia_Stage2_Domain_Adaptation.ipynb").read_text())
CELLS = {c["id"]: "".join(c["source"]) for c in BOOK["cells"]}


def runtime():
    return dict(
        sys=SimpleNamespace(modules={}),
        Path=Path,
        REPO_DIR=ROOT,
        git=lambda *args: "current",
        target_ready=True,
        audit_ok=True,
        train=True,
    )


def test_runtime_rejects_legacy_import_before_pip():
    env = runtime()
    env["sys"].modules["sanvia.stage2.target_integrity"] = SimpleNamespace(LABEL_REVIEW="label_review.json")
    with pytest.raises(RuntimeError, match="Restart session"):
        exec(CELLS["run-2"], env)
    assert not env["target_ready"] and not env["audit_ok"] and not env["train"]


def test_runtime_rechecks_checkout_and_configuration_before_scan():
    env = runtime()
    exec(CELLS["run-2"].split("if COLAB:")[0], env)
    loaded = SimpleNamespace(V2_LABEL_CODE="version", __file__=str(ROOT / "src/sanvia/stage2/target_integrity.py"))
    env["sys"].modules["sanvia.stage2.target_integrity"] = loaded
    env["_sanvia_runtime_commit"] = env["check_stage2_runtime"]()
    env["git"] = lambda *args: "updated"
    with pytest.raises(RuntimeError, match="Restart session"):
        exec(CELLS["run-3"], env)
    env.update(git=lambda *args: "current", MODE="AUDIT", cfg={"accepted_target": None}, ACCEPTED_TARGET="pin")
    with pytest.raises(RuntimeError, match="Rerun section 3"):
        exec(CELLS["run-4"], env)
    assert not env["target_ready"]
