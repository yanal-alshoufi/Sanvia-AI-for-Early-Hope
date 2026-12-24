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


def test_audit_summary_counts_candidates_without_identifiers(tmp_path):
    import pandas as pd

    (tmp_path / "duplicate_candidates.csv").write_text(
        "dataset,other,kind,image,digest\n"
        "source,target,difference_hash,private1,digest1\n"
        "source,target,difference_hash,private2,digest2\n"
        "source,target,decoded_sha256,private2,digest3\n"
    )
    shown = []
    env = dict(audit_dir=tmp_path, cfg={"enabled_sources": []}, pd=pd, display=shown.append, audit_ok=False)
    exec(CELLS["run-6"], env)
    assert list(shown[0].columns) == ["dataset", "other", "kind", "rows"]
    assert shown[0].set_index("kind")["rows"].to_dict() == {"difference_hash": 2, "decoded_sha256": 1}
    assert not env["audit_ok"]


def test_audit_summary_includes_all_vindr_development_matches(tmp_path):
    import pandas as pd

    (tmp_path / "duplicate_candidates.csv").write_text(
        "dataset,other,kind,image,digest\n"
        "source,VinDr development,difference_hash,a,0007\n"
        "source,VinDr development,difference_hash,b,0007\n"
        "source,VinDr manifest,sha256,c,0007\n"
        "VinDr development,VinDr development,difference_hash,d,0007\n"
    )
    dev = tmp_path / "vindr_development_integrity.csv"
    dev.write_text("difference_hash\n0007\n0007\n0007\n7\n")
    shown = []
    env = dict(audit_dir=tmp_path, cfg={"enabled_sources": []}, pd=pd, display=shown.append, audit_ok=False)
    exec(CELLS["run-6"], env)
    assert shown[1].to_dict("index") == {"source": {"source_images": 2, "distinct_hashes": 1, "possible_pairs": 6}}
    assert not env["audit_ok"]
    dev.write_text("difference_hash\n7\n")
    with pytest.raises(ValueError, match="Candidate digest missing"):
        exec(CELLS["run-6"], env)


def test_unified_notebook_separates_training_and_export():
    book = json.loads((ROOT / "notebooks/Sanvia_Stage2_Clean_Transfer.ipynb").read_text())
    cells = {c["id"]: "".join(c["source"]) for c in book["cells"]}
    assert book["metadata"]["colab"]["private_outputs"] is True
    env = {}
    exec(cells["settings"], env)
    assert env["MODE"] == "CHECK" and not env["START_TRAINING"] and not env["PRIVATE_BACKUP"]
    for mode in ("CHECK", "METADATA", "STORAGE", "AUDIT", "EXPORT"):
        env["validate_mode"](mode, False, False)
        with pytest.raises(RuntimeError):
            env["validate_mode"](mode, True, False)
    for mode in ("FULL", "PILOT"):
        with pytest.raises(RuntimeError):
            env["validate_mode"](mode, False, False)
    for key in ("pilot", "full", "recover", "download"):
        exec(cells[key], env)
    assert env["completed"] is None
    calls = []
    engine = SimpleNamespace(mode="full", execute=lambda action, **kwargs: calls.append(action))
    env.update(MODE="EXPORT", RECOVERED=None, prepare_run=lambda *args: engine)
    exec(cells["recover"], env)
    assert env["completed"] is engine and calls == ["export"]
    with pytest.raises(RuntimeError, match="Action mismatch"):
        env["finish"](engine, "run-all")
    assert calls == ["export"]
