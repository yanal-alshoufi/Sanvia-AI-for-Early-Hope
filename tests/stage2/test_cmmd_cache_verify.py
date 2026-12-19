"""Isolated CMMD verification must keep both the replay protocol and download guard."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from sanvia.stage2 import cmmd_replay as replay
from sanvia.stage2 import pipeline, source_review

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("cmmd_cache", ROOT / "scripts/verify_cmmd_cache.py")
helper = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(helper)
CFG = dict(mode="audit", accepted_target="target", source_review_id="sealed")
OK = dict(
    cached_studies=2,
    exact_candidate_studies=2,
    candidate_images=6,
    held_studies=0,
    held_images=0,
    no_hit_images=0,
    ambiguous_images=0,
)


@pytest.mark.parametrize(
    "override",
    [{"synthetic": True}, {"accepted_audit": "id"}, {"mode": "full"}, {"accepted_target": None}, {"source_review_id": "other"}],
)
def test_reject_before_install(override):
    with pytest.raises(ValueError, match="AUDIT"):
        helper.verify_cached_cmmd(ROOT, SimpleNamespace(cfg=dict(CFG, **override)), "sealed", studies=2, images=6)


@pytest.mark.parametrize("studies,images", [(None, None), (True, 2), (3, 4), (1, 5), (0, 0)])
def test_explicit_counts(studies, images):
    with pytest.raises(ValueError, match="counts"):
        helper._guard(CFG, "sealed", studies, images)


def test_isolated_install_uses_only_fixed_wheels(monkeypatch, tmp_path):
    commands = []
    monkeypatch.setattr(helper.subprocess, "run", lambda args, check: commands.append(args))
    monkeypatch.setattr(helper, "version", lambda name: "5.1.0.95" if name.startswith("opencv") else helper.PACKAGES[name])
    helper._install(tmp_path)
    (command,) = commands
    assert "--no-deps" in command and "--only-binary=:all:" in command
    assert command[command.index("--target") + 1] == str(tmp_path)
    assert [v for v in command if "==" in v] == ["opencv-python-headless==4.14.0.94"]


def test_runtime_and_source_guards(monkeypatch):
    monkeypatch.setattr(helper, "VERSIONS", ("other", "other", "other"))
    with pytest.raises(ValueError, match="library mismatch"):
        helper._verify(ROOT, CFG, "audit", "sealed", 2, 6)
    monkeypatch.setattr(helper, "REPLAY_SHA256", "damaged")
    with pytest.raises(ValueError, match="source"):
        helper._verify(ROOT, CFG, "audit", "sealed", 2, 6)


def test_cached_range_has_no_unprotected_tail(monkeypatch):
    monkeypatch.setattr(helper, "VERSIONS", (replay.cv2.__version__, replay.np.__version__, replay.pydicom.__version__))
    monkeypatch.setattr(pipeline, "Benchmark", lambda root, cfg: (root, cfg))
    monkeypatch.setattr(source_review, "SourceReview", lambda bench, audit: (bench, audit))

    def run(review, pin, *, limit, require_cached):
        assert review == ((ROOT, CFG), "audit") and pin == "sealed"
        assert limit == require_cached == 2
        return OK

    monkeypatch.setattr(replay, "run_cmmd_replay", run)
    assert helper._verify(ROOT, CFG, "audit", "sealed", 2, 6) == OK
    for key in OK:
        with pytest.raises(ValueError, match="incomplete"):
            helper._check(dict(OK, **{key: OK[key] + 1}), 2, 6)


def test_colab_verification_is_opt_in():
    book = json.loads((ROOT / "notebooks/Sanvia_Stage2_Domain_Adaptation.ipynb").read_text())
    cell = next(c for c in book["cells"] if c["id"] == "run-6f")
    text = "".join(cell["source"])
    env = {}
    exec(text, env)
    assert not env["VERIFY_CMMD_CACHE"] and "final_cmmd" not in env
    env.update(check_stage2_runtime=lambda: None, MODE="AUDIT", target_ready=True, START_TRAINING=True)
    with pytest.raises(RuntimeError, match="disable training"):
        exec(text.replace("VERIFY_CMMD_CACHE = False", "VERIFY_CMMD_CACHE = True"), env)
    assert not env["train"] and not env["ready"]
