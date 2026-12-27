"""Locked design and explicit runtime controls."""

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from sanvia.stage2.references import BACKBONES
from sanvia.stage2.source_training import plan_sources
from sanvia.stage2.stage1_artifacts import require

ROOT = Path(__file__).resolve().parents[3]
ARMS = ("A1", "A2", "B2", "B3")
NAMES = ("CBIS-DDSM", "CMMD", "INbreast")
AUTH = {"PILOT": "PILOT", "FULL_SCREENING": "FULL", "CONFIRM_WINNER": "CONFIRMATION", "REBUILD_A0": "REBUILD A0"}
MODES = (*AUTH, "CHECK", "AUDIT", "STORAGE", "BENCHMARK", "STATUS", "ANALYZE", "EXPORT")
NONE = "NO_ADAPTATION_WINNER"


def protocol(precision="fp16"):
    p = yaml.safe_load((ROOT / "configs/stage2b_adaptation.yaml").read_text())
    require(
        p["arms"] == ["A0", *ARMS]
        and (p["screen"], *p["confirmation"]) == BACKBONES
        and (p["seed"], p["resolution"], p["precision"]) == (42, 384, "fp16"),
        "Changed screening protocol",
    )
    require(precision in ("fp32", "fp16"), "Unknown numerical policy")
    p["precision"] = precision
    s = p["source"]
    require(
        tuple(s["quotas"]) == NAMES
        and list(s["quotas"].values()) == [288, 216, 72]
        and [s[k] for k in ("batch_size", "accumulation", "warmup_updates", "last_stage_until", "checkpoint_every", "eval_every")]
        == [8, 2, 8, 216, 16, 48],
        "Changed budget or phase",
    )
    return p


@dataclass(frozen=True)
class Options:
    mode: str = "CHECK"
    arms: tuple = ARMS
    backbone: str = BACKBONES[0]
    repeat: str = "primary"
    resume: bool = True
    training: bool = False
    backup: bool = False
    official_test: bool = False
    precision: str = "fp16"
    reconstructed: bool = True
    benchmark: bool = True
    compile_probe: bool = False
    rate: float | None = None

    def __post_init__(self):
        require(self.mode in MODES and self.official_test is False, "Unsupported mode or official test access")
        require(
            self.arms and len(set(self.arms)) == len(self.arms) and set(self.arms) <= set(ARMS), "Unknown or duplicate adaptation"
        )
        require(
            self.backbone in BACKBONES and (self.mode in ("ANALYZE", "EXPORT", "REBUILD_A0") or self.backbone == BACKBONES[0]),
            "Screen only ConvNeXt-Tiny",
        )
        require(re.fullmatch(r"[a-zA-Z0-9_-]{1,40}", self.repeat), "Unsafe repetition name")
        require(
            self.training is (self.mode in AUTH) and (not self.backup or self.training),
            "Explicit training intent required only for training",
        )
        require(self.precision in ("fp16", "fp32"), "Unsupported precision")
        require(self.precision != "fp16" or self.reconstructed, "FP16 requires a fresh matched A0")
        require(self.mode != "REBUILD_A0" or self.reconstructed, "Use an isolated reconstructed group")
        require(self.rate is None or self.rate > 0, "Invalid hourly rate")

    def approve(self, ask=input):
        if self.backup:
            phrase = "APPROVED PRIVATE BACKUP"
            require(ask("Type " + phrase + " for private recovery storage: ").strip() == phrase, "Backup cancelled")
        if self.training:
            phrase = "START SANVIA STAGE2B " + AUTH[self.mode] + " 42"
            require(ask("Type " + phrase + " to train: ").strip() == phrase, "Start cancelled")


def schedule(arm: str, pilot=False):
    require(arm in ARMS, "Expected a fresh adaptation arm")
    s = dict(protocol()["source"], replay_fraction=0)
    if pilot:
        s.update(warmup_updates=1, quotas=dict.fromkeys(NAMES, 2), last_stage_until=6, checkpoint_every=1, eval_every=3)
    plan = plan_sources(list(NAMES), s, "sequential" if arm == "A1" else "multi-dataset", 42)
    rows = []
    for stage, steps, seen in plan:
        for source, warm, _ in steps:
            n = len(rows) + 1
            phase = "head" if warm else ("full" if arm != "B2" else "last" if n <= s["last_stage_until"] else "tail")
            rows.append(
                dict(
                    step=n,
                    stage=stage,
                    source=source,
                    phase=phase,
                    seen=seen,
                    cycle=(stage, warm),
                    duration=sum(x[1] == warm for x in steps),
                )
            )
    return s, rows
