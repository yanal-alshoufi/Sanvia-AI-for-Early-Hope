from pathlib import Path

import yaml

from sanvia.stage2.stage1_artifacts import require
from sanvia.utils.config import config_hash

ROOT = Path(__file__).resolve().parents[3]
R1 = "P0-R1"
R2 = "P0-R2"
REVISION_LRS = {R1: 1e-5, R2: 2e-5}
R2_HORIZON = 20
FULL = ("P0", "P1", "P2", "P3", "P4", "P2_K3", *REVISION_LRS)
CNN = ("F0", "F1", "F4")
SWIN = ("F2", "F3")
SHORT = ("S0", "S1", "S2", "S3", "S4")
SCREEN = (*SHORT, *CNN, *SWIN, "H0", "H1", "H2", "H3", "L0", "L1", "L2", "X1")
MODES = (
    "CHECK",
    "SPATIAL_AUDIT",
    "RECOVERY_TEST",
    "AUDIT",
    "PREPROCESS",
    "BENCHMARK",
    "TRAIN",
    "SCREEN",
    "COMPARE",
    "CONFIRM",
    "EXPORT",
)


def digest(data):
    return config_hash(data, 64)


def full_reference(name):
    """Compare the final rate and decay schedule with the full-unfreeze control."""
    return R1 if name == R2 else "P0"


def plan(name, seed=42, *, accepted="P0", cnn="F0", swin="F2", advanced=None, local_advanced=False, **changes):
    c = yaml.safe_load((ROOT / "configs/stage3/base.yaml").read_text())
    require(set(changes) <= set(c), "Unknown protocol options")
    if name in REVISION_LRS:
        # Match the completed T4 P0 run when called outside Colab.
        c.update(physical=16, precision="fp16", encoder_lr=REVISION_LRS[name])
        require(changes.get("encoder_lr", c["encoder_lr"]) == c["encoder_lr"], "Fixed encoder LR for this experiment")
    c.update(changes)
    if name == R2:
        require(c["epochs"] <= R2_HORIZON, "Cosine horizon exceeded")
        c["cosine_horizon"] = R2_HORIZON
    require(name in FULL + SCREEN and accepted in ("P0", "P1") and cnn in CNN and swin in SWIN, "Invalid experiment or family")
    require(seed in (42, 123, 2026) and (seed == 42 or name in FULL), "Invalid seed")
    require(
        c["resolution"] in (384, 512, 768) and 0 < c["physical"] <= c["effective"] and c["effective"] % c["physical"] == 0,
        "Invalid resolution or batch",
    )
    require(
        c["topk"] >= 1
        and c["patch"] >= 32
        and 0 <= c["margin"] <= 0.5
        and c["backup_interval"] >= 1
        and c["precision"] in ("auto", "fp32", "bf16", "fp16"),
        "Invalid training options",
    )
    if name == "P2_K3":
        c["topk"] = 3
    if name in ("P2", "P3"):
        require(c["topk"] == 1, "Use P2_K3 for the matched K=3 ablation")
    require(
        0 <= c["focal_beta"] < 1 and c["focal_gamma"] >= 0 and all(v >= 0 for k, v in c.items() if k.endswith("_weight")),
        "Invalid loss settings",
    )
    if name == "P4":
        require(advanced in ("F1", "F2", "F3", "F4", "H2", "H3", "L1", "L2", "X1"), "Choose one screened P4 modification")
    name = {"H0": cnn, "H1": swin, "L0": cnn}.get(name, name)
    arm = advanced if name == "P4" else name
    if name in SHORT:
        arm = "F" + name[1]
    screen = name in SCREEN and name not in SHORT
    hybrid = arm in ("H2", "H3")
    local = name in ("P2", "P3", "P2_K3") or (name == "P4" and local_advanced)
    encoder = swin if hybrid else arm if arm in CNN + SWIN else cnn if arm in ("L1", "L2", "X1") else "F0"
    c.update(
        name=name,
        arm=arm,
        seed=seed,
        screen=screen,
        encoder=encoder,
        second=cnn if hybrid else None,
        cross=arm in ("H3", "X1"),
        focal=arm == "L2",
        ordinal=arm == "L1",
        local=local,
        supervise=local and name != "P3",
        crop=name == "P1" or (name not in ("P0", *REVISION_LRS) and accepted == "P1"),
        official_test_used=False,
    )
    if name in SCREEN:
        c["epochs"] = 5
    return c
