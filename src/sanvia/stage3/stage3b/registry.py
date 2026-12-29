"""One explicit experiment per invocation. Aliases never launch another fit."""

import yaml

from sanvia.stage2.stage1_artifacts import require
from sanvia.stage3.config import CNN, ROOT, SWIN

G = tuple(f"G{i}" for i in range(6))
T = tuple(f"T{i}" for i in range(5))
S = tuple(f"S{i}" for i in range(5))
F = ("F0", "F1", "F2", "F3", "F4")
SCREEN = F + ("H2", "X1")
EXPS = G + T + S + SCREEN + ("H3", "LR1")
CPU = (
    "CHECK",
    "VERIFY_DATA",
    "PREPROCESS",
    "PREPROCESS_AUDIT",
    "AUGMENTATION_AUDIT",
    "IMBALANCE_AUDIT",
    "SPATIAL_AUDIT",
    "RECOVERY_TEST",
    "DRY_RUN",
)
MODES = CPU + ("PREPARE_ALL_CPU", "BENCHMARK", "TRAIN", "SCREEN", "COMPARE", "CONFIRM", "EXPORT", "PLAN")
BASE = ROOT / "configs/stage3/stage3b/base.yaml"


def plan(name, seed=42, *, balance="G0", task="T1", cnn="F0", swin="F2", patch=None, **opts):
    c = yaml.safe_load(BASE.read_text())
    require(name in EXPS and seed in (42, 123, 2026) and set(opts) <= set(c), "Invalid experiment/option")
    require(balance in G and task in T and cnn in CNN and swin in SWIN, "Invalid selected design")
    c.update(opts)
    if name in G:
        balance = name
    if name in T:
        task = name
    if name == "S0":
        name = task
    if name == "T1":
        name = balance
    if name in G:
        task = "T1"
    screen = name in SCREEN
    local = name in ("S1", "S2", "S3", "S4", "H3")
    if patch is not None:
        require((patch != 256) == (name == "S4") and 32 <= patch <= 912, "Patch change is S4 only")
        c["patch"] = patch
    require(name != "S4" or c["patch"] != 256, "S4 needs an alternative patch size")
    if name == "LR1":
        c["schedule"] = "historical"
    if c["schedule"] == "historical":
        c.update(epochs=24, head_lr=0.0001, encoder_lr=0.00002, warm_frozen=4, transition=7, patience=6)
    require(
        c["schedule"] in ("standard", "historical")
        and c["resolution"] == 384
        and c["effective"] == 16
        and c["physical"] in (1, 2, 4, 8, 16)
        and c["workers"] >= 0
        and c["prefetch"] > 0
        and c["chunk"] > 0
        and c["precision"] in ("auto", "fp16", "bf16", "fp32")
        and c["epochs"] >= 1
        and c["benchmark_batches"] > 0
        and 0 <= c["repeat_fraction"] <= 0.5
        and c["density_loss"] in ("none", "sqrt", "effective")
        and (c["warm_frozen"], c["transition"]) == ((2, 6) if c["schedule"] == "standard" else (4, 7))
        and c["backup_interval"] >= 1,
        "Invalid execution configuration",
    )
    require(
        c["pre"] in ("PRE0", "PRE1", "PRE2", "PRE3", "PRE4") and c["aug"] in ("AUG0", "AUG1", "AUG2", "AUG3"),
        "Unknown image policy",
    )
    require(
        0 <= c["beta"] < 1 and c["gamma"] >= 0 and all(v >= 0 for k, v in c.items() if k.endswith("_weight")),
        "Invalid loss configuration",
    )
    if screen:
        c.update(epochs=5, aug="AUG0", schedule="standard")
    c.update(
        name=name,
        seed=seed,
        balance=balance,
        task=task,
        screen=screen,
        local=local,
        topk=3 if name == "S3" else 1,
        supervise=name in ("S2", "S3", "S4"),
        encoder=name if name in F else swin if name == "H3" else cnn if name in ("H2", "X1") else "F0",
        second=swin if name == "H2" else cnn if name == "H3" else None,
        cross=name in ("X1", "H3"),
        official_test_used=False,
    )
    return c


def dependencies(c):
    n, b, t = c["name"], c["balance"], c["task"]
    ref = b if t == "T1" else t
    if n in G:
        return {"G0": [], "G1": ["G0"], "G2": ["G1"], "G3": ["G1"], "G4": ["G1"], "G5": ["G1", "G2", "G3"]}[n]
    if n in T:
        return [b]
    if n == "S1" or n == "LR1" or n == "F0":
        return [ref]
    if n in ("S2", "S3", "S4"):
        return ["S1" if n == "S2" else "S2"]
    if n in F:
        return ["F0"]
    if n == "H2":
        return [c["encoder"], c["second"]]
    if n == "X1":
        return [c["encoder"]]
    return ["S1", "H2"]


def comparable(x, y):
    common = (
        "seed",
        "pre",
        "aug",
        "share",
        "augmentation",
        "margin",
        "effective",
        "physical",
        "precision",
        "channels_last",
        "density_loss",
        "density_weight",
        "clip",
        "decay",
        "beta",
        "gamma",
        "ordinal_weight",
        "aux_weight",
        "localization_weight",
        "resolution",
        "nms",
        "repeat_fraction",
        "screen",
        "promotion",
    )
    require(all(x[k] == y[k] for k in common), "Unmatched experimental settings")
    if "LR1" not in (x["name"], y["name"]):
        require(
            all(x[k] == y[k] for k in ("head_lr", "encoder_lr", "epochs", "schedule", "patience", "warm_frozen", "transition")),
            "Unmatched training budget",
        )
    if x["name"] not in G:
        require(x["balance"] == y["balance"], "Imbalance strategy changed")
    if x["name"] not in T:
        require(x["task"] == y["task"], "Classifier changed")
    if x["name"] in ("S2", "S3", "S4"):
        require(y["name"] in dependencies(x), "Spatial comparator mismatch")
