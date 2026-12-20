"""CPU-only 8 x 3 integration test with random weights and tiny synthetic PNGs."""

import gc
import tempfile
from pathlib import Path

import torch

from sanvia.clean_stage1.benchmark import read_completed, summarize
from sanvia.clean_stage1.protocol import NAMES, expand
from sanvia.clean_stage1.selection import SEEDS
from sanvia.clean_stage1.training import clear_resume, train_one
from sanvia.stage2.synthetic import smoke_inputs


def main():
    repo = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        snap = smoke_inputs(root / "fixture", repo, {})
        cfg = expand(snap.config)
        cfg["training"].update(batch_size=4, effective_batch_size=4)
        for spec in cfg["backbones"]:
            spec["input_size"] = 96 if spec["builder"] == "inception_v3" else 64
        for name in NAMES:
            for seed in SEEDS:
                folder = root / name / str(seed)
                with tempfile.TemporaryDirectory(dir=root) as local:
                    train_one(cfg, snap.data, name, seed, "synthetic", folder, Path(local), torch.device("cpu"), pretrained=False)
                    read_completed(folder, "synthetic", name, seed)
                    clear_resume(folder)
                gc.collect()
                print("synthetic", name, seed, flush=True)
        result = summarize(root, snap.data, "synthetic")
        assert len(result["ranking"]) == 8 and len(result["runs"]) == 24
        print("All 24 synthetic results verified. No clinical ranking.")


if __name__ == "__main__":
    main()
