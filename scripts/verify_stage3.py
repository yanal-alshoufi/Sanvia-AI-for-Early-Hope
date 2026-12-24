"""Verify a downloaded private bundle offline without extracting archive paths."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile

import torch

from sanvia.stage2.portable import classifier_entries, load_classifier
from sanvia.stage2.references import BACKBONES
from sanvia.stage2.stage1_artifacts import require
from sanvia.utils.io import sha256_file


def verify(path, expected):
    require(sha256_file(path) == expected, "ZIP checksum differs from Colab")
    with ZipFile(path) as archive, tempfile.TemporaryDirectory() as tmp:
        require(archive.testzip() is None, "Corrupt archive")
        manifest = json.loads(archive.read("stage3_handoff/manifest.json"))
        choices = manifest["classifiers"]
        for name in BACKBONES:
            choice = choices.get(name, {})
            for folder, record in classifier_entries(choice):
                if record.get("status") != "VERIFIED":
                    continue
                with archive.open("stage3_handoff/" + folder + record["file"]) as src:
                    target = Path(tmp) / "model.sanvia"
                    with target.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                model, meta = load_classifier(target, record["sha256"])
                require(name == meta["spec"]["name"] and record["strategy"] == meta["strategy"], "Wrong architecture or strategy")
                size = meta["spec"]["input_size"]
                with torch.inference_mode():
                    out = model(torch.zeros(1, 2, 3, size, size), torch.zeros(1, 2) if meta["age_enabled"] else None)
                for k, width in [("birads", 5), ("density", 4)]:
                    require(out[k].shape == (1, width) and torch.isfinite(out[k]).all(), "Invalid output")
                print("Verified", name, record["strategy"], folder or "selected")
                del model
        require(
            manifest["complete"] and all(choices.get(b, {}).get("status") == "VERIFIED" for b in BACKBONES),
            "Partial bundle. Recover the exact missing winners before Stage 3.",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("sha256")
    args = parser.parse_args()
    verify(args.bundle, args.sha256)
