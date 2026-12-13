"""Private source scan acceleration must preserve audit evidence and blocking decisions."""

import logging
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sanvia.stage2 import integrity, source_scan
from sanvia.stage2.pipeline import configuration
from sanvia.utils.io import load_json, save_json, sha256_file

ROOT = Path(__file__).resolve().parents[2]


def make_rows(root):
    root.mkdir()
    rows = []
    for i in range(5):
        path = root / f"{i}.png"
        Image.fromarray(np.random.default_rng(i).integers(0, 255, (48, 48), dtype=np.uint8)).save(path)
        rows.append(
            dict(
                image=str(i),
                image_type="full",
                patient=str(i),
                study=str(i),
                side="L",
                view="CC",
                path=str(path),
                official_split="train",
            )
        )
    return rows


def test_resume_verified_batches_in_order(tmp_path, monkeypatch, caplog):
    root = tmp_path / "input"
    rows = make_rows(root)
    rows.append(rows[0])
    folder = tmp_path / "partial"
    monkeypatch.setattr(integrity, "BATCH", 2)
    original = integrity.inspect_file
    serial = integrity.inventory(rows, root, True, [], workers=1)

    def interrupt(path, expected):
        if path.stem == "2":
            raise KeyboardInterrupt
        return original(path, expected)

    monkeypatch.setattr(integrity, "inspect_file", interrupt)
    with pytest.raises(KeyboardInterrupt):
        integrity.inventory(rows, root, True, [], checkpoint=folder)
    assert len(list(folder.glob("*.json"))) == 1

    def resume(path, expected):
        assert path.stem not in {"0", "1"}
        return original(path, expected)

    monkeypatch.setattr(integrity, "inspect_file", resume)
    with caplog.at_level(logging.INFO, logger=source_scan.LOG.name):
        parallel = integrity.inventory(rows, root, True, [], workers=3, checkpoint=folder, name="CMMD")
    assert parallel == serial and list(parallel[0]) == list(serial[0])
    assert "CMMD | image integrity | 5/5 (100.0%)" in caplog.text and "ETA" in caplog.text and "reused 2" in caplog.text
    assert all(f.suffix == ".json" for f in folder.iterdir())
    img = root / "1.png"
    img.write_bytes(bytes(img.stat().st_size))
    issues = []
    scanned, _ = integrity.inventory(rows, root, True, issues, workers=1, checkpoint=folder)
    assert "Source bytes changed" in issues[0] and scanned["1"]["quarantine"]
    with pytest.raises(ValueError, match="Source image changed"):
        source_scan.verify_source("CMMD", root, serial[0], 2)
    batch = next(folder.glob("*.json"))
    record = load_json(batch)
    record["images"].clear()
    save_json(record, batch)
    with pytest.raises(ValueError, match="Damaged source batch"):
        integrity.inventory(rows, root, True, [], checkpoint=folder)


def test_changes_to_correspondence_and_attribution_on_resume(tmp_path):
    root = tmp_path / "input"
    rows = make_rows(root)
    folder = tmp_path / "partial"
    rows[0]["correspondence"] = {"sha256": sha256_file(root / "0.png")}
    integrity.inventory(rows, root, True, [], checkpoint=folder)
    rows[0]["correspondence"]["sha256"] = "a" * 64
    rows.append(dict(rows[1], side="R"))
    errors = []
    files, _ = integrity.inventory(rows, root, True, errors, checkpoint=folder)
    assert any("Correspondence SHA-256 mismatch" in e for e in errors)
    assert files["0"]["quarantine"] and files["1"]["quarantine"] and len(errors) == 2


def test_discovery_finds_nested_files_and_rejects_escape(tmp_path):
    root = tmp_path / "raster"
    make_rows(root)
    make_rows(root / "subfolder")
    (root / "skip.txt").write_text("metadata")
    assert source_scan.discover_rasters(root, "Test", 3) == sorted(root.rglob("*.png"))
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"opaque")
    (root / "escape.png").symlink_to(outside)
    with pytest.raises(ValueError, match="Unsafe"):
        source_scan.discover_rasters(root, "Test", 1)


@pytest.mark.parametrize("count", [0, 9, True, 1.5])
def test_bad_worker_count(count):
    with pytest.raises(ValueError, match="source_workers"):
        configuration(ROOT, dict(source_workers=count))
