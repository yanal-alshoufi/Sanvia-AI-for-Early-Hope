"""Rebuild the expanded roster from an effective V2 label review. Official images are absent."""

from pathlib import Path

import pytest
import yaml

from sanvia.clean_stage1.protocol import cache_images, expand, load_target, protocol_record, source_digest
from sanvia.stage2.pipeline import Benchmark
from sanvia.utils.io import save_json

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("conflicted", ["distinct_ids"], indirect=True)
def test_clean_reranking_uses_effective_v2(conflicted, tmp_path):
    original = Benchmark(ROOT, conflicted, "cpu")
    r = original.target.review
    assert r["scan_id"] != r["target_id"]
    repo = tmp_path / "repo"
    config = repo / "configs/stage2/default.yaml"
    config.parent.mkdir(parents=True)
    config.write_text(yaml.safe_dump(original.cfg))
    pin = tmp_path / "private.json"
    values = dict(target_id=r["target_id"], target_split=r["split_id"], target_manifest=r["dataset_manifest_hash"])
    save_json(values, pin)
    digest = source_digest(ROOT)
    target = load_target(repo, Path(conflicted["output"]), pin, digest, "new")
    clean = expand(target.snapshot.config)
    record = protocol_record(target, clean, digest, "new")
    assert len(record["models"]) == 8 and record["target_id"] == r["target_id"]
    assert record["fitted"] == r["fitted"] and not record["official_test_used"]
    td = cache_images(target.snapshot.data, tmp_path / "local")
    assert td.train_df.birads_valid.sum() == 41 and td.val_df.density_valid.sum() == 5
    save_json(dict(values, target_split="wrong"), pin)
    with pytest.raises(ValueError, match="pinned split"):
        load_target(repo, Path(conflicted["output"]), pin, digest, "new")
