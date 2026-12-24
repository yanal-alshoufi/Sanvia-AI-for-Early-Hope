import pytest
import torch

from sanvia.stage2.publication import FILES, CompletedStore
from sanvia.stage2.runtime import Journal, boundaries
from sanvia.stage2.source_training import plan_sources
from sanvia.utils.io import load_json


def test_cadence():
    options = dict(warmup_updates=8, train_updates=64, quotas={}, replay_fraction=0, eval_every=16, checkpoint_every=8)
    for mode in ("sequential", "multi-dataset"):
        stages = plan_sources(["A", "B", "C"], options, mode, 42)
        assert sum(len(boundaries(s, options)) for _, s, _ in stages) == 27
        for _, steps, _ in stages:
            saves = boundaries(steps, options)
            assert saves[-1] == len(steps) and max(b - a for a, b in zip([0] + saves, saves)) <= 8
            assert all(i in saves for i in range(16, len(steps) + 1, 16))


def test_pointer_and_corruption(tmp_path, monkeypatch):
    from sanvia.stage2 import runtime

    stage = ("A", [("A", False, False)] * 16, ["A"])
    j = Journal(tmp_path, dict(seed=42), stage, dict(checkpoint_every=8, eval_every=16))

    def state(i):
        return dict(
            identity=j.identity, stage=j.name, step=i, history=[{}] * i, best_step=0, accumulation_pending=0, model=torch.ones(3)
        )

    j.commit(state(8))

    def broken(*args):
        raise OSError("interrupted")

    monkeypatch.setattr(runtime, "save_json", broken)
    with pytest.raises(OSError):
        j.commit(state(16))
    assert j.restore(True)["step"] == 8
    j.slots[8].write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        j.restore(True)


@pytest.mark.parametrize("kind", ["source", "target"])
def test_results_store(tmp_path, kind):
    store = CompletedStore(tmp_path / "private", tmp_path / "runtime")
    folder = store.run / "A" / "42" / "sequential" / kind
    folder.mkdir(parents=True)
    for n in FILES[kind]:
        (folder / n).write_bytes(n.encode())
    (folder / "last_checkpoint.pt").write_bytes(b"no")
    identity = dict(backbone="A", strategy="sequential")
    store.publish(folder, identity)
    dest = store.destination(folder)
    assert "last_checkpoint.pt" not in load_json(dest / "verified.json")["files"]
    assert not (dest / "last_checkpoint.pt").exists()
    fresh = CompletedStore(store.root, tmp_path / "new")
    recovered = fresh.run / folder.relative_to(store.run)
    fresh.restore(recovered, identity)
    for n in FILES[kind]:
        assert (recovered / n).read_bytes() == n.encode()
    with pytest.raises(ValueError, match="Incompatible"):
        store.read(folder, dict(identity, strategy="multi-dataset"))
    (dest / FILES[kind][0]).write_bytes(b"bad")
    with pytest.raises(ValueError, match="Changed"):
        store.read(folder, identity)


def test_target_monitoring_does_not_change_predictions(tmp_path, monkeypatch):
    from pathlib import Path

    from sanvia.clean_stage1 import training
    from sanvia.stage2.runtime import monitored
    from sanvia.stage2.synthetic import smoke_inputs

    root = Path(__file__).resolve().parents[2]
    snap = smoke_inputs(tmp_path / "fixtures", root, {})

    def run(folder):
        training.train_one(
            snap.config,
            snap.data,
            "MobileNetV3-Large",
            42,
            "test",
            folder / "saved",
            folder / "local",
            torch.device("cpu"),
            pretrained=False,
        )
        return (folder / "saved/predictions.csv").read_bytes()

    reference = run(tmp_path / "reference")
    monkeypatch.setattr(training, "RollingTrainer", monitored(training.RollingTrainer))
    assert run(tmp_path / "timed") == reference
    for i in (1, 2):
        row = load_json(tmp_path / f"timed/local/timing-{i:02d}.json")
        assert row["checkpoint_s"] > 0 and row["validation_and_scoring_s"] > 0


def test_metadata_only_size_and_storage(tmp_path):
    import runpy
    from pathlib import Path

    from sanvia.utils.io import sha256_file

    module = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/stage2_storage.py"))
    name = "manifests/png_image_manifest.csv"
    index = tmp_path / name
    index.parent.mkdir()
    index.write_text("file_size\n123\n456\n")
    meta = dict(
        config=dict(stage1_output=str(tmp_path)),
        target_review=dict(provenance=dict(stage1_artifacts={name: sha256_file(index)}, parent=dict(n_indexed_pngs=2))),
    )
    assert module["staging_bound"](meta) == 579
    assert module["estimate"](579)["full_private_copy"] < 2 * 2**30
    assert all(x >= 0 for x in module["io_trial"](tmp_path, 2**20 + 17))
    index.write_text("file_size\n123\n")
    with pytest.raises(ValueError, match="index differs"):
        module["staging_bound"](meta)


def test_reused_source_evidence_is_not_permission(tmp_path):
    from sanvia.stage2.archived_audit import reviewed_inputs
    from sanvia.utils.io import save_json, sha256_file

    root = tmp_path / "CMMD_Audit_fixture"
    report = tmp_path / "report.json"
    target = dict(audit_id="old", target_manifest="m", target_split="s")
    save_json(
        dict(
            **target,
            official_test_used=False,
            config=dict(sources={"A": {}}, enabled_sources=["A"], accepted_audit="old", training_scope="full"),
        ),
        report,
    )
    record = root / "SANVIA_ACCEPTED_AUDIT_fixture.json"
    save_json(
        dict(
            **target,
            decision="accepted_for_source_pilot",
            full_run_authorized=False,
            official_vindr_test_used=False,
            audit_issues=0,
            similarity_review={"pending": 0},
            source_review_id="sealed",
            report_path=report.name,
            sha256={report.name: sha256_file(report)},
        ),
        record,
    )
    pin = sha256_file(record)
    assert reviewed_inputs(tmp_path, pin) == dict(sources={"A": {}}, source_review_id="sealed", reviewed_source_sha256=pin)
    report.write_text("changed")
    with pytest.raises(ValueError, match="Changed prior"):
        reviewed_inputs(tmp_path, pin)
