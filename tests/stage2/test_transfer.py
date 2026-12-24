"""Three-backbone integration using synthetic inputs, with no network or clinical records."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torchvision
from torch import nn

from sanvia.data.age_processing import AgeProcessor
from sanvia.stage2.cli import smoke_config
from sanvia.stage2.pipeline import Benchmark, configuration
from sanvia.stage2.portable import handoff_classifiers, load_classifier, package
from sanvia.stage2.publication import CompletedStore
from sanvia.stage2.references import BACKBONES, validate_predictions
from sanvia.utils.io import load_json, sha256_file

ROOT = Path(__file__).resolve().parents[2]


class SmallEncoder(nn.Module):
    """Match the three torchvision classifier replacement APIs."""

    def __init__(self, dim):
        super().__init__()
        self.stem = nn.Linear(3, dim)
        self.classifier = nn.Sequential(nn.Identity())
        self.head = nn.Identity()
        self.fc = nn.Identity()

    def forward(self, x):
        return self.fc(self.head(self.classifier(self.stem(x.mean(dim=(2, 3))))))


@pytest.mark.parametrize(
    "override",
    [
        dict(seeds=[42, 123]),
        dict(seeds=[2026]),
        dict(backbones=["ResNet50"]),
        dict(mode="full", selection=dict(bootstrap_iterations=0)),
        dict(mode="pilot", strategies=["sequential"]),
    ],
)
def test_fixed_design(override):
    with pytest.raises(ValueError):
        configuration(ROOT, override)


def test_nine_results_and_classifier_recovery(tmp_path, monkeypatch):
    for model, dim in [("convnext_tiny", 768), ("swin_v2_t", 768), ("resnet50", 2048)]:
        monkeypatch.setattr(torchvision.models, model, lambda weights, width=dim: SmallEncoder(width))
    cfg = dict(smoke_config(tmp_path), clean_smoke=True, selection=dict(bootstrap_iterations=2000))
    bench = Benchmark(ROOT, cfg)
    bench.store = CompletedStore(tmp_path / "private_backup", bench.out)
    td = bench.snapshot.data
    td.age_enabled = True
    td.age_processor = AgeProcessor().fit(np.array([40.0, 50.0]))
    for frame in [td.train_df, td.val_df]:
        frame["age"] = 45.0
    assert [x["experiment"] for x in bench.plan()] == [f"EXP-{i:02d}" for i in range(1, 10)]
    out = bench.execute("run-all")
    assert len(list(out.glob("*/*/*/source/completed.json"))) == 6
    for folder in out.glob("*/*/*/source"):
        meta = load_json(folder / "source_adapted_backbone_metadata.json")
        assert meta["selected_by"] == "stage_end"
        key = "joint" if folder.parent.name == "multi-dataset" else "INbreast"
        receipt = meta["transfer_stages"][key]
        assert receipt == load_json(folder / key / "transfer.json")
        last = torch.load(folder / key / receipt["file"], weights_only=False, map_location="cpu")
        exported = torch.load(folder / "source_adapted_backbone.pt", weights_only=True, map_location="cpu")
        assert set(exported) == {k.removeprefix("backbone.") for k in last["model"] if k.startswith("backbone.")}
        assert all(torch.equal(t, last["model"]["backbone." + k]) for k, t in exported.items())
    rows = [load_json(p) for p in out.glob("*/*/*/target/target_summary.json")]
    assert len(rows) == 9 and all(r["seed"] == 42 for r in rows)
    assert len(list(bench.store.root.rglob("verified.json"))) == 12
    example = out / BACKBONES[0] / "42" / "sequential"
    original = sha256_file(example / "target/vindr_best_model.pt")
    example.rename(tmp_path / "simulated_old_session")
    bench.execute("run-all")
    assert sha256_file(example / "target/vindr_best_model.pt") == original
    assert not any(example.rglob("last_checkpoint.pt"))
    assert not (example / "target/learning_curves.png").exists()
    before = {p: p.stat().st_mtime_ns for p in out.glob("*/*/*/target/vindr_best_model.pt")}
    bench.execute("run-all")
    assert all(p.stat().st_mtime_ns == stamp for p, stamp in before.items())
    report = load_json(out / "comparison/selection_report.json")
    assert len(pd.read_csv(out / "comparison/paired_differences.csv")) == 9
    assert "NA" in (out / "comparison/comparison.csv").read_text()
    assert report["seed_variability"] == "not estimable"
    for row in rows:
        validate_predictions(td, Path(row["directory"]) / "validation_predictions.csv", row["validation"])
    with pytest.raises(ValueError, match="full"):
        handoff_classifiers(rows, report, bench.snapshot, tmp_path / "blocked", bench.device)
    verify_clean_archive(bench.snapshot, rows, tmp_path)
    # Exercise the full-only path on synthetic records in isolation.
    report.update(mode="full", eligible_for_handoff=True)
    for row in rows:
        row["mode"] = "full"
        row["identity"]["mode"] = "full"
    for name in BACKBONES:
        report["decisions"][name]["strategy"] = "sequential"
    dest = tmp_path / "packages"
    choices = handoff_classifiers(rows, report, bench.snapshot, dest, bench.device)
    assert len(choices) == 3 and load_json(dest / "manifest.json")["complete"]
    for name, choice in choices.items():
        path = dest / choice["file"]
        model, meta = load_classifier(path, choice["sha256"])
        assert meta["age_enabled"] and meta["spec"]["name"] == name
        logits = model(torch.zeros(1, 2, 3, 64, 64), torch.zeros(1, 2))
        assert logits["birads"].shape == (1, 5) and logits["density"].shape == (1, 4)
        assert meta["strategy"] == "sequential" and not meta["official_test_used"]
    from zipfile import ZipFile

    from sanvia.stage2.portable import download_bundle

    archive, checksum = download_bundle(dest)
    assert sha256_file(archive) == checksum
    import runpy

    verify = runpy.run_path(str(ROOT / "scripts/verify_stage3.py"))["verify"]
    verify(archive, checksum)
    with pytest.raises(ValueError, match="ZIP checksum"):
        verify(archive, "0" * 64)
    with ZipFile(archive) as z:
        assert len([v for v in z.namelist() if v.endswith(".sanvia") and v.count("/") == 1]) == 3
        assert not any("predictions" in v for v in z.namelist())
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        load_classifier(path, choice["sha256"])
    base = next(r for r in rows if r["strategy"] == "imagenet")
    folder = Path(base["directory"])
    recovery = tmp_path / "recovery"
    f = recovery / base["backbone"] / "42" / "best.pt"
    f.parent.mkdir(parents=True)
    torch.save(
        dict(
            model_state_dict=torch.load(folder / "vindr_best_model.pt", weights_only=True),
            epoch=base["best_epoch"],
            best_score=base["best_score"],
        ),
        f,
    )
    base.update(
        archived=True, archive_checkpoint_sha256=sha256_file(f), prediction_file=str(folder / "validation_predictions.csv")
    )
    base.pop("model_sha256")
    report["decisions"][base["backbone"]]["strategy"] = "imagenet"
    partial = tmp_path / "partial"
    results = handoff_classifiers(rows, report, bench.snapshot, partial, bench.device)
    assert results[base["backbone"]]["status"] == "BLOCKED"
    assert not load_json(partial / "manifest.json")["complete"]
    partial_zip, partial_digest = download_bundle(partial)
    with pytest.raises(ValueError, match="Partial bundle"):
        verify(partial_zip, partial_digest)
    with ZipFile(partial_zip) as z:
        assert all(any(f"/{name}-42-" in v and v.endswith(".sanvia") for v in z.namelist()) for name in BACKBONES)
    assert package(base, bench.snapshot, partial, bench.device, recovery)["status"] == "VERIFIED"
    f.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="Unmatched"):
        package(base, bench.snapshot, tmp_path / "other", bench.device, recovery)
    folder.joinpath("vindr_best_model.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="target changed"):
        bench.execute("run-all")


def test_colab_defaults():
    import json

    nb = json.loads((ROOT / "notebooks/Sanvia_Stage2_Clean_Transfer.ipynb").read_text())
    sources = []
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert not cell["outputs"] and cell["execution_count"] is None
            sources.append("".join(cell["source"]))
            compile(sources[-1], "<notebook>", "exec")
    code = "\n".join(sources)
    assert 'MODE = "CHECK"' in code and "START_TRAINING = False" in code
    assert "files.download(str(bundle))" in code


def verify_clean_archive(snapshot, rows, tmp_path):
    import shutil
    from dataclasses import replace
    from types import SimpleNamespace

    from sanvia.clean_stage1.protocol import NAMES, SEEDS, protocol_record
    from sanvia.models.backbone_factory import get_backbone_spec
    from sanvia.stage2.references import PIN, PIN_CODE, check_archive, reference_row
    from sanvia.stage2.target_integrity import _fitted
    from sanvia.utils.config import config_hash
    from sanvia.utils.io import save_json

    td = snapshot.data
    td.extras["verified_png_hashes"] = {
        p: sha256_file(Path(p)) for df in (td.train_df, td.val_df) for view in ("cc", "mlo") for p in df[view + "_image_path"]
    }
    target = SimpleNamespace(
        snapshot=replace(snapshot, selected=["EfficientNetV2-S", "ResNet50"]),
        review=dict(target_id="synthetic", fitted=_fitted(td), summary={"retained": {}}),
    )
    protocol = protocol_record(target, snapshot.config, PIN_CODE, PIN)
    key = config_hash(protocol, 64)
    root = tmp_path / key
    root.mkdir()
    save_json(protocol, root / "protocol.json")
    pins = {}
    for row in rows:
        if row["strategy"] != "imagenet":
            continue
        name = row["backbone"]
        spec = get_backbone_spec(snapshot.config, name)
        src = Path(row["directory"])
        dest = root / name / "42"
        dest.mkdir(parents=True)
        init = dict(weights=f"{spec.weights_enum}.{spec.weights_name}", tensor_sha256="a" * 64)
        identity = dict(
            dataset_id=td.dataset_id,
            split_id=td.split_id,
            dataset_manifest_hash=td.dataset_manifest_hash,
            backbone_name=name,
            config_hash=key,
            seed=42,
            initialization=init,
        )
        save_json(init, dest / "imagenet_initialization.json")
        save_json(
            dict(
                row,
                identity=identity,
                protocol=key,
                official_test_used=False,
                gap=row["train_val_f1_gap"],
                best_local_sha256="b" * 64,
            ),
            dest / "metrics.json",
        )
        shutil.copyfile(src / "training_history.csv", dest / "history.csv")
        shutil.copyfile(src / "validation_predictions.csv", dest / "predictions.csv")
        save_json(dict(protocol=key, files={f.name: sha256_file(f) for f in dest.iterdir()}), dest / "complete.json")
        pins[name, 42] = sha256_file(dest / "complete.json")
    path = root / "selection.json"
    save_json(
        dict(
            protocol=key,
            manifest=td.dataset_manifest_hash,
            split=td.split_id,
            status="complete",
            official_test_used=False,
            selected=list(BACKBONES[:2]),
            runs=[dict(model=m, seed=s, completion_sha256=pins.get((m, s), "c" * 64)) for m in NAMES for s in SEEDS],
        ),
        path,
    )
    digest = sha256_file(path)
    refs = check_archive(target, snapshot, root, digest)
    assert set(refs) == set(BACKBONES)
    for row in rows:
        if row["strategy"] == "imagenet":
            imported = reference_row(root, refs[row["backbone"]], snapshot, row["identity"])
            assert row["protocol"] == imported["protocol"]
    with pytest.raises(ValueError, match="selection digest"):
        check_archive(target, snapshot, root, "0" * 64)
    (dest / "predictions.csv").write_bytes(b"bad")
    with pytest.raises(ValueError, match="result changed"):
        check_archive(target, snapshot, root, digest)
