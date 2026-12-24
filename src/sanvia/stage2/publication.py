"""Verified, opt-in publication of completed arms to a private store."""

import shutil
from pathlib import Path

from sanvia.stage2.stage1_artifacts import require
from sanvia.utils.io import load_json, save_json, sha256_file

# Never accept a path, glob or executable checkpoint from a stored index.
FILES = {
    "source": (
        "source_adapted_backbone.pt",
        "source_adapted_backbone_metadata.json",
        "source_timings.json",
        "source_history.csv",
        "actual_budget.json",
        "budget.csv",
        "forgetting_matrix.csv",
        "forgetting.json",
        "completed.json",
    ),
    "target": (
        "vindr_best_model.pt",
        "vindr_model_metadata.json",
        "training_history.csv",
        "target_timings.json",
        "validation_predictions.csv",
        "target_summary.json",
        "target_complete.json",
    ),
}
RESERVE = 256 * 2**20


def _copy(src, dst, hashes):
    dst.mkdir(parents=True, exist_ok=True)
    for name in FILES[src.name]:
        original, final = src / name, dst / name
        require(not original.is_symlink() and original.is_file() and not final.is_symlink(), "Unsafe artifact path")
        if final.exists():
            require(sha256_file(final) == hashes[name], "Conflicting existing result")
            continue
        tmp = dst / (name + ".partial")
        require(not tmp.is_symlink(), "Unsafe partial result")
        require(
            shutil.disk_usage(dst).free >= RESERVE + original.stat().st_size,
            "Low storage. Keep the local run and retry publication.",
        )
        shutil.copyfile(original, tmp)
        require(sha256_file(tmp) == hashes[name], "Result copy failed verification")
        tmp.replace(final)
        require(sha256_file(final) == hashes[name], "Published result changed")


class CompletedStore:
    """The destination must be private. A missing receipt is never a completed run."""

    def __init__(self, root, run):
        self.root = Path(root).resolve()
        self.run = run.resolve()
        require(not self.root.is_relative_to(self.run) and not self.run.is_relative_to(self.root), "Use a separate results store")

    def destination(self, folder):
        path = self.root / folder.resolve().relative_to(self.run)
        require(path.resolve() == path, "Symlinked publication directory")
        return path

    def read(self, folder, identity):
        dest = self.destination(folder)
        receipt = dest / "verified.json"
        if not receipt.exists():
            return None
        r = load_json(receipt)
        require(r["identity"] == identity and set(r["files"]) == set(FILES[folder.name]), "Incompatible publication")
        for name, digest in r["files"].items():
            require(not (dest / name).is_symlink() and sha256_file(dest / name) == digest, "Changed private result")
        return r

    def publish(self, folder, identity):
        dest = self.destination(folder)
        item = dict(identity=identity, files={n: sha256_file(folder / n) for n in FILES[folder.name]})
        existing = self.read(folder, identity)
        if existing:
            require(existing == item, "Local and published results differ")
            return
        _copy(folder, dest, item["files"])
        save_json(item, dest / "verified.json")
        require(self.read(folder, identity) == item, "Publication verification failed")
        print("Verified private copy", identity["backbone"], identity["strategy"], folder.name, flush=True)

    def restore(self, folder, identity):
        if (folder / FILES[folder.name][-1]).exists():
            return
        record = self.read(folder, identity)
        if record:
            _copy(self.destination(folder), folder, record["files"])
            print("Recovered completed", identity["backbone"], identity["strategy"], folder.name, flush=True)
