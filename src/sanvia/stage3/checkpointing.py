"""The journal is the commit point. Never recover optimizer state from a progress report."""

import os
from pathlib import Path

from sanvia.stage2.stage1_artifacts import require
from sanvia.stage2b.recovery import copy_checked
from sanvia.training.checkpointing import load_checkpoint, save_checkpoint
from sanvia.utils.io import load_json, save_json, sha256_file

from .config import digest

BEST = ("birads", "density", "overall")


def select(best, scores, epoch):
    for key in BEST:
        if key not in best or scores[key] > best[key]["value"]:
            best[key] = dict(epoch=epoch, value=scores[key])
    return ["best_" + k for k in BEST if best[k]["epoch"] == epoch]


def journal(root, identity):
    path = root / "journal.json"
    if not path.exists():
        return {}
    data = load_json(path)
    require(
        data["key"] == digest(identity) and digest(data["slots"]) == data["checksum"], "Incompatible or damaged recovery journal"
    )
    for x in data["slots"].values():
        require(x["file"] == f"epoch-{x['epoch']}.pt", "Invalid checkpoint path")
    return data["slots"]


def publish(root, identity, slots):
    old = journal(root, identity)
    save_json(dict(key=digest(identity), slots=slots, checksum=digest(slots)), root / "journal.json")
    require(journal(root, identity) == slots, "Failed journal verification")
    for f in {s["file"] for s in old.values()} - {s["file"] for s in slots.values()}:
        (root / f).unlink(missing_ok=True)


def aliases(root, slots):
    for key, entry in slots.items():
        dest = root / (key + ".pt")
        tmp = dest.with_suffix(".link")
        tmp.unlink(missing_ok=True)
        os.link(root / entry["file"], tmp)
        dest.unlink(missing_ok=True)
        tmp.replace(dest)


def sync(src, dest, identity, slots):
    for name, sha in {(s["file"], s["sha256"]) for s in slots.values()}:
        copy_checked(src / name, dest / name, sha)
    publish(dest, identity, slots)


class Journal:
    def __init__(self, root, identity, remote=None):
        self.root, self.identity, self.remote = Path(root), identity, remote
        self.root.mkdir(parents=True, exist_ok=True)
        self.slots = journal(root, identity)
        if remote:
            other = journal(remote, identity)
            if other and (not self.slots or other["last"]["epoch"] > self.slots["last"]["epoch"]):
                sync(remote, root, identity, other)
                self.slots = other
        if self.slots:
            aliases(root, self.slots)

    def commit(self, state, labels, backup):
        epoch = state["epoch"]
        require(epoch > self.slots.get("last", {}).get("epoch", 0), "Cannot overwrite committed epoch")
        path = self.root / f"epoch-{epoch}.pt"
        save_checkpoint(path, dict(state, identity=self.identity))
        entry = dict(epoch=epoch, file=path.name, sha256=sha256_file(path))
        slots = dict(self.slots)
        if slots:
            slots["previous"] = slots["last"]
        slots.update(dict.fromkeys(["last", *labels], entry))
        publish(self.root, self.identity, slots)
        self.slots = slots
        aliases(self.root, slots)
        if self.remote and backup:
            sync(self.root, self.remote, self.identity, slots)

    def load(self, label="last"):
        entry = self.slots[label]
        file = self.root / entry["file"]
        require(sha256_file(file) == entry["sha256"], "Corrupt checkpoint")
        state = load_checkpoint(file)
        require(state["identity"] == self.identity and state["epoch"] == entry["epoch"], "Wrong run or checkpoint")
        return state


def completed(root, identity):
    if not (root / "complete.json").exists():
        return False
    marker = load_json(root / "complete.json")
    require(
        marker["key"] == digest(identity) and marker["files"] and marker["checksum"] == digest(marker["files"]),
        "Wrong completion record",
    )
    for name, sha in marker["files"].items():
        require(Path(name).name == name and sha256_file(root / name) == sha, "Corrupt completed artifact")
    if marker["weights"]:
        slots = journal(root, identity)
        require(all(k in slots for k in ("last", "best_birads", "best_density", "best_overall")), "Missing weights")
        for name, sha in {(s["file"], s["sha256"]) for s in slots.values()}:
            require(sha256_file(root / name) == sha, "Corrupt completed weights")
    return True


def seal(root, identity, files, weights):
    sums = {name: sha256_file(root / name) for name in files}
    save_json(
        dict(key=digest(identity), files=sums, checksum=digest(sums), weights=weights, official_test_used=False),
        root / "complete.json",
    )
