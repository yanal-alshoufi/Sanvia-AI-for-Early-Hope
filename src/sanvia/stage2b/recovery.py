"""Single-writer, checksum-verified, boundary-only local and private journals."""

import shutil
import time
from pathlib import Path

from sanvia.stage2.stage1_artifacts import require
from sanvia.training.checkpointing import load_checkpoint, save_checkpoint
from sanvia.utils.config import config_hash
from sanvia.utils.io import load_json, save_json, sha256_file


def copy_checked(src: Path, dest: Path, digest: str):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and sha256_file(dest) == digest:
        return
    tmp = dest.with_suffix(dest.suffix + ".partial")
    shutil.copyfile(src, tmp)
    require(sha256_file(tmp) == digest, "Private copy failed checksum")
    tmp.replace(dest)
    require(sha256_file(dest) == digest, "Published copy failed checksum")


class Run:
    def __init__(self, base, identity, mirror=None, resume=True):
        self.identity = identity
        self.key = config_hash(identity, 64)
        self.root = Path(base) / self.key
        self.remote = Path(mirror) / self.key if mirror else None
        self.dirs = [self.root] + ([self.remote] if self.remote else [])
        self.record = dict(identity=identity, status="PENDING", durable={}, source_updates=0, target_epochs=0)
        for folder in reversed(self.dirs):
            p = folder / "status.json"
            if p.exists():
                saved = load_json(p)
                require(resume and saved["identity"] == identity, "Existing run. Resume or change repetition")
                self.record = saved
        for folder in self.dirs:
            require(folder.resolve() == folder.absolute(), "Unsafe run directory")
            if not resume:
                require(not folder.exists() or not any(folder.iterdir()), "Existing run, change repetition")
        self.root.mkdir(parents=True, exist_ok=True)

    def update(self, status, **fields):
        self.record.update(status=status, **fields)
        for root in self.dirs:
            save_json(self.record, root / "status.json")

    def index(self, root, part):
        path = root / part / "journal.json"
        if not path.exists():
            return {}
        doc = load_json(path)
        require(
            doc["identity"] == self.identity and doc["part"] == part and doc["hash"] == config_hash(doc["slots"], 64),
            "Incompatible journal",
        )
        return doc["slots"]

    def publish(self, root, part, entry, labels):
        slots = self.index(root, part)
        old = {v["file"] for v in slots.values()}
        if "latest" in slots and slots["latest"]["step"] < entry["step"]:
            slots["previous"] = slots["latest"]
        slots.update(dict.fromkeys(["latest", *labels], entry))
        path = root / part / "journal.json"
        save_json(dict(identity=self.identity, part=part, slots=slots, hash=config_hash(slots, 64)), path)
        require(self.index(root, part) == slots, "Uncommitted journal")
        for name in old - {v["file"] for v in slots.values()}:
            require(Path(name).name == name and name.endswith(".pt"), "Unsafe checkpoint path")
            (path.parent / name).unlink(missing_ok=True)

    def commit(self, part, step, state, labels=()):
        start = time.perf_counter()
        require(step > self.index(self.root, part).get("latest", {}).get("step", 0), "Refusing to overwrite a committed boundary")
        path = self.root / part / f"state-{step}.pt"
        save_checkpoint(path, dict(key=self.key, part=part, step=step, state=state, accumulation_pending=0))
        entry = dict(step=step, file=path.name, sha256=sha256_file(path), bytes=path.stat().st_size)
        self.publish(self.root, part, entry, labels)
        local = time.perf_counter() - start
        start = time.perf_counter()
        if self.remote:
            copy_checked(path, self.remote / part / path.name, entry["sha256"])
            self.publish(self.remote, part, entry, labels)
            self.record["durable"][part] = step
        times = dict(step=step, local_s=local, backup_s=time.perf_counter() - start if self.remote else 0, bytes=entry["bytes"])
        save_json(times, path.parent / f"time-{step}.json")
        if self.remote:
            save_json(times, self.remote / part / f"time-{step}.json")
        return times

    def restore(self, part, slot="latest"):
        choices = []
        for root in self.dirs:
            slots = self.index(root, part)
            if slot in slots:
                choices.append((slots[slot], root))
        if not choices:
            require(not self.record.get(part + "_updates" if part == "source" else "target_epochs"), "Missing recovery journal")
            return None
        for entry, root in sorted(choices, key=lambda x: -x[0]["step"]):
            name = entry["file"]
            require(name == f"state-{entry['step']}.pt", "Unsafe journal filename")
            path = root / part / name
            if not path.exists() or sha256_file(path) != entry["sha256"]:
                continue
            if slot == "latest" and self.remote:
                # Finish any interrupted publication before the next update.
                for dest in self.dirs:
                    if dest != root:
                        other = self.index(dest, part)
                        require(
                            other.get("latest", {}).get("step", 0) <= entry["step"],
                            "Newer recovery is corrupt. Inspect previous slot.",
                        )
                        copy_checked(path, dest / part / name, entry["sha256"])
                        labels = [k for k, v in self.index(root, part).items() if v == entry and k != "latest"]
                        self.publish(dest, part, entry, labels)
                self.record["durable"][part] = entry["step"]
            obj = load_checkpoint(path)
            require(
                obj["key"] == self.key
                and obj["part"] == part
                and obj["step"] == entry["step"]
                and obj["accumulation_pending"] == 0,
                "Wrong checkpoint",
            )
            return obj
        raise ValueError("Corrupted recovery. Inspect previous slot before rollback.")

    def seal(self, part, files):
        manifest = {f: sha256_file(self.root / part / f) for f in files}
        for root in self.dirs:
            if root != self.root:
                for f, digest in manifest.items():
                    copy_checked(self.root / part / f, root / part / f, digest)
            save_json(dict(key=self.key, files=manifest), root / part / "complete.json")
        self.complete(part)

    def complete(self, part):
        docs = [load_json(r / part / "complete.json") for r in self.dirs if (r / part / "complete.json").is_file()]
        if not docs:
            require(self.record["status"] not in ("VERIFIED", "EXPORTED"), "Missing verified artifacts")
            return False
        require(all(doc == docs[0] and doc["key"] == self.key for doc in docs), "Completion conflict")
        expected = {
            "source": {"encoder.pt", "encoder_metadata.json", "source.json"},
            "target": {"classifier.pt", "predictions.csv", "summary.json"},
        }
        require(set(docs[0]["files"]) == expected[part], "Incomplete artifact inventory")
        for f, digest in docs[0]["files"].items():
            require(Path(f).name == f, "Unsafe artifact")
            files = [root / part / f for root in self.dirs]
            existing = [p for p in files if p.exists()]
            require(existing and all(sha256_file(p) == digest for p in existing), "Completed artifact changed")
            for p in files:
                if not p.exists():
                    copy_checked(existing[0], p, digest)
        for root in self.dirs:
            if not (root / part / "complete.json").exists():
                save_json(docs[0], root / part / "complete.json")
        return True


def status(base):
    return [load_json(p) for p in sorted(Path(base).rglob("status.json"))] if Path(base).exists() else []
