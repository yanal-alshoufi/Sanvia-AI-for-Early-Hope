"""Private review of dHash candidates from a saved source audit. Never saves a projection."""

from __future__ import annotations

import csv
import hashlib
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from filelock import FileLock
from PIL import Image
from scipy.ndimage import binary_erosion, gaussian_filter

from sanvia.stage2.preprocessing import pixels
from sanvia.stage2.source_pairs import HASHES, METHOD, TARGET, decision_file, enumerate_pairs, exact, test_member, validate_vote
from sanvia.stage2.stage1_artifacts import development_path, local_path, require
from sanvia.utils.config import config_hash
from sanvia.utils.io import load_json, save_json

SIDE = 192


def thumbnail(x):
    """Estimate background at the border, crop the foreground and standardize display contrast."""
    image = np.asarray(Image.fromarray(x).resize((384, 384), Image.Resampling.BILINEAR), dtype=np.float64)
    border = np.concatenate((image[0], image[-1], image[:, 0], image[:, -1]))
    background = np.median(border)
    image = np.abs(image - background)
    high = np.percentile(image, 99.5)
    if not np.isfinite(high) or high <= 0:
        return None
    image = np.clip(image / high, 0, 1)
    yy, xx = np.where(image > 0.05)
    if len(xx) < 256:
        return None
    top, bottom = np.percentile(yy, [0.5, 99.5]).astype(int)
    left, right = np.percentile(xx, [0.5, 99.5]).astype(int)
    if bottom - top < 8 or right - left < 8:
        return None
    crop = image[top : bottom + 1, left : right + 1].astype(np.float32)
    return np.asarray(Image.fromarray(crop).resize((SIDE, SIDE), Image.Resampling.BILINEAR), dtype=np.float64)


def compare(left, right):
    """Compute Gaussian local SSIM and centered NCC on a common foreground in two orientations."""
    if left is None or right is None:
        return None
    scores = []
    for flip, b in [(False, right), (True, right[:, ::-1])]:
        a = left
        shared = (a > 0.05) & (b > 0.05)
        mask = binary_erosion(shared, iterations=5, border_value=0)
        if mask.sum() < 0.05 * mask.size:
            continue
        u, v = a[mask], b[mask]
        u = u - u.mean()
        v = v - v.mean()
        norm = np.sqrt((u * u).sum() * (v * v).sum())
        if norm < 1e-9:
            continue
        ncc = (u * v).sum() / norm

        def smooth(x):
            return gaussian_filter(x, 1.5, truncate=3.0)

        m, n = smooth(a), smooth(b)
        cov = smooth(a * b) - m * n
        variance = np.maximum(smooth(a * a) - m * m, 0) + np.maximum(smooth(b * b) - n * n, 0)
        ssim = ((2 * m * n + 0.01**2) * (2 * cov + 0.03**2)) / ((m * m + n * n + 0.01**2) * (variance + 0.03**2))
        scores.append(
            dict(
                ncc=round(float(np.clip(ncc, -1, 1)), 8),
                ssim=round(float(np.clip(ssim[mask].mean(), -1, 1)), 8),
                support=round(float(mask.mean()), 6),
                mirrored=flip,
            )
        )
    return max(scores, key=lambda r: r["ncc"] + r["ssim"], default=None)


def _read_manifest(folder, name, version):
    paths = [p for p in [folder / "dataset_manifest.json", folder / "candidate_manifest.json"] if p.is_file()]
    require(len(paths) == 1, "Expected one source manifest per collection in the selected audit")
    manifest = load_json(paths[0])
    fingerprint = manifest.pop("fingerprint")
    require(
        config_hash(manifest, 64) == fingerprint and manifest["dataset"] == name and manifest["version"] == version,
        "Saved source manifest or release changed",
    )
    inventory = manifest["file_inventory"]
    for key, row in inventory.items():
        require(
            key == row["image"]
            and all(
                re.fullmatch("[0-9a-f]{" + str(length) + "}", row.get(field, ""))
                for field, length in zip(HASHES, (64, 64, 16), strict=True)
            ),
            "Incomplete saved image evidence",
        )
    return inventory, fingerprint


def _review_path(cfg, ref, dev, partitions):
    name = ref["dataset"]
    if name == TARGET:
        rel = ref["image"]
        require(
            rel in dev and partitions.get(rel) in {"train", "validation"} and dev[rel]["sha256"] == ref["sha256"],
            "Only reviewed development images may be opened",
        )
        return development_path(Path(cfg["vindr_images"]), dict(relative_path=rel, partition=partitions[rel]))
    require(ref["partition"] in {"train", "unspecified"}, "Test images cannot be reviewed")
    source = cfg["sources"][name]
    root = Path(source["root"]).resolve()
    path = local_path(root, ref["path"])
    directory = local_path(root, source["image_dir"])
    target_root = Path(cfg["vindr_images"]).resolve()
    require(
        path.is_relative_to(directory)
        and path == root / ref["path"]
        and not path.is_relative_to(target_root)
        and path.suffix.lower() in {".jpg", ".jpeg", ".png"},
        "Unsafe review path",
    )
    return path


class SourceReview:
    def __init__(self, bench, audit_key):
        cfg = self.cfg = bench.cfg
        require(
            bench.mode == "audit" and not cfg.get("synthetic") and bench.target, "Review requires AUDIT and a verified target"
        )
        bench.target.verify(cfg["accepted_target"])
        require(isinstance(audit_key, str) and re.fullmatch("[0-9a-f]{24}", audit_key), "Select a saved audit directory ID")
        root = Path(cfg["output"]).resolve()
        folder = root / "audits" / audit_key
        require(folder == folder.resolve() and (folder / "report.md").is_file(), "Incomplete saved audit")
        self.dev = bench.target.development
        with (folder / "vindr_development_integrity.csv").open(newline="", encoding="utf-8-sig") as f:
            saved = {r["file"]: tuple(r[k] for k in HASHES) for r in csv.DictReader(f)}
        require(saved == {k: tuple(v[h] for h in HASHES) for k, v in self.dev.items()}, "Audit target inventory changed")
        with (bench.target.directory / "final_sample_manifest.csv").open(newline="", encoding="utf-8-sig") as f:
            self.partitions = {
                r[v + "_image_relpath"]: r["final_split"]
                for r in csv.DictReader(f)
                if r["final_split"] in {"train", "validation"}
                for v in ("cc", "mlo")
            }
        require(set(self.partitions) == set(self.dev), "Development membership changed")
        self.active = {
            rel
            for frame in (bench.snapshot.data.train_df, bench.snapshot.data.val_df)
            for col in ("cc_image_relpath", "mlo_image_relpath")
            for rel in frame[col]
        }
        self.sources = {}
        fingerprints = {}
        for name in cfg["enabled_sources"]:
            src = cfg["sources"][name]
            require(src.get("layout") in {"jpeg", "png"}, "Review requires audited raster inventories")
            self.sources[name], fingerprints[name] = _read_manifest(folder / name, name, src["version"])
        self.context = dict(target_id=cfg["accepted_target"], base_audit=audit_key, method=METHOD, manifests=fingerprints)
        self.folder = root / "source_reviews" / config_hash(self.context, 64)
        require(self.folder.resolve() == self.folder, "Unsafe review folder")
        self.folder.mkdir(parents=True, exist_ok=True)
        self.lock = FileLock(self.folder / ".lock", timeout=0)
        self.pairs = enumerate_pairs(self.sources, self.dev)
        self.viewed = set()
        self.votes = {}
        self.scores = {}
        with self.lock:
            self._load()
            dest = self.folder / "candidates.json"
            evidence = dict(**self.context, pairs=self.pairs)
            if dest.exists():
                require(load_json(dest) == evidence, "Candidate membership changed")
            else:
                save_json(evidence, dest)

    def _load(self):
        for field in ("scores", "votes"):
            path = self.folder / (field + ".json")
            if path.exists():
                data = load_json(path)
                check = data.pop("checksum")
                require(
                    config_hash(data, 64) == check
                    and data["context"] == self.context
                    and data[field].keys() <= self.pairs.keys(),
                    "Stale or damaged review evidence",
                )
                setattr(self, field, data[field])
        for key, vote in self.votes.items():
            validate_vote(vote)
            require(vote["pair"] == self.pairs[key] and vote["scores"] == self.scores.get(key), "Review evidence mismatch")

    def _save(self, field):
        data = {"context": self.context, field: getattr(self, field)}
        save_json(dict(data, checksum=config_hash(data, 64)), self.folder / (field + ".json"))

    def _pixels(self, r):
        path = _review_path(self.cfg, r, self.dev, self.partitions)
        content = path.read_bytes()
        require(hashlib.sha256(content).hexdigest() == r["sha256"], "Review image changed. Stop and audit the source.")
        return pixels(path, content)[0]

    def _priority(self, pair):
        for r in pair:
            if r["dataset"] == TARGET:
                active = r["image"] in self.active
            else:
                row = self.sources[r["dataset"]][r["image"]]
                active = not row["quarantine"] and row["partition"] != "test"
            if not active:
                return 2 if pair[0]["dataset"] == pair[1]["dataset"] else 3
        return 0 if any(r["dataset"] == TARGET and self.partitions[r["image"]] == "validation" for r in pair) else 1

    def table(self):
        records = []
        for key, pair in self.pairs.items():
            a, b = pair
            status = (
                "exact"
                if exact(pair)
                else self.votes.get(key, {}).get("decision")
                or (
                    "test_hold"
                    if test_member(pair)
                    else "unscored"
                    if key not in self.scores
                    else "review"
                    if self.scores[key]
                    else "insufficient"
                )
            )
            scores = self.scores.get(key) or {}
            records.append(
                dict(
                    pair_id=key,
                    first=a["dataset"],
                    second=b["dataset"],
                    priority=self._priority(pair),
                    status=status,
                    ssim=scores.get("ssim"),
                    ncc=scores.get("ncc"),
                    support=scores.get("support"),
                    mirrored=scores.get("mirrored"),
                )
            )
        cols = ["pair_id", "first", "second", "priority", "status", "ssim", "ncc", "support", "mirrored"]
        return pd.DataFrame(records, columns=cols).sort_values(
            ["priority", "ssim", "ncc", "pair_id"], ascending=[True, False, False, True]
        )

    def score(self, priority_only=False):
        """Resume across sessions. Recheck bytes on display and in the new audit, even for saved scores."""
        with self.lock:
            self._load()
            queue = self.table()
            queue = queue[(queue.status == "unscored") & ((queue.priority <= 1) if priority_only else True)]
            keys = queue.pair_id.tolist()
            seen = {}
            for k in keys:
                for r in self.pairs[k]:
                    seen[(r["dataset"], r["image"])] = r
            print("New comparisons", len(keys), "unique files", len(seen), "previously scored", len(self.scores), flush=True)
            # Process by digest to keep the two images of each pair in the same batch.
            keys.sort(key=lambda k: self.pairs[k][0]["difference_hash"])
            features = {}
            remaining = Counter((r["dataset"], r["image"]) for k in keys for r in self.pairs[k])
            with ThreadPoolExecutor(max_workers=self.cfg["source_workers"]) as pool:
                for offset in range(0, len(keys), 32):
                    batch = keys[offset : offset + 32]
                    needed = sorted({(r["dataset"], r["image"]) for k in batch for r in self.pairs[k]} - features.keys())
                    for name, feature in zip(needed, pool.map(lambda i: thumbnail(self._pixels(seen[i])), needed), strict=True):
                        features[name] = feature
                    for k in batch:
                        ids = [(r["dataset"], r["image"]) for r in self.pairs[k]]
                        self.scores[k] = compare(*(features[i] for i in ids))
                        for i in ids:
                            remaining[i] -= 1
                            if not remaining[i]:
                                del features[i]
                    self._save("scores")
                    print("Scored", offset + len(batch), "/", len(keys), flush=True)
            frame = self.table()
            frame.to_csv(self.folder / "queue.csv", index=False)
            return frame

    def show(self, key):
        import matplotlib.pyplot as plt

        self.viewed.discard(key)

        pair = self.pairs[key]
        require(not exact(pair) and not test_member(pair), "Exact or test record. Do not open.")
        images = [self._pixels(r) for r in pair]
        scores = compare(*(thumbnail(x) for x in images))
        prior = self.scores.get(key)
        # Permit only numerical roundoff on different CPU builds. Both original byte hashes
        # were just required, and only the recorded evidence goes into a decision.
        matches = prior is None and scores is None
        if prior and scores:
            matches = prior["mirrored"] == scores["mirrored"] and all(
                abs(prior[k] - scores[k]) <= 1e-5 for k in ("ssim", "ncc", "support")
            )
        require(key in self.scores and matches, "Score changed or missing. Check evidence.")
        fig, axes = plt.subplots(1, 2, figsize=(13, 9))
        for ax, r, x in zip(axes, pair, images, strict=True):
            ax.imshow(x, cmap="gray")
            ax.set_title(r["dataset"])
            ax.axis("off")
        fig.tight_layout()
        plt.show()
        plt.close(fig)
        self.viewed.add(key)
        print(key[:12], scores)

    def decide(self, key, decision, reviewer, reason):
        pair = self.pairs[key]
        with self.lock:
            self._load()
            require(key not in self.votes, "Already decided. Use a new review for corrections.")
            vote = dict(
                pair=pair,
                decision=decision,
                reviewer=reviewer.strip(),
                reason=reason.strip(),
                time=datetime.now(timezone.utc).isoformat(),
                scores=self.scores.get(key),
                viewed=key in self.viewed,
            )
            validate_vote(vote)
            self.votes[key] = vote
            self._save("votes")

    def seal(self):
        with self.lock:
            self._load()
            require(self.votes, "No decisions to seal")
            data = dict(**self.context, votes=self.votes)
            pin = config_hash(data, 64)
            dest = decision_file(self.cfg["output"], pin)
            require(not dest.exists() or load_json(dest) == data, "Conflicting private review")
            if not dest.exists():
                save_json(data, dest)
            print("Recorded decisions", len(self.votes), "No audit or training authorized.")
            return pin

    def cmmd_template(self):
        """Blank correspondence worksheet only. Never derive supervision from clinical labels."""
        path = self.folder / "cmmd_unverified_template.csv"
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["patient_id", "file", "sha256", "laterality", "view", "evidence"])
            for row in self.sources["CMMD"].values():
                writer.writerow([row["original_patient"], Path(row["path"]).name, row["sha256"], "", "", ""])
        return path

    def panel(self, reviewer, priority_only=False):
        """One explicit human choice per pair. Skip leaves the candidate pending."""
        import ipywidgets as w
        from IPython.display import display

        require(reviewer.strip(), "Provide a private reviewer code")
        frame = self.table()
        if priority_only:
            frame = frame[frame.priority <= 1]
        keys = frame.loc[frame.status.isin(["review", "insufficient"]), "pair_id"].tolist()
        if not keys:
            print("No scored pairs pending in this queue. Check the full table for unresolved candidates.")
            return
        step = w.BoundedIntText(value=1, min=1, max=len(keys), description="Pair")
        view = w.Output()
        note = w.Text(description="Evidence", placeholder="What distinguishes these images?")
        status = w.Label()
        different = w.Button(description="Distinct | مختلفة", disabled=True)
        hold = w.Button(description="Hold | عزل", disabled=True)
        skip = w.Button(description="Skip | تأجيل")
        current = [None]

        def render(*_):
            current[0] = None
            different.disabled = hold.disabled = True
            key = keys[step.value - 1]
            status.value = f"{step.value} / {len(keys)}   {key[:12]}"
            note.value = ""
            view.clear_output(wait=True)
            with view:
                if key in self.votes:
                    print("Already saved", self.votes[key]["decision"])
                    return
                self.show(key)
            if key in self.viewed:
                current[0] = key
                different.disabled = self.scores[key] is None
                hold.disabled = False

        def choose(button):
            key = current[0]
            if button != skip:
                if key is None or not note.value.strip():
                    status.value = "Review both images and enter evidence before saving."
                    return
                self.decide(key, "distinct" if button == different else "quarantine", reviewer, note.value)
                current[0] = None
            if step.value < len(keys):
                step.value += 1
            else:
                different.disabled = hold.disabled = True
                status.value = "End of this queue. Check outstanding pairs before sealing."

        step.observe(render, names="value")
        for button in [different, hold, skip]:
            button.on_click(choose)
        display(w.VBox([w.HBox([step, status]), view, note, w.HBox([different, hold, skip])]))
        render()
