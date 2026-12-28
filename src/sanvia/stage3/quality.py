"""Private training previews and descriptive development crop diagnostics."""

import random
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
import numpy as np

from .dataset import load_array
from .geometry import foreground, target, transform
from .reporting import draw
from .spatial import PNG, inside


def size_group(b):
    area = (b[2] - b[0]) * (b[3] - b[1]) / np.prod(PNG)
    return "small" if area < 0.01 else "medium" if area < 0.05 else "large"


def strata(row):
    tags = {row["view"] + row["side"], str(row["source_wh"]), "multiple" if len(row["lesions"]) > 1 else "single"}
    for lesion in row["lesions"]:
        tags.update([lesion["category"], lesion["status"]])
        b = lesion["corrected"]
        if inside(b, PNG):
            tags.add(size_group(b))
            if min(b[0] / 912, b[1] / 1520, 1 - b[2] / 912, 1 - b[3] / 1520) < 0.1:
                tags.add("peripheral")
    return tags


def sample(images, n=32, seed=42):
    pool = sorted(k for k, r in images.items() if r["split"] == "train")
    random.Random(seed).shuffle(pool)
    tags = {k: strata(images[k]) for k in pool}
    counts = Counter()
    order = []
    while pool and len(order) < max(n, 32):
        key = max(pool, key=lambda k: sum(1 / (1 + counts[t]) ** 2 for t in sorted(tags[k])))
        order.append(key)
        counts.update(tags[key])
        pool.remove(key)
    return order


def preview(item, meta, c):
    raw = load_array(meta["native"])
    fig, axes = plt.subplots(1, 6, figsize=(17, 5))
    m = np.array(meta["matrix"])
    for ax in axes[:3]:
        ax.imshow(raw, cmap="gray")
    axes[3].imshow(load_array(meta["path"])[0], cmap="gray")
    boxes = []
    for lesion in item["lesions"]:
        src = lesion["source"]
        if inside(src, item["source_wh"]):
            draw(axes[1], np.asarray(src) * np.tile(np.divide(PNG, item["source_wh"]), 2))
        box = lesion["corrected"] or lesion["reference"]
        if box and np.isfinite(box).all():
            draw(axes[2], box, "cyan" if item["verified"] else "orange")
            if inside(box, PNG):
                boxes.append(box)
                draw(axes[3], transform(box, m))
    size = c["resolution"]
    mask, _ = target(boxes, m, size, size // 16)
    axes[4].imshow(mask, cmap="gray", vmin=0, vmax=1)
    # Fixed central fallback for invalid rows, never used by the model.
    x, y = np.reshape(boxes[0], (2, 2)).mean(0) if boxes else np.array(PNG) / 2
    s = c["patch"]
    a, b = np.maximum(0, np.minimum(np.array(PNG) - s, [x - s / 2, y - s / 2])).astype(int)
    axes[5].imshow(raw[b : b + s, a : a + s], cmap="gray")
    for ax, title in zip(axes, ["PNG", "Direct resize", "Corrected / reference", f"Model {size}", "QA mask", "Native QA patch"]):
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(f"{item['side']} {item['view']} • {item['source_wh']} • " + ", ".join(i["status"] for i in item["lesions"]))
    fig.tight_layout()
    return fig


def retention(boxes, bounds):
    x, y, u, v = bounds
    lost = clipped = 0
    for a, b, d, e in boxes:
        if d <= x or e <= y or a >= u or b >= v:
            lost += 1
        elif a < x or b < y or d > u or e > v:
            clipped += 1
    return lost, clipped


def crop_report(rows, index, images, margin):
    groups = defaultdict(Counter)
    for row in rows:
        for view in ("cc", "mlo"):
            key = row[view + "_image_id"]
            if key is None:
                continue
            raw = load_array(index[key]["native"])
            bounds, _, fallback = foreground(raw, margin)
            x, y, u, v = bounds
            # Same threshold rule as foreground(), measured on native pixels.
            fg = raw > max(0, np.percentile(raw[::4, ::4], 99.5) * 0.012)
            g = groups[f"{row['final_split']}/{row['laterality']}/{view.upper()}"]
            g.update(
                images=1,
                fallbacks=int(fallback),
                pixels=raw.size,
                removed=raw.size - (v - y) * (u - x),
                foreground=int(fg.sum()),
                retained=int(fg[y:v, x:u].sum()),
            )
            item = images.get(key)
            if item:
                for label in ("candidate", "verified"):
                    boxes = [
                        i["corrected"]
                        for i in item["lesions"]
                        if (item["verified"] if label == "verified" else i["status"] == "candidate_only")
                    ]
                    lost, clipped = retention(boxes, bounds)
                    g[label + "_boxes"] += len(boxes)
                    g[label + "_lost"] += lost
                    g[label + "_clipped"] += clipped
    for g in groups.values():
        g["removed_percent"] = 100 * g["removed"] / g["pixels"]
        g["fallback_fraction"] = g["fallbacks"] / g["images"]
        g["foreground_retention"] = g["retained"] / g["foreground"] if g["foreground"] else None
        for label in ("candidate", "verified"):
            n = g[label + "_boxes"]
            g[label + "_retention"] = 1 - (g[label + "_lost"] + g[label + "_clipped"]) / n if n else None
    return dict(groups)
