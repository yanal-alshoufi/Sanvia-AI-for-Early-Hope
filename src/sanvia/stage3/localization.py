"""Select centers only from predictions, then read small native crops on CPU."""

import numpy as np
import torch

from .dataset import load_array
from .geometry import points


def iou(a, b):
    x, y, u, v = a
    left, t, r, d = b
    inter = max(0, min(u, r) - max(x, left)) * max(0, min(v, d) - max(y, t))
    return inter / ((u - x) * (v - y) + (r - left) * (d - t) - inter)


def patches(heat, refs, c, normalizer, pre):
    prob = heat.detach().float().flatten(0, 1).cpu().numpy()
    crops, owners, regions = [], [], []
    s = c["patch"]
    for i, (m, ref) in enumerate(zip(prob, refs, strict=True)):
        h, w = ref["shape"]
        chosen = []
        regions.append(chosen)
        if not np.isfinite(m).all() or np.ptp(m) < 1e-6:
            continue
        raw = load_array(ref["native"])
        order = np.argsort(-m.ravel(), kind="stable")
        xy = np.stack([order % m.shape[1], order // m.shape[1]], 1)
        centers = points((xy + 0.5) * c["resolution"] / np.array(m.shape[::-1]), ref["inverse"])
        for x, y in centers:
            if not (0 <= x < w and 0 <= y < h):
                continue
            left, t = max(0, min(w - s, round(x - s / 2))), max(0, min(h - s, round(y - s / 2)))
            box = (left, t, min(w, left + s), min(h, t + s))
            if c["nms"] is not None and any(iou(box, r["box"]) > c["nms"] for r in chosen):
                continue
            image = normalizer(raw[t : t + s, left : left + s])
            if not image.any():
                continue
            if ref["flip"]:
                image = image[:, ::-1]
            crops.append(np.pad(image, ((0, s - image.shape[0]), (0, s - image.shape[1]))))
            owners.append(i)
            chosen.append(dict(box=box, point=(x, y)))
            if len(chosen) == c["topk"]:
                break
    if not owners:
        return None, owners, regions
    x = torch.from_numpy(np.stack(crops)).to(heat.device, non_blocking=True)[:, None]
    x = (x - x.new_tensor(pre["imagenet_mean"])[None, :, None, None]) / x.new_tensor(pre["imagenet_std"])[None, :, None, None]
    return x, owners, regions


def localization(rows):
    annotated = hits = covered = centers = total = 0
    overlaps = []
    for lesions, regions in rows:
        if not lesions:
            continue
        annotated += 1

        def inside(p, b):
            return b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]

        hits += int(bool(regions) and any(inside(regions[0]["point"], b) for b in lesions))
        for b in lesions:
            total += 1
            centers += int(any(inside(r["point"], b) for r in regions))
            covered += int(any(inside(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), r["box"]) for r in regions))
            overlaps.append(max([iou(r["box"], b) for r in regions], default=0.0))
    return dict(
        supervised_images=annotated,
        lesions=total,
        pointing_game=hits / annotated if annotated else None,
        patch_center_coverage=covered / total if total else None,
        topk_recall=centers / total if total else None,
        mean_best_patch_iou=np.mean(overlaps) if total else None,
    )
