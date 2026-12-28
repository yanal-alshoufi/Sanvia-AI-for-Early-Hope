"""Continuous pixel-edge coordinates. Apply the same affine as torchvision's tensor transform."""

import math

import cv2
import numpy as np
import torch

from sanvia.data.preprocessing import letterbox


def points(xy, matrix):
    xy = np.asarray(xy)
    return xy @ matrix[:2, :2].T + matrix[:2, 2]


def transform(box, matrix):
    x, y, u, v = box
    corners = points([[x, y], [u, y], [x, v], [u, v]], matrix)
    return np.r_[corners.min(0), corners.max(0)]


def augmentation(p, size):
    if not p["geo"]:
        return np.eye(3)
    angle = math.radians(p["angle"])
    a, b = p["scale"] * math.cos(angle), p["scale"] * math.sin(angle)
    m = np.array([[a, -b, 0], [b, a, 0], [0, 0, 1.0]])
    m[:2, 2] = size / 2 - m[:2, :2] @ np.full(2, size / 2) + [round(p[k] * size) for k in ("tx", "ty")]
    return m


def foreground(raw, margin):
    h, w = raw.shape
    small = cv2.resize(raw.astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA)
    mask = (small > max(0, np.percentile(small, 99.5) * 0.012)).astype("uint8")
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    regions = sorted(stats[1:], key=lambda r: -r[-1])
    area = regions[0][-1] / mask.size if regions else 0
    if not 0.06 < area < 0.98 or (len(regions) > 1 and regions[1][-1] > 0.04 * regions[0][-1]):
        return [0, 0, w, h], area, True
    x, y, bw, bh, _ = regions[0]
    if bw < 32 or bh < 64:
        return [0, 0, w, h], area, True
    dx, dy = math.ceil(margin * bw) + 1, math.ceil(margin * bh) + 1
    bounds = np.array([x - dx, y - dy, x + bw + dx, y + bh + dy]) * np.array([w, h, w, h]) / 256
    return np.clip(np.r_[np.floor(bounds[:2]), np.ceil(bounds[2:])], 0, [w, h, w, h]).astype(int).tolist(), area, False


def prepare(raw, side, normalizer, pre, c):
    h, w = raw.shape
    crop, area, fallback = foreground(raw, c["margin"]) if c["crop"] else ([0, 0, w, h], 0.0, False)
    x, y, u, v = crop if c["crop"] else [0, 0, w, h]
    image = normalizer(raw[y:v, x:u])
    if c["window"] and np.any(image > 0):
        lo, hi = np.percentile(image[image > 0], c["window"])
        if hi > lo:
            image = np.clip((image - lo) / (hi - lo), 0, 1).astype("float32")
    if c["clahe"]:
        image = cv2.createCLAHE(clipLimit=1.5).apply((image * 65535).astype("uint16")).astype("float32") / 65535
    flip = c["orient"] and side == "R"
    if flip:
        image = image[:, ::-1].copy()
    data, meta = letterbox(
        torch.from_numpy(image)[None], c["resolution"], pre["interpolation"], pre["antialias"], pre["pad_value"]
    )
    nh, nw = meta["resized_hw"]
    sx, sy = nw / (u - x), nh / (v - y)
    m = np.array(
        [[-sx if flip else sx, 0, meta["pad_left"] + (u if flip else -x) * sx], [0, sy, meta["pad_top"] - y * sy], [0, 0, 1.0]]
    )
    return data.numpy(), dict(
        matrix=m.tolist(),
        inverse=np.linalg.inv(m).tolist(),
        bounds=[x, y, u, v],
        flip=flip,
        area=area,
        fallback=fallback,
        shape=[h, w],
    )


def target(boxes, matrix, size, grid):
    mask = torch.zeros(grid, grid)
    lost = 0
    for box in boxes:
        a = transform(box, matrix) * grid / size
        x, y = np.floor(a[:2]).astype(int).clip(0, grid)
        u, v = np.ceil(a[2:]).astype(int).clip(0, grid)
        if x >= u or y >= v:
            lost += 1
            continue
        mask[y:v, x:u] = 1
    return mask, lost
