"""Optional local replay of the pinned Mammo-CLIP conversion on authorized development DICOMs."""

import cv2
import numpy as np

from sanvia.data.png_io import load_png_array
from sanvia.stage2.stage1_artifacts import require
from sanvia.utils.io import sha256_file


def longest(active):
    edges = np.flatnonzero(np.diff(np.r_[False, active, False].astype(int))).reshape(-1, 2)
    if not len(edges):
        return None
    lengths = edges[:, 1] - edges[:, 0]
    winners = edges[lengths == lengths.max()]
    # ExtractBreast concatenates equal maxima. A single affine cannot represent that.
    return tuple(map(int, winners[0])) if len(winners) == 1 else None


def central(n):
    return slice(n // 2 - int(0.4 * n), n // 2 + int(0.4 * n))


def reconstruct(pixels, photo):
    require(photo in ("MONOCHROME1", "MONOCHROME2") and pixels.ndim == 2, "Unsupported DICOM")
    data = pixels[5:-5, 5:-5].astype(float)
    if photo == "MONOCHROME1":
        data = data.max() - data
    data -= data.min()
    if not data.max():
        return None, None
    image = (data / data.max() * 255).astype("uint8")
    mask = np.where(image > 40, image, 0)
    cols = longest(mask[central(len(mask))].std(axis=0) > 0)
    if not cols:
        return None, None
    x, u = cols
    rows = longest(mask[:, x:u][:, central(u - x)].std(axis=1) > 0)
    if not rows:
        return None, None
    y, v = rows
    return [x + 5, y + 5, u + 5, v + 5], cv2.resize(image[y:v, x:u], (912, 1520), interpolation=cv2.INTER_AREA)


def replay(root, study, key, wh, path, sha):
    import pydicom

    file = root / study / (key + ".dicom")
    require(file.resolve().is_relative_to(root.resolve()) and file.resolve() == file, "Invalid DICOM path")
    if not file.is_file():
        return None
    ds = pydicom.dcmread(file)
    require((ds.Columns, ds.Rows) == wh, "DICOM dimensions changed")
    bounds, reconstructed = reconstruct(ds.pixel_array, ds.PhotometricInterpretation)
    if bounds and np.array_equal(reconstructed, load_png_array(path, expected_sha256=sha)[0]):
        return dict(
            source_wh=list(wh), bounds=bounds, png_sha256=sha, provenance="pixel-identical replay", dicom_sha256=sha256_file(file)
        )
    return None
