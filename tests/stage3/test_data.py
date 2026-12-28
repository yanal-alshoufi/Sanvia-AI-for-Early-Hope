from pathlib import Path

import numpy as np
import pytest
import torch

from sanvia.data.dataset import PairedAugmenter
from sanvia.data.png_io import load_png_array
from sanvia.stage3.annotations import annotation_rows, projection
from sanvia.stage3.config import plan
from sanvia.stage3.dataset import Pairs, key
from sanvia.stage3.geometry import augmentation, foreground, points, prepare, target, transform
from sanvia.stage3.integrity import validate


@pytest.mark.parametrize(
    "field,value",
    [
        ("official_split", "test"),
        ("final_split", "official_test"),
        ("sample_id", "1"),
        ("study_id", "7"),
        ("cc_image_path", "unknown"),
    ],
)
def test_reject_changes(data, field, value):
    td, _ = data
    td.train_df.loc[0, field] = value
    with pytest.raises(ValueError):
        validate(td)


def test_pair_age_and_cache(setup):
    c, td, (train, val) = setup()
    assert train[0]["age"][1] == 1 and train[1]["age"][1] == 0
    assert train[0]["images"].shape == (2, 3, 64, 64)
    assert not train[2]["birads_mask"] and not train[3]["density_mask"]
    assert torch.equal(train[0]["images"], train[0]["images"])
    train.epoch.fill_(2)
    assert not train[0]["loc"].any() and val[1]["loc"].any()
    assert key(td, c, "a") != key(td, c, "b") != key(td, dict(c, crop=True), "b")
    with pytest.raises(ValueError):
        Pairs(td, "official_test", {}, c, {})


def test_geometry(data):
    td, _ = data
    for v, bits in [("cc", 8), ("mlo", 16)]:
        raw, _ = load_png_array(Path(td.train_df.iloc[0][v + "_image_path"]))
        assert raw.dtype.itemsize * 8 == bits
        image, meta = prepare(raw, "R", td.normalizer, td.extras["protocol"]["preprocessing"], plan("P1", orient=True))
        assert image.shape == (1, 384, 384) and meta["flip"] and meta["bounds"][0] > 0
        pt = np.array([[20.5, 33.5], [28, 42]])
        np.testing.assert_allclose(points(points(pt, np.array(meta["matrix"])), np.array(meta["inverse"])), pt)
    assert foreground(np.zeros((100, 50)), 0.05)[-1]
    np.testing.assert_allclose(transform([5, 10, 50, 80], projection(100, 100, 60, 80, "stretch", True)), [30, 8, 57, 64])


def test_affine(data):
    td, _ = data
    aug = PairedAugmenter(td.extras["protocol"]["augmentation"])
    x = torch.zeros(1, 100, 100)
    x[0, 34:37, 24:27] = 1
    p = dict(geo=True, angle=13, tx=0.03, ty=-0.05, scale=0.94, photo=False, noise=False)
    m = augmentation(p, 100)
    xy = (aug._apply(x, p)[0] > 0.5).nonzero().float().mean(0).flip(0) + 0.5
    np.testing.assert_allclose(xy, points([25.5, 35.5], m), atol=0.6)
    mask, lost = target([(24, 34, 27, 37), (65, 60, 68, 62), (-20, -30, -15, -25)], m, 100, 100)
    assert lost == 1 and mask[int(xy[1]), int(xy[0])] == 1 and mask[:, 50:].any()


def test_annotation_schema(tmp_path):
    f = tmp_path / "breast.csv"
    f.write_text(
        "study_id,series_id,image_id,laterality,view_position,height,width,breast_birads,breast_density,split\nx,b,z,L,MLO,20,30,,,training\n"
    )
    with pytest.raises(ValueError):
        list(annotation_rows(f, {"z": ("x", "b", "R", "MLO")}))
    with pytest.raises(ValueError):
        list(annotation_rows(f, {}, True))
    assert not list(annotation_rows(f, {}))
