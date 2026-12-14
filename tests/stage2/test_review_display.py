"""Check the displayed PNG bytes, even with a noninteractive Matplotlib backend."""

from contextlib import nullcontext
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from sanvia.stage2 import review_display as viewer


@pytest.fixture
def example(monkeypatch):
    first = np.tile(np.linspace(0, 1, 80, dtype=np.float32), (120, 1))
    images = dict(a=first, b=first[:, ::-1], c=first[::-1])

    def ref(name):
        return dict(image=name, dataset="fixture", partition="train", sha256=name, decoded_sha256=name)

    pairs = {"one": [ref("a"), ref("b")], "two": [ref("b"), ref("c")]}
    review = SimpleNamespace(pairs=pairs, viewed=set(), votes={}, _pixels=lambda r: images[r["image"]])
    review.table = lambda: pd.DataFrame([dict(pair_id=k, priority=i, status="review") for i, k in enumerate(pairs)])
    review.scores = {k: viewer.compare(*(viewer.thumbnail(images[r["image"]]) for r in p)) for k, p in pairs.items()}

    def decide(key, decision, reviewer, reason):
        assert key in review.viewed and reviewer == "tester"
        assert reason == f"visual_choice/{decision}"
        review.votes[key] = decision

    review.decide = decide
    outputs = []
    monkeypatch.setattr("IPython.display.display", outputs.append)
    monkeypatch.setattr("matplotlib.pyplot.show", lambda: pytest.fail("Depends on Matplotlib show"))
    return review, outputs


def check_png(data):
    with Image.open(BytesIO(bytes(data))) as image:
        assert image.format == "PNG" and image.width > 1200
        arr = np.asarray(image)
        # Both halves must have contrast and preserve opposite horizontal directions.
        mid = arr.shape[0] // 2
        assert arr[mid, 200] < arr[mid, 540] and arr[mid, -540] > arr[mid, -200]


def test_image_widget_resets_and_requires_visibility(example):
    review, outputs = example
    viewer.panel(review, "tester", True)
    nav, status, image, _, visible, buttons = outputs[0].children
    distinct, hold, skip = buttons.children
    check_png(image.value)
    assert not review.viewed and distinct.disabled and hold.disabled
    distinct.click()
    assert not review.votes
    visible.value = True
    assert not distinct.disabled
    distinct.click()
    assert review.votes == {"one": "distinct"} and nav.children[0].value == 2
    assert not visible.value and hold.disabled and not review.viewed
    assert image.value
    review._pixels = lambda _: (_ for _ in ()).throw(ValueError("changed"))
    nav.children[1].click()
    assert not image.value and visible.disabled and distinct.disabled and hold.disabled
    with pytest.raises(ValueError, match="Display this pair"):
        viewer.confirm_visible(review, "two")


def test_skip_then_hold_without_text(example):
    review, outputs = example
    viewer.panel(review, "tester")
    visible, buttons = outputs[0].children[-2:]
    distinct, hold, skip = buttons.children
    skip.click()
    assert not review.votes and hold.disabled
    visible.value = True
    hold.click()
    assert review.votes == {"two": "quarantine"}
    assert hold.disabled and distinct.disabled and not review.viewed


def test_static_png_and_safe_pause(example, monkeypatch):
    review, outputs = example
    answers = iter(["d", ""])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    viewer.static_review(review, "tester", True)
    check_png(outputs[0].data)
    assert review.votes == {"one": "distinct"} and len(outputs) == 2
    assert not review.viewed


def test_error_and_test_pair_never_display(example):
    review, outputs = example
    review.pairs["one"][0]["partition"] = "test"
    review._pixels = lambda _: pytest.fail("Opened a test image")
    with pytest.raises(ValueError, match="Do not open"):
        viewer.show_pair(review, "one")
    assert not outputs and not review.viewed


def test_pages_and_shared_reference(example):
    review, outputs = example
    assert viewer.review_pages(review) == [(("fixture", "b"), ["one", "two"])]
    assert len(viewer.review_pages(review, width=1)) == 2
    original = review._pixels
    calls = []

    def read(ref):
        calls.append(ref["image"])
        return original(ref)

    review._pixels = read
    review.lock = nullcontext()
    review._load = lambda: None
    review.table = lambda: pd.DataFrame(
        [dict(pair_id=k, status=review.votes.get(k, "review")) for k in review.pairs]
    )
    viewer.grouped_panel(review, "tester")
    _, body, status = outputs[-1].children
    bar, grid, save = body.children
    zoom, visible = bar.children
    assert sorted(calls) == ["a", "b", "c"]
    assert all(column.children[1].value for column in grid.children)
    first, second = [column.children[-1] for column in grid.children[1:]]
    assert first.value is None and second.value is None and first.disabled and save.disabled
    zoom.value = 2
    assert grid.children[1].layout.display == "none"
    zoom.value = 0
    visible.value = True
    first.value = "distinct"
    save.click()
    assert not review.votes
    second.value = "skip"
    save.click()
    assert review.votes == {"one": "distinct"} and "Pending 1" in status.value
    assert not review.viewed and not body.children
    viewer.grouped_panel(review, "tester")
    bar, grid, save = outputs[-1].children[1].children
    assert len(grid.children) == 2
    bar.children[1].value = True
    grid.children[1].children[-1].value = "quarantine"
    save.click()
    assert review.votes == {"one": "distinct", "two": "quarantine"}
    assert "No pending" in outputs[-1].children[-1].value


def test_page_never_reads_protected_or_exact(example):
    review, _ = example
    review._pixels = lambda _: pytest.fail("Opened a blocked page")
    review.pairs["two"][1]["partition"] = "test"
    with pytest.raises(ValueError):
        viewer._page_images(review, ("fixture", "b"), ["one", "two"])
    review.pairs["two"][1].update(partition="train", decoded_sha256="b")
    with pytest.raises(ValueError):
        viewer._page_images(review, ("fixture", "b"), ["one", "two"])


def test_page_rejects_stale_clicks_and_stops_on_error(example):
    review, outputs = example
    review.lock = nullcontext()
    review._load = lambda: None
    viewer.grouped_panel(review, "tester", width=1)
    bar, grid, old_save = outputs[-1].children[1].children
    bar.children[1].value = True
    grid.children[1].children[-1].value = "distinct"
    viewer.grouped_panel(review, "tester", width=1)
    old_save.click()
    assert not review.votes
    bar, grid, save = outputs[-1].children[1].children
    bar.children[1].value = True
    grid.children[1].children[-1].value = "skip"
    review._pixels = lambda _: (_ for _ in ()).throw(ValueError("changed"))
    save.click()
    assert not outputs[-1].children[1].children and "Stopped" in outputs[-1].children[2].value
    assert not review.votes and not review.viewed
