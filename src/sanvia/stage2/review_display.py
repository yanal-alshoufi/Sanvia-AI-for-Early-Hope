"""Colab-safe, in-memory PNG previews for the private source review."""

from io import BytesIO

import numpy as np
from PIL import Image

from sanvia.stage2.source_pairs import exact, test_member
from sanvia.stage2.source_review import compare, thumbnail
from sanvia.stage2.stage1_artifacts import require


def _clear(review):
    review.viewed.clear()
    review._display_key = None


def _preview(review, key):
    _clear(review)
    pair = review.pairs[key]
    require(not exact(pair) and not test_member(pair), "Exact or test record. Do not open.")
    require(key in review.scores, "Missing pair score. Run section 6B.")
    images = [review._pixels(r) for r in pair]
    scores = compare(*(thumbnail(x) for x in images))
    prior = review.scores[key]
    # Only tolerate numerical roundoff after checking both original byte hashes.
    matches = prior is None and scores is None
    if prior and scores:
        matches = prior["mirrored"] == scores["mirrored"] and all(
            abs(prior[k] - scores[k]) <= 1e-5 for k in ("ssim", "ncc", "support")
        )
    require(matches, "Score changed or missing. Check evidence.")

    # Keep the entire field of view and original orientation. The foreground crops
    # and horizontal reflection used for scoring never enter the displayed image.
    width, height, gap = 760, 1120, 8
    canvas = Image.new("L", (2 * width + gap, height), 0)
    canvas.paste(96, (width, 0, width + gap, height))
    for i, x in enumerate(images):
        lo, hi = x.min(), x.max()
        require(np.isfinite([lo, hi]).all() and hi > lo, "Cannot display an empty projection")
        size = min(width / x.shape[1], height / x.shape[0])
        dims = (max(1, round(size * x.shape[1])), max(1, round(size * x.shape[0])))
        scaled = Image.fromarray(x).resize(dims, Image.Resampling.LANCZOS)
        levels = np.clip((np.asarray(scaled) - lo) * (255.0 / (hi - lo)), 0, 255)
        preview = Image.fromarray(levels.round().astype(np.uint8))
        canvas.paste(preview, (i * (width + gap) + (width - dims[0]) // 2, (height - dims[1]) // 2))
    with BytesIO() as stream:
        canvas.save(stream, format="PNG")
        return stream.getvalue()


def _caption(review, key):
    a, b = review.pairs[key]
    return f"{key[:12]}   A (left) {a['dataset']}   |   B (right) {b['dataset']}"


def show_pair(review, key):
    """Direct notebook image output for frontends without functioning widgets."""
    from IPython.display import Image as InlineImage
    from IPython.display import display

    content = _preview(review, key)
    print(_caption(review, key))
    display(InlineImage(data=content, format="png", width=1100))
    print(review.scores[key])
    review._display_key = key


def confirm_visible(review, key):
    require(getattr(review, "_display_key", None) == key and key in review.pairs, "Display this pair first.")
    review.viewed.add(key)


def _pending(review, priority_only):
    frame = review.table()
    if priority_only:
        frame = frame[frame.priority <= 1]
    return frame.loc[frame.status.isin(["review", "insufficient"]), "pair_id"].tolist()


def panel(review, reviewer, priority_only=False):
    """Display both projections as one widget value and bind each action to the visible pair."""
    import ipywidgets as w
    from IPython.display import display

    require(reviewer.strip(), "Provide a private reviewer code")
    _clear(review)
    keys = _pending(review, priority_only)
    if not keys:
        print("No scored pairs pending in this queue. Check the full table for unresolved candidates.")
        return
    step = w.BoundedIntText(value=1, min=1, max=len(keys), description="Pair")
    status = w.Label()
    # A binary Image trait also works under Agg. No rich-output capture is required.
    view = w.Image(format="png", layout=w.Layout(width="100%", max_width="1528px", height="auto"))
    scores = w.Label()
    visible = w.Checkbox(value=False, description="أرى الصورتين | Both images visible", disabled=True, indent=False)
    note = w.Text(description="Evidence", placeholder="What distinguishes these images?", layout=w.Layout(width="95%"))
    different = w.Button(description="Distinct | مختلفة", disabled=True)
    hold = w.Button(description="Hold | عزل", disabled=True)
    skip = w.Button(description="Skip | تأجيل")
    retry = w.Button(description="Reload | إعادة")
    current = None

    def update(*_):
        valid = (
            current is not None
            and current == keys[step.value - 1]
            and current == review._display_key
            and visible.value
            and bool(view.value)
            and bool(note.value.strip())
        )
        hold.disabled = not valid
        different.disabled = not valid or review.scores[current] is None

    def reset():
        nonlocal current
        current = None
        _clear(review)
        different.disabled = hold.disabled = visible.disabled = True
        visible.value = False
        view.value = b""
        note.value = scores.value = ""

    def render(*_):
        nonlocal current
        reset()
        key = keys[step.value - 1]
        status.value = f"{step.value} / {len(keys)}   {_caption(review, key)}"
        if key in review.votes:
            scores.value = "Already saved " + review.votes[key]["decision"]
            return
        try:
            view.value = _preview(review, key)
        except Exception as exc:
            scores.value = f"Preview failed ({type(exc).__name__}). Retry or use the static view in 6C."
            return
        scores.value = str(review.scores[key])
        current = review._display_key = key
        visible.disabled = False

    def choose(button):
        key = current
        if button != skip:
            update()
            if button.disabled:
                return
            different.disabled = hold.disabled = True
            confirm_visible(review, key)
            try:
                review.decide(key, "distinct" if button == different else "quarantine", reviewer, note.value)
            except Exception as exc:
                _clear(review)
                visible.value = False
                scores.value = f"Save failed ({type(exc).__name__}). Check the saved decisions before retrying."
                return
        if step.value < len(keys):
            step.value += 1
        else:
            reset()
            status.value = "End of this queue. Check outstanding pairs before sealing."

    step.observe(render, names="value")
    visible.observe(update, names="value")
    note.observe(update, names="value")
    retry.on_click(render)
    for button in (different, hold, skip):
        button.on_click(choose)
    display(w.VBox([w.HBox([step, retry]), status, view, scores, visible, note, w.HBox([different, hold, skip])]))
    render()


def static_review(review, reviewer, priority_only=False):
    """One ordinary image/png output at a time, independent of widget support."""
    from IPython.display import clear_output

    require(reviewer.strip(), "Provide a private reviewer code")
    keys = _pending(review, priority_only)
    for index, key in enumerate(keys, 1):
        clear_output(wait=True)
        print(f"Pair {index} / {len(keys)}")
        show_pair(review, key)
        choice = input("Both images visible? D = distinct, H = hold, S = skip, Enter = stop: ").strip().lower()
        if choice == "s":
            continue
        if choice not in {"d", "h"}:
            break
        if choice == "d" and review.scores[key] is None:
            print("Insufficient score evidence. No decision saved.")
            break
        reason = input("Evidence (leave blank to stop without saving): ").strip()
        if not reason:
            break
        confirm_visible(review, key)
        review.decide(key, "distinct" if choice == "d" else "quarantine", reviewer, reason)
    _clear(review)
    print("Review paused or complete. Check outstanding pairs before sealing.")
