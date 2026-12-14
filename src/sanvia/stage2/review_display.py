"""Colab-safe, in-memory PNG previews for the private source review."""

from collections import defaultdict
from io import BytesIO

import numpy as np
from PIL import Image

from sanvia.stage2.source_pairs import exact, test_member
from sanvia.stage2.source_review import compare, thumbnail
from sanvia.stage2.stage1_artifacts import require


def _clear(review):
    review._group_page = None
    review.viewed.clear()
    review._display_key = None


def _preview(review, key):
    _clear(review)
    pair = review.pairs[key]
    require(not exact(pair) and not test_member(pair), "Exact or test record. Do not open.")
    require(key in review.scores, "Missing pair score. Run section 6B.")
    images = [review._pixels(r) for r in pair]
    _check_score(review, key, [thumbnail(x) for x in images])
    return _png(images)


def _check_score(review, key, features):
    scores = compare(*features)
    prior = review.scores[key]
    # Only tolerate numerical roundoff after checking both original byte hashes.
    matches = prior is None and scores is None
    if prior and scores:
        matches = prior["mirrored"] == scores["mirrored"] and all(
            abs(prior[k] - scores[k]) <= 1e-5 for k in ("ssim", "ncc", "support")
        )
    require(matches, "Score changed or missing. Check evidence.")


def _png(images):
    # Keep the entire field of view and original orientation. The foreground crops
    # and horizontal reflection used for scoring never enter the displayed image.
    width, height, gap = 760, 1120, 8
    canvas = Image.new("L", (len(images) * (width + gap) - gap, height), 0)
    if len(images) == 2:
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


def _save_choice(review, key, decision, reviewer):
    confirm_visible(review, key)
    # Keep the existing record format without inventing a written observation.
    review.decide(key, decision, reviewer, f"visual_choice/{decision}")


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
        scores.value = ""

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
            try:
                _save_choice(review, key, "distinct" if button == different else "quarantine", reviewer)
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
    retry.on_click(render)
    for button in (different, hold, skip):
        button.on_click(choose)
    display(w.VBox([w.HBox([step, retry]), status, view, scores, visible, w.HBox([different, hold, skip])]))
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
        choice = input("If both visible, D = distinct or H = hold saves immediately. S = skip, Enter = stop: ").strip().lower()
        if choice == "s":
            continue
        if choice not in {"d", "h"}:
            break
        if choice == "d" and review.scores[key] is None:
            print("Insufficient score evidence. No decision saved.")
            break
        _save_choice(review, key, "distinct" if choice == "d" else "quarantine", reviewer)
    _clear(review)
    print("Review paused or complete. Check outstanding pairs before sealing.")


def _image_id(ref):
    return ref["dataset"], ref["image"]


def review_pages(review, width=3):
    """Cover every unresolved displayable edge once, sharing a projection within each page."""
    require(width in (1, 2, 3), "Choose one to three comparisons per page")
    edges = defaultdict(set)
    rank = {}
    for index, key in enumerate(_pending(review, False)):
        pair = review.pairs[key]
        require(not exact(pair) and not test_member(pair) and key in review.scores, "Invalid review queue")
        rank[key] = index
        for ref in pair:
            edges[_image_id(ref)].add(key)
    pages = []
    while edges:
        anchor = min(edges, key=lambda item: (-len(edges[item]), item))
        keys = sorted(edges[anchor], key=rank.get)[:width]
        pages.append((anchor, keys))
        for key in keys:
            for ref in review.pairs[key]:
                item = _image_id(ref)
                edges[item].remove(key)
                if not edges[item]:
                    del edges[item]
    return pages


def _page_images(review, anchor, keys):
    """Read and verify each unique file on this page once. Preserve original pair order when scoring."""
    refs = {}
    order = [anchor]
    for key in keys:
        pair = review.pairs[key]
        require(not test_member(pair) and not exact(pair) and key in review.scores, "Protected or unscored pair")
        require(key not in review.votes, "Decision already saved")
        ids = [_image_id(x) for x in pair]
        require(anchor in ids and ids[0] != ids[1], "Invalid shared image")
        order.append(ids[1] if ids[0] == anchor else ids[0])
        for item, ref in zip(ids, pair, strict=True):
            require(refs.setdefault(item, ref) == ref, "Image identity changed")
    images, features = {}, {}
    for item, ref in refs.items():
        pixels = review._pixels(ref)
        features[item] = thumbnail(pixels)
        images[item] = _png([pixels])
        del pixels
    for key in keys:
        _check_score(review, key, [features[_image_id(x)] for x in review.pairs[key]])
    return [(item[0], images[item]) for item in order]


def grouped_panel(review, reviewer, width=3):
    """Resume the full queue with independent, initially blank choices per comparison."""
    import ipywidgets as w
    from IPython.display import display

    require(reviewer.strip(), "Provide a private reviewer code")
    _clear(review)
    with review.lock:
        review._load()
    pages = review_pages(review, width)
    initial = len(review.votes)
    total = sum(len(keys) for _, keys in pages)
    title, body, status = w.Label(), w.VBox(), w.Label()
    display(w.VBox([title, body, status]))

    def render(index):
        token = object()
        _clear(review)
        review._group_page = token
        body.children = ()
        saved = len(review.votes) - initial
        title.value = f"Saved {len(review.votes)} | Remaining in review {total - saved}"
        if index == len(pages):
            frame = review.table()
            pending = frame[~frame.status.isin(["distinct", "quarantine", "exact"])]
            status.value = (
                f"Pending {len(pending)}. Rerun for skips or check unscored and protected pairs."
                if len(pending)
                else "No pending pairs. Check the counts and seal in 6D. No audit accepted."
            )
            return
        anchor, keys = pages[index]
        title.value += f" | Page {index + 1}/{len(pages)}"
        status.value = "Loading and checking images..."
        try:
            photos = _page_images(review, anchor, keys)
        except Exception as exc:
            status.value = f"Stopped ({type(exc).__name__}). Check the evidence and rerun. No decisions on this page."
            return
        status.value = ""
        columns, choices = [], []
        focus = w.ToggleButtons(options=[("الكل", 0)] + [(f"A / {'BCD'[j]}", j + 1) for j in range(len(keys))])
        focus.style.button_width = "75px"
        visible = w.Checkbox(description="أرى كل الصور | All visible", indent=False)
        save = w.Button(description="حفظ ومتابعة", button_style="success", disabled=True)
        for j, (dataset, content) in enumerate(photos):
            label = "A" if not j else f"A / {'BCD'[j - 1]}"
            image = w.Image(value=content, format="png", layout=w.Layout(width="100%", height="auto"))
            fields = [w.Label(value=f"{label}   {dataset}"), image]
            if j:
                key = keys[j - 1]
                options = [("عزل", "quarantine"), ("تأجيل", "skip")]
                if review.scores[key] is not None:
                    options.insert(0, ("مختلف", "distinct"))
                choice = w.ToggleButtons(options=options, index=None, disabled=True, layout=w.Layout(width="100%"))
                choice.style.button_width = "30%"
                choices.append(choice)
                fields.extend([w.Label(value=key[:12]), choice])
            columns.append(w.VBox(fields, layout=w.Layout(width=f"{99 / len(photos)}%")))

        def update(*_):
            active = review._group_page is token and visible.value
            for choice in choices:
                choice.disabled = not active
            save.disabled = not active or any(c.value is None for c in choices)

        def zoom(*_):
            for j, column in enumerate(columns):
                column.layout.display = "none" if focus.value and j not in (0, focus.value) else "flex"
                column.layout.width = "49%" if focus.value else f"{99 / len(columns)}%"

        def close_page():
            # Colab keeps live widget models even after their containers are replaced.
            old = body.children
            body.children = ()
            for column in columns:
                column.children[1].value = b""
            for parent in old:
                for child in getattr(parent, "children", ()):
                    for item in getattr(child, "children", ()):
                        item.close()
                    child.close()
                parent.close()

        def submit(_):
            if review._group_page is not token or save.disabled or not visible.value:
                return
            decisions = [c.value for c in choices]
            if any(value is None for value in decisions):
                return
            review._group_page = None
            save.disabled = visible.disabled = True
            for c in choices:
                c.disabled = True
            status.value = "Saving..."
            try:
                for key, decision in zip(keys, decisions, strict=True):
                    if decision == "skip":
                        continue
                    review._display_key = key
                    _save_choice(review, key, decision, reviewer)
            except Exception as exc:
                status.value = f"Stopped ({type(exc).__name__}). Rerun to reload saved decisions before continuing."
                return
            finally:
                _clear(review)
                close_page()
            render(index + 1)

        focus.observe(zoom, names="value")
        visible.observe(update, names="value")
        for choice in choices:
            choice.observe(update, names="value")
        save.on_click(submit)
        body.children = (w.HBox([focus, visible]), w.HBox(columns), save)

    render(0)
