"""Optional private visual QC by the project author. Never produces an approval or correspondence."""

import re
import runpy
from collections import Counter, defaultdict
from datetime import datetime, timezone
from html import escape
from pathlib import Path

from filelock import FileLock

from sanvia.stage2.review_display import _png
from sanvia.stage2.source_pairs import decision_file, load_votes
from sanvia.stage2.source_review import SourceReview
from sanvia.stage2.stage1_artifacts import require
from sanvia.utils.config import config_hash
from sanvia.utils.io import load_json, save_json

CHOICES = {"no_visible_issue": "لا ألاحظ خللاً", "flag": "تحتاج تدقيق", "uncertain": "غير متأكد"}
SCOPES = ("sample", "held", "retained")


def _stratum(p, sides, clinical, imaging):
    pairs = {(clinical.get((p, s), {}).get("classification"), imaging[p, s]["classification"]) for s in sides}
    if {a for a, _ in pairs} == {"Benign", "Malignant"}:
        return "different bilateral pathology"
    if ("Malignant", "Invisible") in pairs:
        return "malignant / invisible"
    if ("Benign", "Normal") in pairs:
        return "benign / normal"
    if ("Benign", "Benign") in pairs:
        return "benign / benign"
    if any(a is None for a, _ in pairs):
        return "missing clinical side"
    return "other retained"


def _guard(cfg):
    src = cfg["sources"]["CMMD"]
    require(
        cfg["mode"] == "audit"
        and not cfg.get("accepted_audit")
        and not cfg.get("synthetic")
        and not src.get("correspondence")
        and not src.get("aliases"),
        "Original unaccepted CMMD audit required",
    )


class SelfReview:
    def __init__(self, review, reviewer, checked):
        _guard(review.cfg)
        report, inventory, matches, self.clinical, self.imaging, self.holds = checked
        require(report["status"] == "technical_checks_passed_pending_human_review", "Reconcile evidence first")
        require(re.fullmatch(r"[A-Za-z0-9_-]{1,32}", reviewer or ""), "Use a short private reviewer code")
        self.review = review
        self.cases = defaultdict(dict)
        for key, (p, name, sha, side, view, *_) in matches.items():
            item = inventory[key]
            require(
                item["partition"] == "unspecified"
                and item["original_patient"] == p
                and item["image"] == key == f"{p}/{name}"
                and item["sha256"] == sha
                and (side, view) not in self.cases[p],
                "Unexpected CMMD projection",
            )
            self.cases[p][side, view] = dict(item, dataset="CMMD")
        self.context = dict(policy="cmmd-author-qc-v1", reviewer=reviewer, draft=report["draft_id"], csv=report["csv_sha256"])
        self.ids = {p: config_hash([report["draft_id"], p], 64) for p in self.cases}
        self.order = sorted(self.cases, key=self.ids.get)
        self.bins = defaultdict(list)
        for p in self.order:
            if p not in self.holds:
                group = _stratum(p, {s for s, _ in self.cases[p]}, self.clinical, self.imaging)
                self.bins[group].append(p)
        self.root = review.folder / "cmmd_self_review"
        require(self.root.resolve() == self.root, "Unsafe QC directory")
        self.path = self.root / (config_hash(self.context, 64) + ".json")
        self.displayed = None
        self.notes = self._read()

    def queue(self, scope):
        require(scope in SCOPES, "Unknown review scope")
        if scope == "sample":
            return [self.bins[g][i] for i in range(4) for g in sorted(self.bins) if len(self.bins[g]) > i]
        return [p for p in self.order if (p in self.holds) == (scope == "held")]

    def _read(self):
        require(self.path.resolve() == self.path, "Unsafe QC path")
        if not self.path.exists():
            return {}
        saved = load_json(self.path)
        checksum = saved.pop("checksum")
        require(
            config_hash(saved, 64) == checksum
            and saved["context"] == self.context
            and saved["notes"].keys() <= set(self.ids.values())
            and all(v["choice"] in CHOICES for v in saved["notes"].values()),
            "QC notes changed",
        )
        return saved["notes"]

    def summary(self, scope="sample"):
        cases = self.queue(scope)
        counts = Counter(self.notes[self.ids[p]]["choice"] for p in cases if self.ids[p] in self.notes)
        return dict(
            scope=scope,
            total=len(cases),
            pending=len(cases) - sum(counts.values()),
            **{k: counts[k] for k in CHOICES},
            status="self_review_only",
        )

    def preview(self, p):
        self.displayed = None
        _guard(self.review.cfg)
        views = self.cases[p]
        panels = []
        for side in sorted({s for s, _ in views}):
            images = [self.review._pixels(views[side, v]) for v in ("CC", "MLO")]
            dx = self.clinical.get((p, side), {}).get("classification", "—")
            assessment = self.imaging.get((p, side), {})
            label = assessment.get("classification", "—")
            score = assessment.get("BI-RADS Category") or "—"
            panels.append((side, dx, label, score, _png(images)))
        require(panels, "No reviewable images")
        self.displayed = p
        return panels

    def record(self, p, choice):
        _guard(self.review.cfg)
        require(self.displayed == p and choice in CHOICES, "Display the complete study before recording")
        self.root.mkdir(parents=True, exist_ok=True)
        with FileLock(str(self.path) + ".lock", timeout=0):
            notes = self._read()
            require(self.ids[p] not in notes, "Study already recorded. Reopen review to refresh.")
            notes[self.ids[p]] = dict(choice=choice, utc=datetime.now(timezone.utc).isoformat())
            data = dict(context=self.context, notes=notes)
            save_json(dict(data, checksum=config_hash(data, 64)), self.path)
            self.notes = self._read()
            require(self.notes == notes, "Could not verify saved decision")
        self.displayed = None

    def panel(self, scope="sample"):
        import ipywidgets as w
        from IPython.display import display

        pending = [p for p in self.queue(scope) if self.ids[p] not in self.notes]
        box = w.VBox()
        display(box)

        def render(index):
            self.displayed = None
            status = self.summary(scope)
            if index >= len(pending):
                box.children = (
                    w.Label(value=str(status)),
                    w.Label(value="Self-review only. Deferred cases return when reopened."),
                )
                return
            p = pending[index]
            box.children = (w.Label(value="Loading verified CMMD PNGs…"),)
            try:
                panels = self.preview(p)
            except Exception as exc:
                box.children = (w.Label(value=f"Stopped ({type(exc).__name__}). Check Drive and evidence before reopening."),)
                return
            reason = "Held • " + " / ".join(self.holds[p]) if p in self.holds else "Retained"
            title = w.HTML(
                f"<b>{index + 1} / {len(pending)} · {self.ids[p][:10]}</b> · {escape(reason)} · "
                f"Pending {status['pending']} · Author QC only"
            )
            cards = []
            for side, dx, label, score, png in panels:
                heading = "L · يسار" if side == "L" else "R · يمين"
                text = f"Clinical {dx} · TOMPEI {label} · BI-RADS {score}"
                cards.append(
                    w.VBox(
                        [
                            w.HTML(
                                f"<b>{heading}</b><br>{escape(text)}"
                                "<div style='display:flex;direction:ltr'><b style='width:50%;text-align:center'>CC</b>"
                                "<b style='width:50%;text-align:center'>MLO</b></div>"
                            ),
                            w.Image(value=png, format="png", layout=w.Layout(width="100%", height="auto")),
                        ],
                        layout=w.Layout(width="49%" if len(panels) > 1 else "100%", max_width="800px"),
                    )
                )
            visible = w.Checkbox(value=False, description="كل الصور ظاهرة", indent=False)
            buttons = [w.Button(description=label, disabled=True) for label in CHOICES.values()]
            defer = w.Button(description="تأجيل")

            def enable(*_):
                for b in buttons:
                    b.disabled = not visible.value or self.displayed != p

            def choose(b):
                if self.displayed != p or (b != defer and not visible.value):
                    return
                for button in [*buttons, defer]:
                    button.disabled = True
                visible.disabled = True
                if b != defer:
                    try:
                        self.record(p, list(CHOICES)[buttons.index(b)])
                    except Exception as exc:
                        self.displayed = None
                        box.children = (w.Label(value=f"Save stopped ({type(exc).__name__}). Reopen to check progress."),)
                        return
                render(index + 1)

            visible.observe(enable, names="value")
            for b in [*buttons, defer]:
                b.on_click(choose)
            box.children = (
                title,
                w.HBox(cards),
                visible,
                w.Box([*buttons, defer], layout=w.Layout(display="flex", flex_flow="row wrap")),
            )

        render(0)


def open_review(bench, pin, draft_id, csv_sha256, reviewer):
    _guard(bench.cfg)
    require(pin and bench.cfg.get("source_review_id") == pin and load_votes(bench.cfg), "Restore the sealed review ID")
    audit = load_json(decision_file(bench.cfg["output"], pin))["base_audit"]
    review = SourceReview(bench, audit)
    reader = runpy.run_path(str(Path(__file__).with_name("check_cmmd_draft.py")))
    checked = reader["_checked_records"](review, pin, draft_id, csv_sha256)
    return SelfReview(review, reviewer, checked)
