"""Join the two VinDr tables only to the reviewed development allowlist."""

import csv
from collections import Counter, defaultdict

import numpy as np

from sanvia.stage2.stage1_artifacts import require
from sanvia.utils.io import load_json, sha256_file

from .config import digest
from .geometry import transform
from .integrity import VIEWS, validate

KEYS = ("study_id", "series_id", "image_id", "laterality", "view_position", "height", "width", "split")
COORD = ("xmin", "ymin", "xmax", "ymax")


def image_id(name):
    stem, _, suffix = name.rpartition(".")
    return stem if suffix.lower() in ("png", "dicom", "dcm") else name


def annotation_rows(path, allowed, finding=False):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        need = set(KEYS) | (
            set(COORD) | {"finding_categories", "finding_birads"} if finding else {"breast_birads", "breast_density"}
        )
        require(need.issubset(rows.fieldnames or []), f"Check VinDr headers in {path.name}")
        for row in rows:
            key = image_id(row["image_id"])
            if key not in allowed:
                continue
            study, series, side, view = allowed[key][:4]
            require(
                (row["study_id"], row["series_id"], row["laterality"], row["view_position"], row["split"])
                == (study, series, side, view, "training"),
                "Annotation pairing mismatch",
            )
            yield key, row


def projection(w, h, pw, ph, mode, flip):
    require(mode in ("stretch", "contain", "cover"), "Unsupported projection")
    sx, sy = pw / w, ph / h
    if mode != "stretch":
        sx = sy = (min if mode == "contain" else max)(sx, sy)
    dx, dy = (pw - w * sx) / 2, (ph - h * sy) / 2
    return np.array([[-sx if flip else sx, 0, pw - dx if flip else dx], [0, sy, dy], [0, 0, 1.0]])


def annotations(td, mode="stretch", flip_side=None, **options):
    validate(td)
    root, paths = td.extras["root"], td.extras["paths"]
    breast, findings = [root / paths[k + "_annotations_csv"] for k in ("breast", "finding")]
    allowed = {}
    for frame in (td.train_df, td.val_df):
        for r in frame.to_dict("records"):
            for v in VIEWS:
                allowed[r[v + "_image_id"]] = (
                    r["study_id"],
                    r[v + "_series_id"],
                    r["laterality"],
                    v.upper(),
                    td.extras["dimensions"][r[v + "_image_relpath"]],
                    str(int(r["birads_encoded"]) + 1) if r["birads_valid"] else "masked",
                    r["final_split"],
                )
    dims = {}
    for key, r in annotation_rows(breast, allowed):
        require(key not in dims, "Duplicate breast annotation")
        dims[key] = (int(r["width"]), int(r["height"]))
        require(min(dims[key]) > 0, "Invalid reference dimensions")
    require(dims.keys() == allowed.keys(), "Missing breast metadata")
    if mode == "mammo_clip_verified":
        from .spatial import corrected

        require(flip_side is None, "Reference already includes its own orientation")
        return corrected(td, allowed, dims, breast, findings, **options)
    stats = Counter()
    kinds = Counter()
    boxes = defaultdict(list)
    transforms = {}
    custom = load_json(root / "development_png_affines.json") if mode == "custom" else None
    if custom is not None:
        require(set(custom) <= set(allowed), "Affine file must contain development IDs only")
    if findings.exists():
        for key, r in annotation_rows(findings, allowed, True):
            w, h = dims[key]
            require((int(r["width"]), int(r["height"])) == (w, h), "Finding geometry mismatch")
            values = [r[c].strip() for c in COORD]
            if not any(values):
                stats["unlocalized_rows"] += 1
                continue
            try:
                x, y, u, v = map(float, values)
                if not (0 <= x < u <= w and 0 <= y < v <= h):
                    raise ValueError
            except ValueError:
                stats["invalid"] += 1
                continue
            pw, ph = allowed[key][4]
            if custom is not None:
                require(key in custom, "Missing development transformation")
                mat = np.asarray(custom[key], dtype=float)
                require(
                    mat.shape == (3, 3)
                    and np.isfinite(mat).all()
                    and np.allclose(mat[-1], [0, 0, 1])
                    and abs(np.linalg.det(mat)) > 1e-10,
                    "Invalid development transformation",
                )
            else:
                mat = projection(w, h, pw, ph, mode, allowed[key][2] == flip_side)
            transforms[key] = mat.tolist()
            box = tuple(transform([x, y, u, v], mat))
            if box[0] < -1e-5 or box[2] > pw + 1e-5 or box[1] < -1e-5 or box[3] > ph + 1e-5:
                stats["lost_projection"] += 1
                continue
            if box in boxes[key]:
                stats["duplicates"] += 1
                continue
            kinds[r["finding_categories"]] += 1
            boxes[key].append(box)
            stats["boxes"] += 1
    coverage = defaultdict(Counter)
    for key, (_, _, _, view, wh, label, split) in allowed.items():
        stats["scaled"] += int(wh != dims[key])
        for group in (split + "/class " + label, split + "/" + view):
            coverage[group]["images"] += 1
            coverage[group]["localized"] += int(key in boxes)
    td.extras["projections"] = transforms
    return dict(boxes), dict(
        counts=dict(stats),
        categories=dict(kinds),
        coverage=dict(coverage),
        multiple=sum(len(v) > 1 for v in boxes.values()),
        annotated=len(boxes),
        findings_available=findings.exists(),
        fingerprint=digest([mode, flip_side, custom, *[sha256_file(p) for p in (breast, findings) if p.exists()]]),
    )
