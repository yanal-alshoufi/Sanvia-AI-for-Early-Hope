"""Native raster releases. Keep join evidence and rejected records in the private audit."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from sanvia.stage2.adapters import SIDES, Adapter, table
from sanvia.stage2.source_scan import LOG, discover_rasters
from sanvia.stage2.stage1_artifacts import local_path, require
from sanvia.utils.io import save_json


def numeric(value):
    return re.sub(r"\.0+$", "", value.strip())


def side(value):
    return SIDES.get(value.strip().upper(), "")


class Raster(Adapter):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.annotations = list(self.annotations)
        for key in ("correspondence", "aliases"):
            if cfg.get(key):
                self.annotations.append(dict(role=key, path=cfg[key]))
        self.source_name = cfg["version"]  # Progress label only. The audit sets it to the collection name.
        self.workers = 3
        self.directory = local_path(self.root, cfg["image_dir"])
        self.events = []
        self.errors = []
        self.stats = {}
        self.schema = {}
        self.files = {}
        self.roles = {}
        self.extra = {}

    def annotation_path(self, entry):
        return Path(self.cfg.get("metadata_root", self.root)) / entry["path"]

    def discover(self):
        require(self.directory.is_dir(), f"Missing source folder {self.directory}")
        for path in discover_rasters(self.directory, self.source_name, self.workers):
            rel = path.relative_to(self.directory).as_posix()
            require(rel not in self.files, f"Ambiguous file {rel}")
            self.files[rel] = path
        require(self.files, f"No source images under {self.directory}")

    def rows(self, role, required, sheet=None):
        if isinstance(role, dict):
            entry = role
        else:
            entries = [e for e in self.annotations if e.get("role") == role]
            require(len(entries) == 1, f"Configure exactly one {role} table")
            entry = entries[0]
        path = self.annotation_path(entry)
        LOG.info("%s | linking annotation table %s", self.source_name, entry.get("role", "cases"))
        frame = table(path, set(), sheet=sheet)
        self.schema[path.name] = dict(rows=len(frame), columns=list(frame), sheet=sheet)
        missing = set(required) - set(frame)
        require(not missing, f"{path} missing required columns {sorted(missing)}. Available: {list(frame)}")
        return [{k: v.strip() for k, v in row.items()} for row in frame.to_dict("records")]

    def note(self, reason, **kw):
        self.events.append(dict(reason=reason, **kw))

    def reject(self, reason, **kw):
        self.note(reason, rejected=True, **kw)
        self.errors.append(reason)

    def report(self, out, records):
        linked = {str(r["path"]) for r in records}
        inventory = [dict(file=k, role=self.roles.get(k, "unknown"), linked=str(p) in linked) for k, p in self.files.items()]
        unmatched = [r for r in inventory if not r["linked"] and r["role"] not in {"mask", "crop", "derivative"}]
        if unmatched:
            self.errors.append(f"{len(unmatched)} unlinked files require review")
        self.stats.update(
            discovered=len(inventory),
            linked=sum(r["linked"] for r in inventory),
            unmatched=len(unmatched),
            linked_rows=len(records),
            rejected_rows=sum(bool(e.get("rejected")) for e in self.events),
        )
        LOG.info(
            "%s | release %s | %d linked files, %d unmatched | series resolutions %s | ML resolutions %d",
            self.source_name,
            self.cfg["version"],
            self.stats["linked"],
            self.stats["unmatched"],
            dict(self.stats.get("meta_resolutions", {})),
            self.stats.get("ml_resolutions", 0),
        )
        save_json(dict(schema=self.schema, statistics=self.stats, events=self.events, errors=self.errors), out / "linkage.json")
        for key, rows in dict(inventory=inventory, unmatched=unmatched, linkage_events=self.events, **self.extra).items():
            pd.DataFrame(rows if rows else {"reason": []}).to_csv(out / (key + ".csv"), index=False)


class CBISJPEG(Raster):
    def index(self):
        info = self.rows("dicom_info", {"SeriesDescription", "SeriesInstanceUID", "image_path"})
        meta = self.rows("meta", set())
        index = defaultdict(set)
        full = {}
        relations = Counter()
        series = defaultdict(list)
        for entry in meta:
            if entry.get("SeriesInstanceUID"):
                series[entry["SeriesInstanceUID"]].append(entry)
        counts = Counter(row["SeriesInstanceUID"] for row in info)
        folders = Counter(Path(rel).parent.name for rel in self.files)
        recovered = Counter()
        roles = {
            "full mammogram images": "full",
            "full mammogram image": "full",
            "cropped images": "crop",
            "roi mask images": "mask",
            "roi mask image": "mask",
            "cropped image": "crop",
        }
        for row in info:
            description = row["SeriesDescription"].lower()
            role = roles.get(description)
            path = Path(row["image_path"].replace("\\", "/"))
            rel = "/".join(path.parts[-2:])
            folder = path.parent.name
            uid = row["SeriesInstanceUID"]
            if not description and self.cfg["version"] == "cbis-jpeg-v1" and len(series[uid]) == 1:
                entry = series[uid][0]
                study = row.get("StudyInstanceUID")
                series_role = roles.get(entry.get("SeriesDescription", "").lower())
                # A two-file ROI series can contain both a crop and a mask.
                expected = 1 if series_role == "full" else 2
                if (
                    series_role
                    and study
                    and study == entry.get("StudyInstanceUID")
                    and uid
                    and uid == folder
                    and rel in self.files
                    and row.get("Modality") == entry.get("Modality") == "MG"
                    and entry.get("ImageCount") == str(expected)
                    and counts[uid] == folders[uid] == expected
                    and path.suffix.lower() in (".jpg", ".jpeg")
                ):
                    role = "full" if series_role == "full" else "derivative"
                    recovered[role] += 1
                    self.note(
                        "Blank CBIS description resolved from meta.csv",
                        reference=rel,
                        series=uid,
                        study=study,
                        description=entry["SeriesDescription"],
                        image_count=expected,
                        role=role,
                    )
            if not role or not folder or not uid or path.suffix.lower() not in (".jpg", ".jpeg"):
                self.reject("Invalid CBIS series role, UID or JPEG path", reference=str(path))
                continue
            if self.roles.setdefault(rel, role) != role:
                self.reject("CBIS file has contradictory roles", reference=rel)
                continue
            if role != "full":
                continue
            if rel in full and row != full[rel]:
                self.reject("Conflicting full-image DICOM metadata", reference=rel)
                continue
            full[rel] = row
            relations["directory_equals_series" if folder == uid else "directory_differs_from_series"] += 1
            for key in {folder, uid}:
                index[key].add(rel)
        for column in ("SeriesInstanceUID", "Series UID", "Series Instance UID"):
            if meta and column in meta[0]:
                uids = {row[column] for row in meta if row[column]}
                self.stats["meta_uid_matches"] = dict(
                    column=column,
                    unique=len(uids),
                    directory=sum(Path(rel).parent.name in uids for rel in full),
                    series=sum(row["SeriesInstanceUID"] in uids for row in full.values()),
                )
                break
        self.stats.update(uid_relationships=relations, roles=Counter(self.roles.values()), meta_resolutions=recovered)
        return full, index

    def records(self):
        self.discover()
        full, index = self.index()
        cases = [e for e in self.annotations if "official_split" in e]
        require(
            Counter((e["finding"], e["official_split"]) for e in cases)
            == Counter((finding, part) for finding in ("mass", "calcification") for part in ("train", "test")),
            "CBIS requires all four official case tables",
        )
        records = []
        groups = defaultdict(set)
        joins = Counter()
        for entry in cases:
            part = entry["official_split"]
            rows = self.rows(
                entry,
                {
                    "patient_id",
                    "left or right breast",
                    "image view",
                    "abnormality id",
                    "abnormality type",
                    "image file path",
                    "cropped image file path",
                    "ROI mask file path",
                    "pathology",
                },
            )
            for row in rows:
                patient = row["patient_id"]
                groups[patient].add(part)
                ref = Path(row["image file path"].replace("\\", "/"))
                uid = ref.parent.name
                matches = index.get(uid, set())
                if len(matches) != 1:
                    self.reject("Missing or ambiguous CBIS UID", reference=str(ref), candidates=sorted(matches))
                    continue
                rel = next(iter(matches))
                h = full[rel]
                if rel not in self.files or self.roles[rel] != "full":
                    self.reject("Missing full mammogram JPEG", reference=rel)
                    continue
                lat = side(row["left or right breast"])
                view = row["image view"].upper()
                finding = row["abnormality type"].lower()
                density = {numeric(row[k]) for k in ("breast density", "breast_density") if row.get(k)}
                crop, roi = row["cropped image file path"], row["ROI mask file path"]
                case = ref.parts[0] if ref.parts else ""
                expected = f"{'Mass' if entry['finding'] == 'mass' else 'Calc'}-{'Training' if part == 'train' else 'Test'}_{patient}_{row['left or right breast']}_{view}"
                header_patient = h.get("PatientID", "")
                h_side = h.get("ImageLaterality") or h.get("Laterality")
                header_matches = not header_patient or header_patient.upper() in {patient.upper(), expected.upper()}
                if not h["SeriesDescription"]:
                    # Recovered full series use a release-specific filename as PatientID.
                    # Require the case table to corroborate both UIDs and the partition.
                    header_matches = (
                        case.upper() == expected.upper()
                        and ref.parent.parent.name == h["StudyInstanceUID"]
                        and uid == h["SeriesInstanceUID"]
                        and header_patient.upper() == f"{patient}_{row['left or right breast']}_{view}.dcm".upper()
                    )
                if (
                    not patient
                    or not lat
                    or view not in ("CC", "MLO")
                    or finding != entry["finding"]
                    or ("breast density" not in row and "breast_density" not in row)
                    or len(density) > 1
                    or (re.match(r"^(mass|calc)-", case, re.I) and case.upper() != expected.upper())
                    or not header_matches
                    or (h_side and side(h_side) != lat)
                    or (h.get("ViewPosition") and h["ViewPosition"].upper() != view)
                    or row["image file path"] in {crop, roi}
                ):
                    self.reject(
                        "CBIS patient, partition, derivative, label or view conflict", reference=str(ref), patient=patient
                    )
                    continue
                match = (
                    "directory+series"
                    if uid == Path(rel).parent.name == h["SeriesInstanceUID"]
                    else ("directory" if uid == Path(rel).parent.name else "series")
                )
                joins[match] += 1
                records.append(
                    dict(
                        patient=patient,
                        study=h.get("StudyInstanceUID", ""),
                        series=h["SeriesInstanceUID"],
                        image=h.get("SOPInstanceUID") or rel,
                        side=lat,
                        view=view,
                        path=str(self.files[rel]),
                        lesion=finding + "-" + row["abnormality id"],
                        pathology=row["pathology"],
                        finding=finding,
                        density=next(iter(density), ""),
                        official_split=part,
                        annotation=entry["path"],
                        image_type="full",
                        roi=roi,
                        crop=crop,
                        reference=str(ref),
                        uid_match=match,
                        directory_uid=Path(rel).parent.name,
                        raw=row,
                    )
                )
        overlap = {p for p, parts in groups.items() if len(parts) > 1}
        self.stats.update(official_overlap=len(overlap), case_uid_matches=joins)
        for r in records:
            if r["patient"] in overlap:
                r["quarantine"] = "official patient overlap"
                self.note(r["quarantine"], patient=r["patient"], partition=r["official_split"], image=r["image"])
        return records


class INbreastPNG(Raster):
    def records(self):
        self.discover()
        cross = {}
        for r in self.rows(
            "crosswalk",
            {
                "image_id",
                "patient_id",
                "original_dicom_filename",
                "laterality",
                "view",
                "academic_laterality",
                "academic_view",
                "verification_status",
            },
        ):
            key = numeric(r["image_id"])
            require(key.isdigit() and key not in cross, f"Invalid or duplicate crosswalk ID {key}")
            cross[key] = r
        records = []
        seen = set()
        ml_resolutions = 0
        for row in self.rows("workbook", {"File Name", "Laterality", "View", "Bi-Rads", "ACR", "Acquisition date"}):
            key = numeric(row["File Name"])
            if not key.isdigit():
                self.note("non-image workbook row", rejected=True, raw=row)
                continue
            filename = key + ".png"
            if key in seen or key not in cross or filename not in self.files:
                self.reject("Duplicate or unmatched INbreast image ID", image=key)
                continue
            seen.add(key)
            x = cross[key]
            patient = x["patient_id"]
            lat = side(row["Laterality"])
            view = row["View"].upper()
            parts = Path(x["original_dicom_filename"]).stem.split("_")
            # ML is a filename token in this export only, never a general view synonym.
            token = parts[4] if len(parts) >= 5 else ""
            ml_match = (
                self.cfg["version"] == "inbreast-png-v1"
                and token == "ML"
                and view == "MLO"
                and x["academic_view"].upper() == view
                and (
                    (side(x["academic_laterality"]) == lat and x["verification_status"] == "patient_side_view_match")
                    or (
                        key == "20588308"
                        and lat == "L"
                        and side(x["academic_laterality"]) == "R"
                        and x["verification_status"] == "patient_match_side_conflict"
                    )
                )
            )
            if (
                not patient
                or patient == key
                or not lat
                or view not in {"CC", "MLO", "FB"}
                or side(x["laterality"]) != lat
                or x["view"].upper() != view
                or parts[:4] != [key, patient, "MG", lat]
                or (token != view and not ml_match)
                or not x["verification_status"]
            ):
                self.reject("INbreast crosswalk, filename or workbook disagreement", image=key)
                continue
            conflict = (x["academic_laterality"] and side(x["academic_laterality"]) != lat) or (
                x["academic_view"] and x["academic_view"].upper() != view
            )
            if key == "20588308" and ((lat, view) != ("L", "MLO") or x["academic_view"].upper() not in {"", "MLO"}):
                self.reject("Known laterality resolution lacks original L/MLO evidence", image=key)
                continue
            if key == "20588308":
                self.note(
                    "Workbook and crosswalk confirm L/MLO with original left side", image=key, academic=x["academic_laterality"]
                )
            elif conflict or re.search(r"unverified|unresolved|reject|invalid", x["verification_status"], re.I):
                self.reject("Unresolved INbreast crosswalk conflict", image=key)
                continue
            if ml_match:
                ml_resolutions += 1
                self.note(
                    "INbreast ML token resolved by workbook and crosswalk",
                    image=key,
                    filename=x["original_dicom_filename"],
                    view=view,
                    status=x["verification_status"],
                )
            records.append(
                dict(
                    patient=patient,
                    study="",
                    image=key,
                    side=lat,
                    view=view,
                    path=str(self.files[filename]),
                    birads=numeric(row["Bi-Rads"]),
                    density=numeric(row["ACR"]),
                    image_type="full",
                    annotation="workbook + crosswalk",
                    official_split="unspecified",
                    crosswalk=x,
                    raw=row,
                )
            )
        for key in sorted(set(cross) - seen):
            self.reject("Crosswalk has no workbook match", image=key)
        self.stats.update(
            ml_resolutions=ml_resolutions,
            crosswalk_patients=len({r["patient_id"] for r in cross.values()}),
            projections=Counter(r["view"] for r in records),
        )
        return records
