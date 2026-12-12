"""CMMD group linkage is independent of image-to-breast evidence."""

from collections import Counter
from pathlib import Path

from sanvia.stage2.raster import Raster, numeric, side
from sanvia.stage2.stage1_artifacts import require

# Public TCIA usage notes describe pixel collisions, not proof of an alias.
DUPLICATE_GROUPS = (("D1-0202", "D2-0284"), ("D1-0808", "D1-1292"))


def breast_index(rows, column):
    result = {}
    for row in rows:
        key = row[column], side(row["LeftRight"])
        require(all(key) and key not in result, f"Missing, conflicting or repeated CMMD breast key {key}")
        result[key] = row
    return result


class CMMDPNG(Raster):
    def metadata(self):
        clinical = self.rows("clinical", {"ID1", "LeftRight", "classification"})
        imaging = self.rows(
            "tompei",
            {"ID", "LeftRight", "Breast density", "classification", "BI-RADS Category"},
            sheet="Imaging Diagnosis Details Sheet",
        )
        imaging = [r for r in imaging if r["ID"] or r["LeftRight"] or r["classification"]]
        digest = self.rows("digest", {"Patient ID", "Study Instance UID", "Series Instance UID", "Image Count"})
        for field in ("Patient ID", "Study Instance UID", "Series Instance UID"):
            require(len({r[field] for r in digest if r[field]}) == len(digest), f"Ambiguous NBIA {field}")
        studies = {r["Patient ID"]: r for r in digest}
        pathology = breast_index(clinical, "ID1")
        tompei = breast_index(imaging, "ID")
        require({k[0] for k in pathology} == {k[0] for k in tompei} == set(studies), "CMMD workbook patient sets differ")
        self.extra.update(clinical=clinical, tompei=imaging)
        disagreements = {p for p, s in pathology.keys() - tompei.keys()}
        bilateral = {
            p
            for p in studies
            if (p, "L") in pathology
            and (p, "R") in pathology
            and pathology[p, "L"]["classification"] != pathology[p, "R"]["classification"]
        }
        for patient in sorted(bilateral):
            self.note("bilateral pathology differs", patient=patient)
        self.stats.update(
            patients=len(studies),
            clinical_breasts=len(pathology),
            bilateral_conflicts=len(bilateral),
            tompei_classes=Counter(r["classification"] for r in imaging),
            tompei_birads=sum(bool(r["BI-RADS Category"]) for r in imaging),
            digest_counts=Counter(r["Image Count"] for r in digest),
            clinical_side_discrepancies=len(disagreements),
        )
        return studies, pathology, tompei, disagreements

    def grouping(self, studies):
        groups = {p: p for p in studies}
        if self.cfg.get("aliases"):
            aliases = self.rows("aliases", {"patient_id", "canonical_id", "evidence"})
            seen = set()
            for r in aliases:
                p, c = r["patient_id"], r["canonical_id"]
                require(p in groups and c in groups and r["evidence"] and p not in seen, "Unverified or ambiguous CMMD alias")
                groups[p] = c
                seen.add(p)
            require(all(groups[c] == c for c in groups.values()), "Flatten alias chains to one verified canonical ID")
            self.extra["aliases"] = aliases
        return groups

    def mappings(self, studies):
        mappings = {}
        sop = set()
        if self.cfg.get("correspondence"):
            for r in self.rows("correspondence", {"patient_id", "file", "sha256", "laterality", "view", "evidence"}):
                p = r["patient_id"]
                key = f"{p}/{r['file']}"
                require(
                    p in studies
                    and key in self.files
                    and key not in mappings
                    and r["evidence"]
                    and len(r["sha256"]) == 64
                    and side(r["laterality"])
                    and r["view"] in {"CC", "MLO", "", "UNKNOWN"},
                    f"Ambiguous or unverified CMMD correspondence {key}",
                )
                for k, header in (("study_uid", "Study Instance UID"), ("series_uid", "Series Instance UID")):
                    require(not r.get(k) or r[k] == studies[p][header], f"CMMD correspondence {k} mismatch")
                if r.get("sop_uid"):
                    require(r["sop_uid"] not in sop, "Repeated CMMD SOP correspondence")
                    sop.add(r["sop_uid"])
                mappings[key] = r
        return mappings

    def records(self):
        self.discover()
        studies, pathology, tompei, review = self.metadata()
        groups = self.grouping(studies)
        mapping = self.mappings(studies)
        if not mapping:
            self.errors.append(
                "No verified image-to-breast correspondence. Supply sources.CMMD.correspondence with documented image evidence and PNG SHA-256 hashes."
            )
        rows = self.rows("description", {"ID", "LeftRight", "Age", "Abnormality", "Classification", "Subtype", "Path"})
        counts = Counter(r["ID"] for r in rows)
        for p in sorted(set(counts) | set(studies)):
            if p not in studies or str(counts[p]) != numeric(studies[p]["Image Count"]):
                self.reject("CMMD NBIA image count mismatch", patient=p, observed=counts[p])
        flagged = set()
        for pair in DUPLICATE_GROUPS:
            flagged.update(groups[p] for p in pair if p in groups)
            self.note("TCIA duplicate advisory", group=pair, present=[p for p in pair if p in groups])
        records = []
        seen = set()
        for r in rows:
            p = r["ID"]
            prefix, _, file = Path(r["Path"].replace("\\", "/")).name.partition("_")
            key = f"{p}/{file}"
            if prefix != p or p not in studies or key not in self.files or key in seen or not file.endswith(".png"):
                self.reject("Missing or ambiguous CMMD PNG linkage", reference=r["Path"])
                continue
            seen.add(key)
            study = studies[p]
            m = mapping.get(key, {})
            lat = side(m.get("laterality", ""))
            view = m.get("view") or "UNKNOWN"
            diagnosis = pathology.get((p, lat), {})
            assessment = tompei.get((p, lat), {})
            reason = ""
            if p in review or (side(r["LeftRight"]) and (p, side(r["LeftRight"])) not in tompei):
                self.note("laterality discrepancy", patient=p, image=key)
                reason = "clinical side requires adjudication"
            if groups[p] in flagged:
                reason = "TCIA duplicate group"
            if assessment.get("classification") == "Exclusion":
                reason = "TOMPEI exclusion"
            if lat and (side(r["LeftRight"]) != lat or r["Classification"] != diagnosis.get("classification")):
                self.note("description disagrees with verified linkage", image=key)
            records.append(
                dict(
                    patient=p,
                    canonical=groups[p],
                    study=study["Study Instance UID"],
                    series=study["Series Instance UID"],
                    study_date=study.get("Study Date", ""),
                    image=key,
                    path=str(self.files[key]),
                    side=lat,
                    view=view,
                    pathology=diagnosis.get("classification", "") if not reason else "",
                    tompei_class=assessment.get("classification", ""),
                    tompei_density=assessment.get("Breast density", "") if not reason else "",
                    tompei_birads=numeric(assessment.get("BI-RADS Category", "")) if not reason else "",
                    annotation="clinical + NBIA + TOMPEI + correspondence",
                    image_type="full",
                    official_split="unspecified",
                    correspondence=m,
                    description=r,
                    quarantine=reason or ("" if lat else "unverified breast side"),
                )
            )
        require(set(mapping) <= seen, "CMMD correspondence outside the PNG description")
        self.stats.update(verified_images=len(mapping), unknown_side=len(records) - len(mapping))
        return records
