"""Use the pinned historical source evidence without inheriting training permissions."""

from pathlib import Path

from sanvia.stage2.stage1_artifacts import local_path, require
from sanvia.utils.config import config_hash
from sanvia.utils.io import load_json, sha256_file


def evidence(output, pin):
    output = Path(output)
    paths = [p for p in output.glob("CMMD_Audit_*/SANVIA_ACCEPTED_AUDIT_*.json") if sha256_file(p) == pin]
    require(len(paths) == 1, "Missing or ambiguous reviewed source record")
    record = load_json(paths[0])
    require(
        record["decision"] == "accepted_for_source_pilot"
        and record["full_run_authorized"] is False
        and record["official_vindr_test_used"] is False
        and record["audit_issues"] == 0
        and not record["similarity_review"]["pending"],
        "Unexpected prior scope or unresolved source issues",
    )
    for rel, digest in record["sha256"].items():
        require(sha256_file(local_path(output, rel)) == digest, "Changed prior evidence")
    require(record["report_path"] in record["sha256"], "Unpinned private configuration")
    report = load_json(local_path(output, record["report_path"]))
    require(
        all(report[k] == record[k] for k in ("audit_id", "target_split", "target_manifest"))
        and report["official_test_used"] is False,
        "Prior report mismatch",
    )
    return record, report["config"]


def reviewed_inputs(output, pin):
    """Return only source definitions and the sealed review, never the old approval."""
    record, old = evidence(output, pin)
    return dict(
        sources={n: old["sources"][n] for n in old["enabled_sources"]},
        source_review_id=record["source_review_id"],
        reviewed_source_sha256=pin,
    )


def reviewed_directory(cfg, td, registry):
    output = Path(cfg["output"])
    record, old = evidence(output, cfg["reviewed_source_sha256"])
    require(
        cfg["accepted_target"] == record["target_id"] == old["accepted_target"]
        and td.split_id == record["target_split"]
        and td.dataset_manifest_hash == record["target_manifest"],
        "Previous target mismatch",
    )
    require(
        cfg["source_review_id"] == record["source_review_id"] == old["source_review_id"]
        and all(cfg[k] == old[k] for k in ("enabled_sources", "validation_fraction", "split_seed")),
        "Previous source policy changed",
    )
    rel = record["audit_path"]
    root = local_path(output, rel)
    require(f"{rel}/accepted.json" in record["sha256"] and f"{rel}/critical_issues.json" in record["sha256"], "Unpinned audit")
    accepted = load_json(root / "accepted.json")
    require(set(accepted) == set(cfg["enabled_sources"]) == set(record["sources"]), "Different source set")
    require(config_hash(dict(directory=root.name, manifest=accepted), 64) == record["audit_id"], "Historical audit mismatch")
    for name in cfg["enabled_sources"]:
        require(cfg["sources"][name] == old["sources"][name], "Changed source configuration")
        for fn in ("dataset_manifest.json", "critical_issues.json", "audit_summary.json"):
            require(f"{rel}/{name}/{fn}" in record["sha256"], "Incomplete evidence")
        manifest = load_json(root / name / "dataset_manifest.json")
        active = {k: v for k, v in registry[name].items() if v.get("enabled", True)}
        require(
            manifest["tasks"] == active
            and manifest["split_seed"] == cfg["split_seed"]
            and manifest["validation_fraction"] == cfg["validation_fraction"]
            and manifest["fingerprint"] == accepted[name] == record["sources"][name]["fingerprint"]
            and manifest["split_id"] == record["sources"][name]["split_id"]
            and manifest["version"] == cfg["sources"][name]["version"],
            "Changed source tasks, versions or assignments",
        )
    return root
