"""CPU storage check using a metadata index and synthetic local I/O only."""

import csv
import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

GIB = 2**30
# Measured CPU bytes for encoder, classifier and source state with two synthetic moment tensors.
SIZES = {
    "ConvNeXt-Tiny": (111324009, 114500653, 334248191),
    "Swin-V2-T": (110802346, 113979438, 331844973),
    "ResNet50": (94322871, 102743675, 283109503),
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for data in iter(lambda: fp.read(2**20), b""):
            h.update(data)
    return h.hexdigest()


def staging_bound(report):
    rel = "manifests/png_image_manifest.csv"
    index = Path(report["config"]["stage1_output"]) / rel
    provenance = report["target_review"]["provenance"]
    check(digest(index) == provenance["stage1_artifacts"][rel], "PNG size index differs from reviewed metadata")
    # Use the full size index as an upper bound. No image path is accessed.
    with index.open(encoding="utf-8-sig", newline="") as fp:
        sizes = [int(row["file_size"]) for row in csv.DictReader(fp)]
    check(len(sizes) == provenance["parent"]["n_indexed_pngs"] and min(sizes) > 0, "Incomplete file-size metadata")
    return sum(sizes)


def estimate(index_bytes):
    source, target, _ = map(sum, zip(*SIZES.values()))
    caches = (6345 + 15774) * 384 * 384 * 4
    return dict(
        index_upper_bound=index_bytes,
        cache_float32=caches,
        pilot_local=16 * GIB,
        full_local=index_bytes + caches + 44 * GIB,
        full_private_copy=2 * (source + target) + 384 * 2**20,
        pc_zip_and_extraction=4 * GIB,
    )


def io_trial(work, size):
    block = os.urandom(2**20)
    expected = hashlib.sha256()
    with tempfile.TemporaryFile(dir=work) as fp:
        start = time.perf_counter()
        for offset in range(0, size, len(block)):
            chunk = block[: size - offset]
            expected.update(chunk)
            fp.write(chunk)
        fp.flush()
        os.fsync(fp.fileno())
        middle = time.perf_counter()
        fp.seek(0)
        actual = hashlib.sha256()
        for data in iter(lambda: fp.read(2**20), b""):
            actual.update(data)
        end = time.perf_counter()
        check(expected.digest() == actual.digest() and fp.tell() == size, "Synthetic I/O checksum mismatch")
    return middle - start, end - middle


def storage_check(drive_root, work, pin):
    root = drive_root / "SANVIA_Stage2_Outputs"
    hits = [p for p in root.glob("CMMD_Audit_*/SANVIA_ACCEPTED_AUDIT_*.json") if digest(p) == pin]
    check(len(hits) == 1, "Expected one reviewed pilot record")
    record = json.loads(hits[0].read_text())
    path = root / record["report_path"]
    check(
        path.resolve().is_relative_to(root.resolve()) and digest(path) == record["sha256"][record["report_path"]],
        "Changed report",
    )
    report = json.loads(path.read_text())
    check(record["target_manifest"] == report["target_manifest"] and report["official_test_used"] is False, "Unexpected target")
    plan = estimate(staging_bound(report))
    free = shutil.disk_usage(work).free
    space = shutil.disk_usage(drive_root).free
    print("Free GiB | runtime", round(free / GIB, 2), "| Drive", round(space / GIB, 2))
    for k, v in plan.items():
        print(k, round(v / GIB, 2), "GiB")
    check(free > 2 * GIB, "Insufficient scratch space for synthetic I/O.")
    write, read = io_trial(work, max(r[2] for r in SIZES.values()))
    print("Local synthetic write + hash + sync (s)", round(write, 3), "| checksum readback (s)", round(read, 3))
    print(
        "Pilot scratch",
        free >= plan["pilot_local"],
        "| Full scratch",
        free >= plan["full_local"],
        "| Optional private copy",
        space >= plan["full_private_copy"],
    )
    print("PASS | Local I/O only. Recheck the actual GPU runtime. No authorization or training.")


if __name__ == "__main__":
    from getpass import getpass

    storage_check(Path("/content/drive/MyDrive"), Path("/content"), getpass("Reviewed pilot record SHA-256: ").strip())
