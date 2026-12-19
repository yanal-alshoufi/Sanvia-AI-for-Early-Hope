"""Verify CMMD replay evidence in an isolated process with the recorded Colab libraries."""

import hashlib
import json
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

# Fixed package names and wheels. Never install a package named by a private file.
PACKAGES = {"opencv-python-headless": "4.14.0.94", "numpy": "2.4.6", "pydicom": "3.0.2"}
VERSIONS = ("4.14.0", "2.4.6", "3.0.2")
REPLAY_SHA256 = "24b998b5777eb503babfe63c1382e6a3d07ac8198fee84d34fbaab6565578bc0"


def _install(folder):
    # Multiple OpenCV distributions can own the same cv2 namespace. Give the
    # exact headless wheel priority even if its metadata already exists.
    wheels = []
    for name, wanted in PACKAGES.items():
        try:
            installed = version(name)
        except PackageNotFoundError:
            installed = None
        if name == "opencv-python-headless" or installed != wanted:
            wheels.append(f"{name}=={wanted}")
    print("Preparing isolated CMMD verification", *wheels, flush=True)
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "pip",
            "install",
            "-q",
            "--only-binary=:all:",
            "--no-deps",
            "--target",
            str(folder),
            *wheels,
        ],
        check=True,
    )


def _guard(cfg, pin, studies, images):
    if (
        cfg.get("mode") != "audit"
        or cfg.get("synthetic")
        or cfg.get("accepted_audit")
        or not cfg.get("accepted_target")
        or not pin
        or cfg.get("source_review_id") != pin
    ):
        raise ValueError("Use unaccepted AUDIT with the reviewed target and sealed review ID")
    if type(studies) is not int or type(images) is not int or not 0 < studies <= 1775 or not 2 * studies <= images <= 4 * studies:
        raise ValueError("Invalid expected CMMD counts")


def _check(report, studies, images):
    expected = dict(
        cached_studies=studies,
        exact_candidate_studies=studies,
        candidate_images=images,
        held_studies=0,
        held_images=0,
        no_hit_images=0,
        ambiguous_images=0,
    )
    if any(report.get(k) != v for k, v in expected.items()):
        raise ValueError(f"CMMD verification incomplete. Inspect counts {report}")


def _verify(repo, cfg, audit_key, pin, studies, images):
    from sanvia.stage2 import cmmd_replay as replay
    from sanvia.stage2.pipeline import Benchmark
    from sanvia.stage2.source_review import SourceReview

    path = Path(replay.__file__).resolve()
    if path != repo / "src/sanvia/stage2/cmmd_replay.py" or hashlib.sha256(path.read_bytes()).hexdigest() != REPLAY_SHA256:
        raise ValueError("Unexpected replay source. Use the matching Stage 2 checkout")
    actual = (replay.cv2.__version__, replay.np.__version__, replay.pydicom.__version__)
    print("OpenCV / NumPy / pydicom", *actual, flush=True)
    if actual != VERSIONS:
        raise ValueError("CMMD library mismatch. Cache verification stopped")
    review = SourceReview(Benchmark(repo, cfg), audit_key)
    # Equal bounds prohibit fetching a series even if the queue grows.
    result = replay.run_cmmd_replay(review, pin, limit=studies, require_cached=studies)
    _check(result, studies, images)
    return result


def verify_cached_cmmd(repo, review, pin, *, studies, images):
    """Use an existing SourceReview as the input to a separate audit-only interpreter."""
    _guard(review.cfg, pin, studies, images)
    payload = dict(
        repo=str(Path(repo).resolve()),
        cfg=review.cfg,
        audit_key=review.context["base_audit"],
        pin=pin,
        studies=studies,
        images=images,
    )
    data = json.dumps(payload)
    with TemporaryDirectory(prefix="sanvia-check-") as temp:
        output = Path(temp) / "counts.json"
        with subprocess.Popen(
            [sys.executable, "-I", "-u", str(Path(__file__).resolve()), str(output)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        ) as process:
            process.stdin.write(data)
            process.stdin.close()
            for line in process.stdout:
                print(line.rstrip(), flush=True)
            if process.wait():
                raise RuntimeError("CMMD verification stopped. Keep the cache protection enabled.")
        result = json.loads(output.read_text())
        _check(result, studies, images)
        return result


if __name__ == "__main__":
    args = json.load(sys.stdin)
    _guard(args["cfg"], args["pin"], args["studies"], args["images"])
    args["repo"] = Path(args["repo"]).resolve()
    with TemporaryDirectory(prefix="sanvia-cv-") as site:
        _install(site)
        sys.path[:0] = [site, str(args["repo"] / "src")]
        counts = _verify(**args)
        Path(sys.argv[1]).write_text(json.dumps(counts))
