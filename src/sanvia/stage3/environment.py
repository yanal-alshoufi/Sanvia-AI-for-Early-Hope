"""Check the working binary pair before importing any timm models."""

import importlib
from importlib.metadata import version

RECOVERY = (
    "Restart the session and run all cells again. If still incompatible, select a compatible Colab runtime "
    "with matching torch and torchvision CUDA wheels (tested APIs 2.8.0 / 0.23.0), or use requirements-cpu.txt locally."
)


def check(cpu=False, models=True):
    try:
        import torch

        if not callable(getattr(torch.jit, "interface", None)):
            raise RuntimeError(f"torch {torch.__version__} lacks torch.jit.interface required by timm HRNet")
        import torchvision

        versions = [torch.__version__, torchvision.__version__]
        for package, loaded in zip(("torch", "torchvision"), versions, strict=True):
            if loaded.split("+")[0] != version(package).split("+")[0]:
                raise RuntimeError("Stale binary module " + package)
        if cpu and versions != ["2.8.0+cpu", "0.23.0+cpu"]:
            raise RuntimeError(f"Unexpected CPU wheels {versions}")
        torchvision.ops.nms(torch.empty(0, 4), torch.empty(0), 0.5)
        if models:
            if version("timm") != "1.0.22":
                raise RuntimeError("Expected timm 1.0.22")
            timm = importlib.import_module("timm")
            if timm.__version__ != version("timm"):
                raise RuntimeError("Stale timm module")
            versions.append(timm.__version__)
        return versions
    except (RuntimeError, ImportError, AttributeError, OSError) as exc:
        raise RuntimeError(f"{exc}. {RECOVERY}") from exc


def colab():
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    check(models=False)
    pair = [version("torch"), version("torchvision")]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "constraints.txt"
        path.write_text(f"torch=={pair[0]}\ntorchvision=={pair[1]}\n")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "-c",
                str(path),
                "-r",
                str(Path(__file__).resolve().parents[3] / "requirements-colab.txt"),
            ],
            check=True,
        )
    return check()


if __name__ == "__main__":
    print(check(cpu=True))
