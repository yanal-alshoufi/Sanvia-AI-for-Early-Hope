import os
import sys

import nbformat
import pytest

from sanvia.stage3.config import ROOT


def cells(monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.delitem(sys.modules, "google.colab", raising=False)
    book = nbformat.read(ROOT / "notebooks/Sanvia_Stage3B_Data_Centric_Optimization.ipynb", as_version=4)
    nbformat.validate(book)
    assert book.metadata.colab.private_outputs
    assert all(not c.get("outputs") for c in book.cells)
    return [compile(c.source, "Stage3B", "exec") for c in book.cells if c.cell_type == "code"]


def test_safe_colab(monkeypatch):
    namespace = {}
    for cell in cells(monkeypatch):
        exec(cell, namespace)
    assert namespace["MODE"] == "CHECK" and namespace["result"] is None
    assert namespace["EXPERIMENT"] == "G0" and namespace["EXPERIMENTS"] == []
    assert namespace["workflow"] is None and not namespace["COLAB"]
    for name in (
        "START_TRAINING",
        "ENABLE_PRIVATE_BACKUP",
        "ENABLE_PRIVATE_CACHE",
        "APPROVE_SPATIAL_ALIGNMENT",
        "DOWNLOAD_VERIFIED_MODEL",
        "ENABLE_ADVANCED_EXPERIMENTS",
        "ENABLE_HYBRID",
        "ENABLE_CONFIRMATION",
    ):
        assert namespace[name] is False


def test_reject_multiple(monkeypatch):
    seq = cells(monkeypatch)
    ns = {}
    exec(seq[0], ns)
    ns["EXPERIMENTS"] = ["G0", "G1"]
    with pytest.raises(ValueError, match="one EXPERIMENT"):
        exec(seq[1], ns)
