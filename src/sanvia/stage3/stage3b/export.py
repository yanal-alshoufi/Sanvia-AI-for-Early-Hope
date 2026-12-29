"""Reload verification with an unlabeled CC/MLO pair, without lesion inputs."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from sanvia.data.preprocessing import IntensityNormalizer
from sanvia.stage2.stage1_artifacts import require
from sanvia.stage3.backbones import Encoder
from sanvia.stage3.checkpointing import Journal
from sanvia.stage3.config import digest
from sanvia.stage3.dataset import store_array
from sanvia.training.checkpointing import load_checkpoint, save_checkpoint
from sanvia.utils.io import save_json, sha256_file

from .cohort import NAMES
from .images import canonical, normalized
from .objective import model_for, probabilities


def reload_model(payload, encoder=None):
    ident = payload["identity"]
    cfg = ident["config"]
    td = SimpleNamespace(
        normalizer=IntensityNormalizer.from_dict(payload["normalizer"]),
        extras=dict(protocol=dict(preprocessing=payload["spec"]["standard"])),
    )
    model = model_for(cfg, td, encoder or (lambda name: Encoder(name, pretrained=False)))
    model.load_state_dict(payload["state"])
    return model.eval()


@torch.no_grad()
def infer(model, spec, cc, mlo, side, age_features):
    require(side in ("L", "R") and len(age_features) == 2, "Specify side and [standardized age, missing]")
    xs = []
    refs = []
    with TemporaryDirectory() as work:
        for i, raw in enumerate((cc, mlo)):
            x, m = canonical(raw, side, spec)
            xs.append(normalized(x, spec))
            if model.c["local"]:
                path = Path(work) / f"{i}.npy"
                store_array(path, raw)
                refs.append(dict(m, native=str(path)))
        out = model(images=torch.stack(xs)[None], age=torch.tensor([age_features], dtype=torch.float32), refs=[refs])
        return probabilities(out, model.c)


def export(run, root, remote, dest, td, spec, example, encoder=None):
    identity = run["identity"]
    require(identity["spec"] == spec and identity["official_test_used"] is False, "Preprocessing mismatch")
    book = Journal(root, identity, remote)
    require("best_birads3" in book.slots, "Weights unavailable, aggregate reports alone cannot reconstruct them")
    model_state = book.load("best_birads3")["model"]
    payload = dict(
        identity=identity,
        normalizer=td.normalizer.to_dict(),
        spec=spec,
        age=td.age_processor.to_dict() if td.age_enabled else None,
        groups=NAMES,
        state=model_state,
    )
    model = reload_model(payload, encoder)
    ref = infer(model, spec, *example)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / (digest(identity) + ".pt")
    save_checkpoint(path, payload)
    test = infer(reload_model(load_checkpoint(path), encoder), spec, *example)
    for key, v in ref.items():
        torch.testing.assert_close(test[key], v)
        torch.testing.assert_close(v.sum(-1), torch.ones(1))
    save_json(dict(verified=True, sha256=sha256_file(path), official_test_used=False), path.with_suffix(".json"))
    return path
