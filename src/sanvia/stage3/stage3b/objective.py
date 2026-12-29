"""All reductions use denominators over a complete optimizer window."""

import torch
from torch.nn import functional as F

from sanvia.models.classification_heads import ClassificationHead
from sanvia.stage3.backbones import Encoder
from sanvia.stage3.models import build_model
from sanvia.stage3.stage3b.cohort import fit


def model_for(c, td, encoder=Encoder):
    m = build_model(c, td, encoder)
    k = {"T0": 5, "T2": 2, "T3": 8}.get(c["task"], 3)
    if c["task"] == "T3":
        # Independent classification heads consume the same fusion representation.
        m.birads = Dual()
    elif k != 5:
        m.birads = ClassificationHead(528, k, 0.2)
    return m


class Dual(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.main = ClassificationHead(528, 3, 0.2)
        self.aux = ClassificationHead(528, 5, 0.2)

    def forward(self, z):
        return torch.cat([self.main(z), self.aux(z)], 1)


def hierarchy(z):
    q, r = z.float().sigmoid().unbind(-1)
    return torch.stack([1 - q, q * (1 - r), q * r], -1)


def regroup(p):
    return torch.stack([p[:, :2].sum(1), p[:, 2], p[:, 3:].sum(1)], 1)


def probabilities(out, c):
    z = out["birads"].float()
    p = {"density": out["density"].float().softmax(-1)}
    if c["task"] in ("T0", "T3"):
        p["y5"] = z[:, -5:].softmax(-1)
    p["y3"] = regroup(p["y5"]) if c["task"] == "T0" else hierarchy(z) if c["task"] == "T2" else z[:, :3].softmax(-1)
    return p


def ordinal(p, y):
    grid = torch.arange(p.size(-1) - 1, device=p.device)
    return (p.cumsum(1)[:, :-1] - (y[:, None] <= grid).float()).square().mean(1)


def terms(logits, y, w, gamma=0.0, prior=None):
    z = logits.float()
    if prior is not None:
        z = z + prior.log()
    ce = F.cross_entropy(z, y, ignore_index=-1, reduction="none")
    mod = (-torch.expm1(-ce)).pow(gamma) if gamma else 1.0
    return (ce * mod * w[y.clamp_min(0)]).sum()


class Objective:
    def __init__(self, td, c, device):
        self.c = c
        self.cpu = {k: torch.tensor(v, dtype=torch.float32) for k, v in fit(td.train_df, c).items()}
        self.w = {k: v.to(device) for k, v in self.cpu.items()}

    def denominators(self, window):
        d = {}
        for key in ("y3", "y5", "density"):
            y = torch.cat([b[key] for b in window])
            w = self.cpu[key]
            d[key] = float(w[y[y >= 0]].sum()) or 1.0
            if key == "y3":
                d["follow"] = float(w[y[y > 0]].sum()) or 1.0
                d["ordinal"] = max(1, int((y >= 0).sum()))
        d["loc"] = max(1, sum(int(b["loc_valid"].sum()) for b in window if "loc_valid" in b))
        return d

    def __call__(self, out, b, d):
        c, w = self.c, self.w
        y = b["y3"]
        z = out["birads"].float()
        parts = {"density": terms(out["density"], b["density"], w["density"]) / d["density"]}
        gamma = c["gamma"] if c["balance"] == "G3" else 0
        adjust = c["balance"] == "G4"
        if c["task"] == "T2":
            for j, (name, mask, den) in enumerate([("routine", y >= 0, "y3"), ("conditional", y > 0, "follow")]):
                logits = torch.stack((torch.zeros_like(z[:, j]), z[:, j]), 1)
                if adjust:
                    pr = w["y3_prior"]
                    logits = logits + (torch.stack([pr[0], pr[1:].sum()]) if j == 0 else pr[1:]).log()
                ce = F.cross_entropy(logits, (y > j).long(), reduction="none")
                parts[name] = (
                    ce * ((-torch.expm1(-ce)).pow(gamma) if gamma else 1.0) * w["y3"][y.clamp_min(0)] * mask
                ).sum() / d[den]
        elif c["task"] != "T0":
            parts["birads3"] = terms(z[:, :3], y, w["y3"], gamma, w["y3_prior"] if adjust else None) / d["y3"]
        if c["task"] in ("T0", "T3"):
            aux = c["task"] == "T3"
            parts["birads5"] = (
                terms(z[:, -5:], b["y5"], w["y5"], 0 if aux else gamma, w["y5_prior"] if not aux and adjust else None) / d["y5"]
            )
        if c["task"] == "T4":
            parts["ordinal"] = (ordinal(z.softmax(1), y) * (y >= 0)).sum() / d["ordinal"]
        if c["supervise"]:
            heat = out["heat"].float().flatten(2)
            target = b["loc"].flatten(2)
            inside = (F.softplus(-heat) * target).sum(-1) / target.sum(-1).clamp_min(1)
            outside = (F.softplus(heat) * (1 - target)).sum(-1) / (1 - target).sum(-1).clamp_min(1)
            parts["loc"] = ((inside + outside) * 0.5 * b["loc_valid"]).sum() / d["loc"]
        coeff = {
            "birads5": c["aux_weight"] if c["task"] == "T3" else 1.0,
            "density": c["density_weight"],
            "loc": c["localization_weight"],
            "ordinal": c["ordinal_weight"],
        }
        loss = sum(coeff.get(k, 1) * v for k, v in parts.items())
        return loss, dict(total=loss.detach(), **{k: v.detach() for k, v in parts.items()})
