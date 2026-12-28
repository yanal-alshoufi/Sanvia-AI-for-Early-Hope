"""Accumulate sums over microbatches with denominators for the whole effective batch."""

import torch
import torch.nn.functional as F

TASKS = ("birads", "density")


def denominators(batches, weights):
    out = {}
    for t in TASKS:
        labels = torch.cat([b[t][b[t + "_mask"]] for b in batches])
        out[t] = float(weights[t][labels].sum()) or 1.0
        if t == "birads":
            out["ordinal"] = max(1, len(labels))
    out["localization"] = max(1, sum(int(b["loc"].flatten(2).any(-1).sum()) for b in batches if "loc" in b))
    out["spread"] = sum(2 * len(b["age"]) for b in batches)
    return out


def ordinal(logits, y):
    cdf = logits.float().softmax(-1).cumsum(-1)[:, :-1]
    truth = y[:, None] <= torch.arange(4, device=y.device)
    return (cdf - truth.float()).square().mean(-1)


def loss(out, b, weights, den, c):
    parts = {}
    for t in TASKS:
        y = b[t].masked_fill(~b[t + "_mask"], -1)
        parts[t] = F.cross_entropy(out[t].float(), y, weight=weights[t], ignore_index=-1, reduction="sum") / den[t]
    total = sum(parts.values())
    if c["ordinal"]:
        parts["ordinal"] = (ordinal(out["birads"], b["birads"]) * b["birads_mask"]).sum() / den["ordinal"]
        total = total + c["ordinal_weight"] * parts["ordinal"]
    if "heat" in out:
        heat = out["heat"].float().flatten(2)
        parts["spread"] = F.relu(0.05 - heat.std(-1, unbiased=False)).sum() / den["spread"]
        total = total + 0.01 * parts["spread"]
        if c["supervise"]:
            target = b["loc"].flatten(2)
            n = target.sum(-1)
            pos = (F.softplus(-heat) * target).sum(-1) / n.clamp_min(1)
            neg = (F.softplus(heat) * (1 - target)).sum(-1) / (target.size(-1) - n).clamp_min(1)
            parts["localization"] = ((pos + neg) * 0.5 * (n > 0)).sum() / den["localization"]
            total = total + c["localization_weight"] * parts["localization"]
    return total, dict(total=total.detach(), **{k: v.detach() for k, v in parts.items()})
