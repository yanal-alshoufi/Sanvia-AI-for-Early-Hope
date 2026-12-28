"""The forward API accepts no target, label or lesion mask."""

import torch
from torch import nn

from sanvia.models.classification_heads import ClassificationHead
from sanvia.models.fusion import AgeBranch, FusionBlock

from .backbones import Encoder, tokens
from .localization import patches


class CrossView(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(dim, 256), nn.LayerNorm(256))
        self.position = nn.Parameter(torch.randn(1, 16, 256) * 0.02)
        self.attend = nn.MultiheadAttention(256, 4, dropout=0.2, batch_first=True)
        self.out = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, dim))

    def forward(self, x):
        z = self.project(x) + self.position
        other = z.view(-1, 2, 16, 256).flip(1).flatten(0, 1)
        return self.out(z + self.attend(z, other, other, need_weights=False)[0]).mean(1)


class SANVIAGlobalLocal(nn.Module):
    def __init__(self, c, normalizer, pre, encoder=Encoder):
        super().__init__()
        self.c, self.normalizer, self.pre = c, normalizer, pre
        self.encoders = nn.ModuleList([encoder(k) for k in (c["encoder"], c["second"]) if k])
        first = self.encoders[0]
        width = first.dim
        self.cross = CrossView(width) if c["cross"] else None
        if c["local"]:
            self.attention = nn.Sequential(nn.Conv2d(first.mid, 64, 1), nn.GroupNorm(8, 64), nn.GELU(), nn.Conv2d(64, 1, 1))
            self.context = nn.Sequential(nn.LayerNorm(first.mid), nn.Linear(first.mid, 256))
            self.patch = nn.Sequential(nn.LayerNorm(self.encoders[-1].dim), nn.Linear(self.encoders[-1].dim, 256, bias=False))
            width += 512
        self.fusion = FusionBlock(2 * width, 512, 0.3)
        self.age = AgeBranch(16, 16)
        self.birads = ClassificationHead(528, 5, 0.2)
        self.density = ClassificationHead(528, 4, 0.2)

    def merge(self, global_view, second):
        return global_view

    def encode(self, net, x):
        if self.c["channels_last"]:
            x = x.contiguous(memory_format=torch.channels_last)
        return net(x)

    def forward(self, images=None, age=None, refs=None, features=None):
        c = self.c
        out = {}
        if features is None:
            if images.ndim != 5 or images.shape[1:3] != (2, 3):
                raise ValueError("Expected [B,2,3,H,W]")
            x = images.flatten(0, 1)
            encoded = self.encode(self.encoders[0], x)
            main = tokens(encoded) if self.cross else encoded[0][:, None]
            mid = encoded[1]
            second = self.encode(self.encoders[1], x)[0] if c["second"] and not c["local"] else None
        else:
            if not c["screen"]:
                raise ValueError("Feature cache forbidden for full training")
            main = features[0].flatten(0, 1)
            second = features[1].flatten(0, 1)[:, 0] if len(features) > 1 else None
        view = main[:, 0]
        if self.cross:
            view = view + self.cross(main[:, 1:])
        view = self.merge(view, second)
        if c["local"]:
            logits = self.attention(mid).float().squeeze(1)
            out["heat"] = logits.reshape(-1, 2, *logits.shape[-2:])
            weights = logits.flatten(1).softmax(-1)
            pooled = (mid.flatten(2) * weights[:, None]).sum(-1)
            local = view.new_zeros(len(view), 256)
            if refs:
                crops, idx, out["regions"] = patches(
                    out["heat"], [r for pair in refs for r in pair], c, self.normalizer, self.pre
                )
                if crops is not None:
                    vals = self.patch(self.encode(self.encoders[-1], crops)[0])
                    ids = torch.tensor(idx, device=view.device)
                    local = (
                        local.index_add(0, ids, vals.to(local.dtype))
                        / torch.bincount(ids, minlength=len(view)).clamp_min(1)[:, None]
                    )
            view = torch.cat([view, self.context(pooled), local], 1)
        z = self.fusion(view.reshape(-1, 2 * view.size(-1)))
        if age is None:
            age = z.new_tensor([0.0, 1.0]).expand(len(z), 2)
        z = torch.cat([z, self.age(age)], 1)
        return dict(out, birads=self.birads(z), density=self.density(z))


class SANVIAHybrid(SANVIAGlobalLocal):
    def __init__(self, c, normalizer, pre, encoder=Encoder):
        super().__init__(c, normalizer, pre, encoder)
        d = self.encoders[0].dim
        self.global_proj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        if not c["local"]:
            self.cnn_proj = nn.Sequential(nn.LayerNorm(self.encoders[-1].dim), nn.Linear(self.encoders[-1].dim, d))
            self.gate = nn.Parameter(torch.zeros(d))

    def merge(self, global_view, second):
        x = self.global_proj(global_view)
        if self.c["local"]:
            return x
        return torch.lerp(x, self.cnn_proj(second), self.gate.sigmoid().to(x.dtype))


def build_model(c, td, encoder=Encoder):
    cls = SANVIAHybrid if c["second"] else SANVIAGlobalLocal
    return cls(c, td.normalizer, td.extras["protocol"]["preprocessing"], encoder)
