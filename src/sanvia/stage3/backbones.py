"""Explicit ImageNet-1K encoders. A failed weight load is fatal."""

import hashlib
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import nn

from sanvia.stage2.stage1_artifacts import require

from .environment import check

check()
import timm  # noqa: E402
from torchvision import models  # noqa: E402

TV = {
    "F0": ("convnext_tiny", models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1),
    "F2": ("swin_v2_t", models.Swin_V2_T_Weights.IMAGENET1K_V1),
    "F3": ("swin_v2_s", models.Swin_V2_S_Weights.IMAGENET1K_V1),
}
V2 = {"F1": "convnextv2_tiny.fcmae_ft_in1k", "F4": "convnextv2_base.fcmae_ft_in1k"}


def checksum(module):
    h = hashlib.sha256()
    for name, t in module.state_dict().items():
        h.update(name.encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class Encoder(nn.Module):
    def __init__(self, arm, pretrained=True):
        super().__init__()
        self.arm = arm
        self.swin = arm in ("F2", "F3")
        if arm in TV:
            ident, weights = TV[arm]
            net = getattr(models, ident)(weights=weights if pretrained else None)
            self.body = net.features
            self.norm = net.norm if self.swin else net.classifier[0]
            self.dim = net.head.in_features if self.swin else net.classifier[-1].in_features
            self.mid = self.dim // 2
            source = weights.url
            tag = str(weights)
            transform = weights.transforms()
            mean, std = transform.mean, transform.std
            recipe = str(transform)
        else:
            ident = V2[arm]
            require(
                timm.is_model(ident) and ident in timm.list_models("convnextv2*", pretrained=True), "Unavailable timm checkpoint"
            )
            net = timm.create_model(ident, pretrained=pretrained, num_classes=0)
            self.body = nn.Sequential(net.stem, *net.stages)
            self.norm = nn.Sequential(net.norm_pre, net.head)
            self.dim = net.num_features
            self.mid = net.feature_info[-2]["num_chs"]
            conf = net.pretrained_cfg
            mean, std = conf["mean"], conf["std"]
            tag = ident
            source = conf.get("hf_hub_id") or conf["url"]
            recipe = {k: conf.get(k) for k in ("input_size", "crop_pct", "interpolation")}
        require(list(mean) == [0.485, 0.456, 0.406] and list(std) == [0.229, 0.224, 0.225], "Unexpected pretrained normalization")
        self.depths = [len(stage.blocks) if arm in V2 else len(stage) for stage in self.stages()]
        require(len(self.depths) == 4 and (arm != "F0" or self.depths == [3, 3, 9, 3]), "Unexpected encoder stages")
        self.info = dict(
            arm=arm,
            model=ident,
            source=source if pretrained else None,
            weights=tag if pretrained else "RANDOM_TEST_ONLY",
            pretrained=pretrained,
            dataset="ImageNet-1K" if pretrained else None,
            mean=mean,
            std=std,
            recipe=recipe,
            dimension=self.dim,
            mid=self.mid,
            depths=self.depths,
            parameters=sum(p.numel() for p in self.parameters()),
            sha256=checksum(self),
        )
        self.set_phase(0)

    def stages(self):
        return list(self.body)[1:] if self.arm in V2 else list(self.body)[1::2]

    def set_phase(self, count):
        self.count = count
        self.requires_grad_(False)
        self.start = len(self.body) - count * (1 if self.arm in V2 else 2)
        if count:
            self.norm.requires_grad_(True)
            for layer in list(self.body)[self.start :]:
                layer.requires_grad_(True)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode and self.count > 0)
        for layer in list(self.body)[: self.start]:
            layer.eval()
        return self

    def forward(self, x):
        # Shifted-window attention in FP32 follows Stage 2B's stability policy.
        with torch.autocast("cuda", enabled=False) if self.swin and x.is_cuda else nullcontext():
            if self.swin:
                x = x.float()
            for layer in self.body:
                x = layer(x)
                if layer is self.stages()[-2]:
                    mid = x.permute(0, 3, 1, 2) if self.swin else x
            if self.swin:
                spatial = self.norm(x).permute(0, 3, 1, 2)
                pooled = spatial.mean((2, 3))
            else:
                spatial = x
                pooled = self.norm(x if self.arm in V2 else F.adaptive_avg_pool2d(x, 1)).flatten(1)
            return pooled, mid, spatial


def tokens(encoded):
    pool, _, spatial = encoded
    return torch.cat([pool[:, None], F.adaptive_avg_pool2d(spatial, 4).flatten(2).transpose(1, 2)], 1)
