"""Architecture-aware source policies and exact target tensor accounting."""

from sanvia.models.backbone_factory import get_backbone_spec
from sanvia.models.multitask_model import build_model
from sanvia.stage2.stage1_artifacts import require


def structure(bb):
    net = bb.net
    kind = bb.spec.builder
    if kind == "resnet50":
        stages = [net.layer1, net.layer2, net.layer3, net.layer4]
        expected = [3, 4, 6, 3]
        norm = []
        transition = []
    else:
        require(kind in ("convnext_tiny", "swin_v2_t"), "Unsupported feature extractor")
        conv = kind == "convnext_tiny"
        expected = [3, 3, 9, 3] if conv else [2, 2, 6, 2]
        stages = [net.features[i] for i in (1, 3, 5, 7)]
        norm = [net.classifier[0] if conv else net.norm]
        transition = [net.features[6]]
    require(list(map(len, stages)) == expected, "Unreviewed backbone layout")
    return stages, norm, transition


def activate(model, phase: str):
    require(phase in ("head", "last", "tail", "full"), "Unknown phase")
    model.set_phase(phase != "full")
    if phase in ("last", "tail"):
        stages, norm, transition = structure(model.backbone)
        modules = [stages[-1], *norm]
        if phase == "tail":
            modules.extend([*transition, *list(stages[-2])[-3:]])
        for module in modules:
            module.requires_grad_(True).train()
    if hasattr(model, "projection"):
        model.projection.requires_grad_(phase == "full")


def inventory(model):
    bb = model.backbone
    blocks = [block for stage in structure(bb)[0] for block in stage]
    states = [[p.requires_grad for p in block.parameters()] for block in blocks]
    total = sum(p.numel() for p in bb.parameters())
    enabled = [p for p in bb.parameters() if p.requires_grad]
    n = sum(p.numel() for p in enabled)
    params = [name for name, p in model.named_parameters() if p.requires_grad]
    return dict(
        total=total,
        trainable=n,
        frozen=total - n,
        percent=100 * n / total,
        tensors=len(enabled),
        model_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        blocks=len(blocks),
        full_blocks=sum(map(all, states)),
        partial_blocks=sum(any(x) and not all(x) for x in states),
        modules=sorted({name.rsplit(".", 1)[0] for name in params}),
        parameters=params,
    )


def inspect(cfg, name, age=True):
    from sanvia.stage2.source_model import SourceModel

    model = build_model(get_backbone_spec(cfg, name), cfg["training"], age, pretrained=False)
    table = {}
    for epoch in (4, 5, 6, 7):
        model.unfreeze_top_fraction((epoch - 4) / 3)
        table[f"target-{epoch}"] = inventory(model)
    src = SourceModel(model.backbone, {})
    for phase in ("head", "last", "tail", "full"):
        activate(src, phase)
        table["encoder-" + phase] = inventory(src)
    return table
