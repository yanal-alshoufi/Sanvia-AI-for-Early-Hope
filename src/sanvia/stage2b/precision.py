"""Shared, transactional AMP updates for the source and target loops."""

import math
from types import MethodType

import torch
from torchvision.models.swin_transformer import ShiftedWindowAttentionV2

from sanvia.stage2.stage1_artifacts import require

INITIAL_SCALE = 1024.0
MAX_RETRIES = 12


def _fp32_attention(module, x):
    # Swin V2 normalizes padded zero keys with an epsilon too small for FP16.
    with torch.autocast(x.device.type, enabled=False):
        return ShiftedWindowAttentionV2.forward(module, x.float())


def protect_attention(model, amp):
    """Use an instance-local FP32 region without changing parameters or export keys."""
    if amp:
        for module in model.modules():
            if isinstance(module, ShiftedWindowAttentionV2):
                module.forward = MethodType(_fp32_attention, module)


def make_scaler(device, enabled):
    # CPU scaling is used only in small synthetic tests. Real fits require CUDA.
    return torch.amp.GradScaler(device.type, enabled=enabled, init_scale=INITIAL_SCALE)


def update(model, optimizer, scaler, clip, backward):
    """Commit a complete accumulation window once, replaying overflows in memory.

    The closure uses already augmented batches, returns attempt-local diagnostics
    and has no side effects on the scheduler, data cursor or contrastive queue.
    Only Torch stochastic layers and BatchNorm buffers change during forward.
    """
    amp = scaler.is_enabled()
    if amp:
        device = next(model.parameters()).device
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
        buffers = [
            (b, b.detach().clone())
            for m in model.modules()
            if m.training and isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
            for b in m.buffers(recurse=False)
        ]
    for attempt in range(MAX_RETRIES + 1):
        optimizer.zero_grad(set_to_none=True)
        result = backward()
        scaler.unscale_(optimizer)
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=not amp))
        if math.isfinite(norm):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            return result, norm, attempt
        # unscale_ recorded any nonfinite gradient. Do not step even if the
        # norm alone overflowed. In that case shrinking the scale cannot help.
        before = scaler.get_scale()
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, device)
        with torch.no_grad():
            for buffer, checkpoint in buffers:
                buffer.copy_(checkpoint)
        require(0 < scaler.get_scale() < before, "Invalid unscaled gradient norm")
    raise FloatingPointError("FP16 overflow persisted. No optimizer update committed.")
