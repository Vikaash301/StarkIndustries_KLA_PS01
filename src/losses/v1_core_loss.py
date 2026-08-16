"""V1 core loss for the KLA semiconductor 2x restoration tournament.

L_V1 = L_Char + 0.15 * L_multiscale_gradient + 0.10 * L_measurement

Per-architecture training scripts import `v1_core_loss(pred, gt, lr_input)` and
should NOT edit this file (single shared module, edited by the coordinator only
to avoid concurrent-writer conflicts across the parallel architecture agents).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def charbonnier(pred: torch.Tensor, gt: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return torch.sqrt((pred - gt) ** 2 + eps ** 2).mean()


def _gradients(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    gx = x[:, :, :, 1:] - x[:, :, :, :-1]
    gy = x[:, :, 1:, :] - x[:, :, :-1, :]
    return gx, gy


def multiscale_gradient_loss(pred: torch.Tensor, gt: torch.Tensor, scales: tuple[float, ...] = (1.0, 0.5, 0.25)) -> torch.Tensor:
    loss = pred.new_zeros(())
    p, g = pred, gt
    for i, scale in enumerate(scales):
        if i > 0:
            p = F.avg_pool2d(p, 2)
            g = F.avg_pool2d(g, 2)
        pgx, pgy = _gradients(p)
        ggx, ggy = _gradients(g)
        loss = loss + (pgx - ggx).abs().mean() + (pgy - ggy).abs().mean()
    return loss / len(scales)


def measurement_loss(pred: torch.Tensor, lr_input: torch.Tensor) -> torch.Tensor:
    """Re-degrade pred (2x avg-pool as the fitted downsampler stand-in) and
    compare against the actual LR observation. Robust (Charbonnier) residual
    since the LR input itself is noisy."""
    re_degraded = F.avg_pool2d(pred, 2)
    return charbonnier(re_degraded, lr_input)


def v1_core_loss(pred: torch.Tensor, gt: torch.Tensor, lr_input: torch.Tensor) -> tuple[torch.Tensor, dict]:
    l_char = charbonnier(pred, gt)
    l_struct = multiscale_gradient_loss(pred, gt)
    l_meas = measurement_loss(pred, lr_input)
    total = l_char + 0.15 * l_struct + 0.10 * l_meas
    return total, {
        "char": l_char.item(),
        "struct": l_struct.item(),
        "meas": l_meas.item(),
        "total": total.item(),
    }
