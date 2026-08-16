"""
Advanced Lateral Metrology Transforms:
1. AdaptiveDynamicQuantileNormalizer: Per-sample dynamic quantile boundary scaling.
2. AntiRingingSpatialFrequencyGate: Spatial-frequency confidence gating to eliminate Gibbs ringing on aperiodic defects.
Module: src/transforms/anti_ringing.py
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class AdaptiveDynamicQuantileNormalizer(nn.Module):
    """
    Computes per-sample empirical quantiles (q_low, q_high) dynamically on-the-fly.
    Prevents sensor gain shifts from causing dynamic range clipping or loss of defect contrast.
    """
    def __init__(self, q_low: float = 0.001, q_high: float = 0.999, eps: float = 1e-6):
        super().__init__()
        self.q_low = q_low
        self.q_high = q_high
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, C, H, W)
        B, C, H, W = x.shape
        x_flat = x.view(B, C, -1)
        
        # Calculate dynamic quantiles per sample
        ql = torch.quantile(x_flat, self.q_low, dim=-1, keepdim=True).unsqueeze(-1)
        qh = torch.quantile(x_flat, self.q_high, dim=-1, keepdim=True).unsqueeze(-1)
        
        # Scale into normalized range with soft tanh saturation at extreme outliers
        scale = qh - ql + self.eps
        normed = (x - ql) / scale
        
        # Smooth soft margin for extreme outliers < 0 or > 1
        compressed = torch.where(
            normed < 0.0,
            0.1 * torch.tanh(normed / 0.1),
            torch.where(
                normed > 1.0,
                1.0 + 0.1 * torch.tanh((normed - 1.0) / 0.1),
                normed
            )
        )
        return compressed

class AntiRingingSpatialFrequencyGate(nn.Module):
    """
    Anti-Ringing Confidence Gate:
    Blends spatial depthwise predictions (S-NAFNet) with spectral Fourier predictions (FFT-Net)
    using local gradient variance to prevent Gibbs oscillations on aperiodic defect boundaries.
    """
    def __init__(self, high_freq_threshold: float = 0.15):
        super().__init__()
        self.threshold = high_freq_threshold
        # Sobel kernel for local spatial edge/defect energy detection
        sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]).view(1, 1, 3, 3)
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

    def forward(self, spatial_pred: torch.Tensor, spectral_pred: torch.Tensor) -> torch.Tensor:
        # Detect localized high-frequency transients/defects
        gx = F.conv2d(spatial_pred, self.sobel_x, padding=1)
        gy = F.conv2d(spatial_pred, self.sobel_y, padding=1)
        grad_mag = torch.sqrt(gx**2 + gy**2 + 1e-8)
        
        # High gradient transients indicate aperiodic sharp defect edges -> higher spatial weight (0.75)
        # Smooth periodic background -> balanced spectral harmonic weight (0.50)
        spatial_weight = torch.sigmoid((grad_mag - self.threshold) * 10.0) * 0.35 + 0.50
        fused = spatial_weight * spatial_pred + (1.0 - spatial_weight) * spectral_pred
        return torch.clamp(fused, 0.0, 1.0)
