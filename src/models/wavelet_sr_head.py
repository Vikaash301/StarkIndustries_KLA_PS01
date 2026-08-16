"""
Palasantzas Roughness-Constrained Wavelet Super-Resolution Head.
Module: src/models/wavelet_sr_head.py
Author: Signal Processing & Wavelet Metrology Specialist

Implements:
1. Exact, differentiable, orthonormal 2D Haar DWT and IDWT modules.
2. Palasantzas LER PSD energy bounder to prevent unphysical high-frequency hallucinations.
3. Wavelet-domain 2x Super-Resolution Head to eliminate PixelShuffle checkerboard artifacts.
"""

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class HaarDWT2D(nn.Module):
    """
    Exact 2D Discrete Haar Wavelet Transform (DWT).
    Decomposes (B, C, 2H, 2W) -> LL, LH, HL, HH each of shape (B, C, H, W).
    Orthonormal scaling factor 0.5 preserves Parseval energy.
    """
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]

        ll = 0.5 * (x00 + x01 + x10 + x11)
        lh = 0.5 * (-x00 - x01 + x10 + x11)  # Horizontal edges / Vertical freq
        hl = 0.5 * (-x00 + x01 - x10 + x11)  # Vertical edges / Horizontal freq
        hh = 0.5 * (x00 - x01 - x10 + x11)   # Diagonal details / Corner freq

        return ll, lh, hl, hh


class HaarIDWT2D(nn.Module):
    """
    Exact 2D Inverse Discrete Haar Wavelet Transform (IDWT).
    Reconstructs LL, LH, HL, HH of shape (B, C, H, W) -> (B, C, 2H, 2W).
    """
    def __init__(self):
        super().__init__()

    def forward(
        self,
        ll: torch.Tensor,
        lh: torch.Tensor,
        hl: torch.Tensor,
        hh: torch.Tensor
    ) -> torch.Tensor:
        b, c, h, w = ll.shape
        out = torch.zeros((b, c, 2 * h, 2 * w), dtype=ll.dtype, device=ll.device)

        x00 = 0.5 * (ll - lh - hl + hh)
        x01 = 0.5 * (ll - lh + hl - hh)
        x10 = 0.5 * (ll + lh - hl - hh)
        x11 = 0.5 * (ll + lh + hl + hh)

        out[:, :, 0::2, 0::2] = x00
        out[:, :, 0::2, 1::2] = x01
        out[:, :, 1::2, 0::2] = x10
        out[:, :, 1::2, 1::2] = x11

        return out


class PalasantzasPSDBounder(nn.Module):
    """
    Physical Palasantzas LER/LWR PSD Energy Bounding Module.
    """
    def __init__(
        self,
        sigma_ler: float = 1.5,
        xi: float = 15.0,
        alpha: float = 0.7,
        learnable: bool = True
    ):
        super().__init__()
        if learnable:
            self.log_sigma = nn.Parameter(torch.tensor(math.log(max(sigma_ler, 1e-4))))
            self.log_xi = nn.Parameter(torch.tensor(math.log(max(xi, 1e-4))))
            self.alpha = nn.Parameter(torch.tensor(float(alpha)))
        else:
            self.register_buffer("log_sigma", torch.tensor(math.log(max(sigma_ler, 1e-4))))
            self.register_buffer("log_xi", torch.tensor(math.log(max(xi, 1e-4))))
            self.register_buffer("alpha", torch.tensor(float(alpha)))

    def compute_psd_band_energy(self, f_min: float = 0.25, f_max: float = 0.50, num_points: int = 64) -> torch.Tensor:
        sigma = torch.exp(self.log_sigma)
        xi = torch.exp(self.log_xi)
        alpha = torch.clamp(self.alpha, 0.1, 1.0)

        freqs = torch.linspace(f_min, f_max, num_points, device=self.log_sigma.device)
        denom = (1.0 + (2.0 * math.pi * freqs * xi) ** 2) ** ((1.0 + 2.0 * alpha) / 2.0)
        psd = (2.0 * (sigma ** 2) * xi) / denom
        
        df = (f_max - f_min) / (num_points - 1)
        energy_integral = torch.sum(2.0 * math.pi * freqs * psd) * df
        return energy_integral

    def forward(
        self,
        lh: torch.Tensor,
        hl: torch.Tensor,
        hh: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        max_energy = self.compute_psd_band_energy()
        t_max = torch.sqrt(torch.clamp(max_energy, min=1e-6) * 2.0)

        t_max_lh = t_max
        t_max_hl = t_max
        t_max_hh = t_max * 0.7071

        lh_bounded = t_max_lh * torch.tanh(lh / (t_max_lh + 1e-6))
        hl_bounded = t_max_hl * torch.tanh(hl / (t_max_hl + 1e-6))
        hh_bounded = t_max_hh * torch.tanh(hh / (t_max_hh + 1e-6))

        return lh_bounded, hl_bounded, hh_bounded


class PalasantzasWaveletSRHead(nn.Module):
    """
    Palasantzas Roughness-Constrained Wavelet Super-Resolution Upscaling Head.
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int = 1,
        sigma_ler: float = 1.5,
        xi: float = 15.0,
        alpha: float = 0.7
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.dwt = HaarDWT2D()
        self.idwt = HaarIDWT2D()
        self.psd_bounder = PalasantzasPSDBounder(sigma_ler=sigma_ler, xi=xi, alpha=alpha)

        self.ll_head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, 1, 1, bias=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=True)
        )

        self.lh_head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, 3, 1, 1, bias=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(in_channels // 2, out_channels, 3, 1, 1, bias=True)
        )
        self.hl_head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, 3, 1, 1, bias=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(in_channels // 2, out_channels, 3, 1, 1, bias=True)
        )
        self.hh_head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, 3, 1, 1, bias=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(in_channels // 2, out_channels, 3, 1, 1, bias=True)
        )

        self.res_scale = nn.Parameter(torch.ones(1) * 0.1)

    def forward(self, feat: torch.Tensor, lr_input: Optional[torch.Tensor] = None) -> torch.Tensor:
        pred_ll = self.ll_head(feat)
        pred_lh = self.lh_head(feat)
        pred_hl = self.hl_head(feat)
        pred_hh = self.hh_head(feat)

        bounded_lh, bounded_hl, bounded_hh = self.psd_bounder(pred_lh, pred_hl, pred_hh)
        hr_synthesized = self.idwt(pred_ll, bounded_lh, bounded_hl, bounded_hh)

        if lr_input is not None:
            bicubic_base = F.interpolate(lr_input, scale_factor=2.0, mode='bicubic', align_corners=False)
            hr_out = bicubic_base + self.res_scale * hr_synthesized
        else:
            hr_out = hr_synthesized

        return hr_out
