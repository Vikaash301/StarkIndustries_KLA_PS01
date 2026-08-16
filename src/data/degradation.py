"""
Multi-Component Forward Degradation Engine for Semiconductor Scanning Electron Microscopy (SEM).
Module: src/data/degradation.py
Author: worker_m1_1
Project: KLA Semiconductor Image Restoration Challenge 2026

Simulates:
1. Optical Anti-Aliasing Blur + 2x Spatial Sub-Pixel Decimation (256x256 -> 128x128)
2. Multiplicative Gamma Speckle Noise (sigma_s^2 in [0.010, 0.045])
3. Poisson Electron Shot Noise with Dose Scaling (D in [60, 350] e-/px)
4. Additive Gaussian Sensor Thermal Noise (sigma_g in [0.015, 0.045]) + Spatial Polynomial Haze Field

Provides both PyTorch GPU batch Module and NumPy CPU functions.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import scipy.ndimage as ndimage
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DegradationConfig:
    sigma_blur_min: float = 0.70
    sigma_blur_max: float = 1.30
    sigma_speckle_sq_min: float = 0.010
    sigma_speckle_sq_max: float = 0.045
    dose_min: float = 60.0
    dose_max: float = 350.0
    sigma_gauss_min: float = 0.015
    sigma_gauss_max: float = 0.045
    haze_a0_std: float = 0.010
    haze_a_quad_std: float = 0.005


class SemiconductorDegradationPipeline(nn.Module):
    """
    Vectorized PyTorch GPU/CPU Module for Batch SEM Forward Degradation.
    Maps (B, C, 256, 256) clean ground truth in [0, 1] to (B, C, 128, 128) degraded observation in [-0.28, +2.16].
    """
    def __init__(self, config: Optional[DegradationConfig] = None):
        super().__init__()
        self.config = config or DegradationConfig()

    @staticmethod
    def _gaussian_kernel_2d(sigma: float, ksize: int = 5, device: torch.device = torch.device('cpu')) -> torch.Tensor:
        coords = torch.arange(ksize, dtype=torch.float32, device=device) - (ksize - 1) / 2.0
        g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
        g = g / g.sum()
        kernel = (g.unsqueeze(1) * g.unsqueeze(0)).unsqueeze(0).unsqueeze(0)
        return kernel

    def forward(
        self,
        x: torch.Tensor,
        deterministic_params: Optional[Dict[str, float]] = None
    ) -> torch.Tensor:
        """
        Forward degradation pass.
        Args:
            x: (B, C, 256, 256) float32 tensor in [0, 1]
            deterministic_params: optional dictionary for fixed non-stochastic testing
        Returns:
            y: (B, C, 128, 128) float32 tensor unconstrained in [-0.28, +2.16]
        """
        orig_dim = x.dim()
        if orig_dim == 2:
            x_4d = x.unsqueeze(0).unsqueeze(0)
        elif orig_dim == 3:
            x_4d = x.unsqueeze(0)
        else:
            x_4d = x

        B, C, H, W = x_4d.shape
        assert H == 256 and W == 256, f"Expected 256x256 input, got {H}x{W}"
        device = x_4d.device

        cfg = self.config
        p = deterministic_params or {}

        # ----------------------------------------------------
        # Stage 1: Optical Anti-Aliasing Blur & 2x Decimation
        # ----------------------------------------------------
        sigma_blur = p.get('sigma_blur', float(torch.empty(1).uniform_(cfg.sigma_blur_min, cfg.sigma_blur_max).item()))
        kernel = self._gaussian_kernel_2d(sigma_blur, ksize=5, device=device)
        kernel = kernel.repeat(C, 1, 1, 1)
        blurred = F.conv2d(x_4d, kernel, padding=2, groups=C)
        
        # Sub-pixel sampling jitter
        dx = int(p.get('dx', torch.randint(0, 2, (1,)).item()))
        dy = int(p.get('dy', torch.randint(0, 2, (1,)).item()))
        x_lr = blurred[:, :, dy::2, dx::2]  # (B, C, 128, 128)

        # ----------------------------------------------------
        # Stage 2: Multiplicative Gamma Speckle Noise
        # ----------------------------------------------------
        sigma_s2 = p.get('sigma_s2', float(torch.empty(1).uniform_(cfg.sigma_speckle_sq_min, cfg.sigma_speckle_sq_max).item()))
        k_shape = 1.0 / sigma_s2
        gamma_dist = torch.distributions.Gamma(
            torch.tensor(k_shape, device=device),
            torch.tensor(k_shape, device=device)  # rate=k ensures mean=1.0
        )
        eta_s = gamma_dist.sample(x_lr.shape)
        x_speckle = x_lr * eta_s

        # ----------------------------------------------------
        # Stage 3: Poisson Electron Shot Noise with Dose
        # ----------------------------------------------------
        dose = p.get('dose', float(torch.empty(1).uniform_(cfg.dose_min, cfg.dose_max).item()))
        rate = torch.clamp(x_speckle, min=0.0) * dose
        k_electrons = torch.poisson(rate)
        x_shot = k_electrons / dose

        # ----------------------------------------------------
        # Stage 4: Additive Gaussian Noise & Spatial Haze Field
        # ----------------------------------------------------
        sigma_g = p.get('sigma_g', float(torch.empty(1).uniform_(cfg.sigma_gauss_min, cfg.sigma_gauss_max).item()))
        eta_g = torch.randn_like(x_shot) * sigma_g
        
        # 2D Polynomial Haze Field
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, 128, device=device),
            torch.linspace(-1, 1, 128, device=device),
            indexing='ij'
        )
        grid_x = grid_x.unsqueeze(0).unsqueeze(0)  # (1, 1, 128, 128)
        grid_y = grid_y.unsqueeze(0).unsqueeze(0)
        
        a0 = torch.randn(B, 1, 1, 1, device=device) * cfg.haze_a0_std
        a1 = torch.randn(B, 1, 1, 1, device=device) * cfg.haze_a_quad_std
        a2 = torch.randn(B, 1, 1, 1, device=device) * cfg.haze_a_quad_std
        a3 = torch.randn(B, 1, 1, 1, device=device) * cfg.haze_a_quad_std
        a4 = torch.randn(B, 1, 1, 1, device=device) * cfg.haze_a_quad_std
        haze = a0 + a1 * grid_x + a2 * grid_y + a3 * (grid_x ** 2) + a4 * (grid_y ** 2)

        y = x_shot + eta_g + haze
        
        if orig_dim == 2:
            return y.squeeze(0).squeeze(0)
        elif orig_dim == 3:
            return y.squeeze(0)
        return y


def degrade_sem_numpy(
    img: np.ndarray,
    config: Optional[DegradationConfig] = None,
    seed: Optional[int] = None,
    params: Optional[Dict[str, float]] = None
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Fast NumPy CPU forward degradation function for single 256x256 image.
    """
    assert img.shape == (256, 256), f"Expected (256, 256), got {img.shape}"
    cfg = config or DegradationConfig()
    rng = np.random.RandomState(seed)
    p = params or {}

    # Stage 1: Blur & Decimation
    sigma_blur = p.get('sigma_blur', float(rng.uniform(cfg.sigma_blur_min, cfg.sigma_blur_max)))
    blurred = ndimage.gaussian_filter(img, sigma=sigma_blur)
    dx = int(p.get('dx', rng.randint(0, 2)))
    dy = int(p.get('dy', rng.randint(0, 2)))
    lr = blurred[dy::2, dx::2]  # (128, 128)

    # Stage 2: Speckle Gamma
    sigma_s2 = p.get('sigma_s2', float(rng.uniform(cfg.sigma_speckle_sq_min, cfg.sigma_speckle_sq_max)))
    k_shape = 1.0 / sigma_s2
    theta_scale = sigma_s2
    eta_s = rng.gamma(shape=k_shape, scale=theta_scale, size=lr.shape)
    speckle = lr * eta_s

    # Stage 3: Poisson Shot Noise
    dose = p.get('dose', float(rng.uniform(cfg.dose_min, cfg.dose_max)))
    rate = np.clip(speckle, 0.0, None) * dose
    k_electrons = rng.poisson(rate)
    shot = k_electrons / dose

    # Stage 4: Additive Gaussian Noise & Haze
    sigma_g = p.get('sigma_g', float(rng.uniform(cfg.sigma_gauss_min, cfg.sigma_gauss_max)))
    eta_g = rng.normal(0, sigma_g, size=shot.shape)
    
    y_g, x_g = np.mgrid[-1:1:128j, -1:1:128j]
    a0 = rng.normal(0, cfg.haze_a0_std)
    a1 = rng.normal(0, cfg.haze_a_quad_std)
    a2 = rng.normal(0, cfg.haze_a_quad_std)
    haze = a0 + a1 * x_g + a2 * y_g

    y = shot + eta_g + haze
    
    meta = {
        "sigma_blur": float(sigma_blur),
        "dx": int(dx),
        "dy": int(dy),
        "sigma_s2": float(sigma_s2),
        "dose": float(dose),
        "sigma_g": float(sigma_g)
    }
    return y.astype(np.float32), meta


class PhysicsDegradationPipeline:
    """Forward physical degradation model helper for unit test compatibility."""
    @staticmethod
    def degrade(gt_img: np.ndarray, speckle_scale=0.03, shot_dose=200.0, gauss_sigma=0.03):
        # 1. 2x Decimation (256x256 -> 128x128)
        lr = gt_img[::2, ::2].copy()
        # 2. Multiplicative Gamma speckle
        if speckle_scale > 0:
            k = 1.0 / speckle_scale
            speckle = np.random.gamma(shape=k, scale=speckle_scale, size=lr.shape).astype(np.float32)
            noisy = lr * speckle
        else:
            noisy = lr
        # 3. Poisson shot noise
        if shot_dose > 0:
            lam = np.clip(noisy, 0.0, None) * shot_dose
            shot = np.random.poisson(lam) / shot_dose
        else:
            shot = noisy
        # 4. Additive Gaussian noise
        gauss = np.random.normal(0.0, gauss_sigma, size=lr.shape).astype(np.float32)
        out = shot + gauss
        return out.astype(np.float32)
