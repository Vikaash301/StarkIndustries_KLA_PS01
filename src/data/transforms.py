"""
Metrology-Grade Physics Transforms & Dynamic Range Conditioning
Module: src/data/transforms.py
Author: worker_m1_1
Project: KLA Semiconductor Image Restoration Challenge 2026

Contains:
- Float32PassThrough (Preserves unconstrained native dynamic range)
- RobustQuantileNormalizer (Quantile-preserving dynamic range conditioning & soft compression)
- HomomorphicTransform (Multiplicative speckle log-domain decoupling with safe offset)
- GeneralizedAnscombeTransform (Mixed Poisson-Gaussian variance stabilization & inverses)
- PhysicsTensorBuilder (3-channel tensor construction [Y, Homo, GAT])
- DWT2D & IDWT2D (Haar 2D Discrete Wavelet Transform modules)
- Complete NumPy equivalents for offline pre-processing and CPU pipelines.
"""

import math
from typing import Tuple, Union, List, Optional, Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# PyTorch Differentiable Modules (GPU / CPU)
# ============================================================================

class Float32PassThrough(nn.Module):
    """
    Passes raw float32 tensors without destructive hard clipping or scaling.
    Preserves negative valley thermal noise and super-unity speckle/blooming peaks.
    """
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype != torch.float32:
            x = x.to(torch.float32)
        return x


class RobustQuantileNormalizer(nn.Module):
    """
    Robust Quantile-Preserving Dynamic Range Normalizer & Soft Compressor.
    
    Supports:
    1. Soft compression mode (smooth tanh shoulder around 0.5 preserving monotonicity).
    2. Quantile scaling mode: Y_norm = (Y - q_low) / (q_high - q_low + eps).
    3. Hard clipping mode: clamp(x, lower_clip, upper_clip).
    4. Exact affine inversion via .inverse(normed, ql, scale).
    """
    def __init__(
        self,
        lower_clip: Optional[float] = None,
        upper_clip: Optional[float] = None,
        soft_compression: bool = False,
        q_low: float = 0.005,
        q_high: float = 0.995,
        eps: float = 1e-6,
        mode: str = 'sample',
        global_q_low: float = -0.0622,
        global_q_high: float = 1.4839
    ):
        super().__init__()
        self.lower_clip = lower_clip if lower_clip is not None else -0.2
        self.upper_clip = upper_clip if upper_clip is not None else 2.0
        self.soft_compression = soft_compression
        self.q_low = q_low
        self.q_high = q_high
        self.eps = eps
        self.mode = mode
        
        self.register_buffer('global_ql', torch.tensor(global_q_low, dtype=torch.float32))
        self.register_buffer('global_qh', torch.tensor(global_q_high, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward normalization / compression.
        """
        if self.soft_compression:
            centered = x - 0.5
            scaled = torch.tanh(centered * 1.5) / 1.5 + 0.5
            return scaled
        
        return torch.clamp(x, self.lower_clip, self.upper_clip)

    def normalize_with_params(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Computes normalized tensor along with lower quantile and scale factor for exact inversion.
        """
        orig_dim = x.dim()
        if orig_dim == 2:
            x_4d = x.unsqueeze(0).unsqueeze(0)
        elif orig_dim == 3:
            x_4d = x.unsqueeze(0)
        else:
            x_4d = x

        b, c, h, w = x_4d.shape
        if self.mode == 'sample':
            with torch.no_grad():
                x_flat = x_4d.view(b, c, -1)
                ql = torch.quantile(x_flat, self.q_low, dim=-1, keepdim=True).unsqueeze(-1)  # (B, C, 1, 1)
                qh = torch.quantile(x_flat, self.q_high, dim=-1, keepdim=True).unsqueeze(-1)  # (B, C, 1, 1)
                scale = qh - ql + self.eps
        else:
            ql = self.global_ql.view(1, 1, 1, 1).to(x.device).expand(b, c, 1, 1)
            qh = self.global_qh.view(1, 1, 1, 1).to(x.device).expand(b, c, 1, 1)
            scale = qh - ql + self.eps

        normed = (x_4d - ql) / scale

        if orig_dim == 2:
            return normed.squeeze(0).squeeze(0), ql.squeeze(0).squeeze(0), scale.squeeze(0).squeeze(0)
        elif orig_dim == 3:
            return normed.squeeze(0), ql.squeeze(0), scale.squeeze(0)
        return normed, ql, scale

    def inverse(self, normed: torch.Tensor, ql: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """Exact affine inverse reconstruction."""
        return normed * scale + ql


class HomomorphicTransform(nn.Module):
    """
    Homomorphic Log-Domain Transform for Multiplicative Speckle Decoupling.
    Converts multiplicative noise into additive separable noise:
      log(Y + shift) = log(X) + log(Speckle) + ...
    
    Supports:
    - Tuple return (x_log, shift) when initialized with return_shift=True or by default.
    - Safe offset c=0.5 formulation: T_homo(Y) = log(1 + max(0, Y + c)).
    - Exact inversion: ht.inverse(x_log, shift).
    """
    def __init__(self, c: float = 0.5, eps: float = 1e-4, return_shift: bool = True):
        super().__init__()
        self.c = c
        self.eps = eps
        self.return_shift = return_shift

    def forward(self, x: torch.Tensor) -> Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        # Determine shift per sample/batch to guarantee strictly positive argument
        if x.dim() >= 2:
            min_val = torch.amin(x, dim=(-2, -1), keepdim=True)
        else:
            min_val = torch.min(x)
        shift = torch.clamp(-min_val + self.eps, min=self.eps)
        x_pos = x + shift
        x_log = torch.log(x_pos)

        if self.return_shift:
            return x_log, shift
        return x_log

    def forward_safe(self, x: torch.Tensor) -> torch.Tensor:
        """Standard fixed offset c=0.5 log1p formulation: log(1 + max(0, x + c))."""
        x_shifted = torch.relu(x + self.c)
        return torch.log1p(x_shifted)

    def inverse(self, x_log: torch.Tensor, shift: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Inverse log transform."""
        if shift is not None:
            return torch.exp(x_log) - shift
        return torch.expm1(x_log) - self.c


class GeneralizedAnscombeTransform(nn.Module):
    """
    Generalized Anscombe Transform (GAT) for Mixed Poisson-Gaussian Noise.
    Forward:
        f_GAT(Y) = (2 / alpha) * sqrt(max(eps, alpha * Y + (3/8)*alpha^2 + sigma_g^2 - alpha * mu_g))
        
    Stabilizes conditional variance to Var[f_GAT(Y)] approx 1.0.
    
    Inverses:
    - inverse_algebraic: Exact closed-form algebraic inverse.
    - inverse_unbiased: Mäkitalo-Foi asymptotic series expansion eliminating expectation bias.
    """
    def __init__(
        self,
        alpha: float = 1.0,
        sigma_g: float = 0.03,
        mu_g: float = 0.0,
        eps: float = 1e-8
    ):
        super().__init__()
        self.alpha = alpha
        self.sigma_g = sigma_g
        self.mu_g = mu_g
        self.eps = eps
        
        # Precompute constants
        self.c1 = (3.0 / 8.0) * (alpha ** 2) + (sigma_g ** 2) - alpha * mu_g
        self.scale_fwd = 2.0 / alpha
        self.inv_alpha = 1.0 / alpha
        self.sqrt_3_2 = math.sqrt(1.5)  # sqrt(3/2) approx 1.22474487

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        radicand = self.alpha * x + self.c1
        radicand_safe = torch.clamp(radicand, min=self.eps)
        return self.scale_fwd * torch.sqrt(radicand_safe)

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        """Default inverse maps to algebraic inverse."""
        return self.inverse_algebraic(z)

    def inverse_algebraic(self, z: torch.Tensor) -> torch.Tensor:
        """Algebraic closed-form inverse."""
        val = (self.alpha * z / 2.0) ** 2 - self.c1
        return val * self.inv_alpha

    def inverse_unbiased(self, z: torch.Tensor) -> torch.Tensor:
        """Mäkitalo-Foi unbiased asymptotic inverse series."""
        z_safe = torch.clamp(z, min=1e-4)
        term1 = 0.25 * (z ** 2)
        term2 = 0.25 * self.sqrt_3_2 / z_safe
        term3 = - (11.0 / 8.0) / (z_safe ** 2)
        term4 = (5.0 / 8.0) * self.sqrt_3_2 / (z_safe ** 3)
        val = term1 + term2 + term3 + term4 - self.c1
        return val * self.inv_alpha


class PhysicsTensorBuilder(nn.Module):
    """
    Builds Multi-Channel Physics Tensors:
    Z_input = [Y, T_homo(Y), f_GAT(Y)] in R^(B x C x H x W)
    
    Channel options:
    - ['raw']: Single-channel (B, 1, H, W)
    - ['raw', 'homo', 'gat']: 3-channel physics tensor (B, 3, H, W)
    - ['robust_norm', 'homo', 'gat']: 3-channel normalized physics tensor (B, 3, H, W)
    """
    def __init__(
        self,
        channels: Union[List[str], Tuple[str, ...]] = ('raw', 'homo', 'gat'),
        homo_c: float = 0.5,
        gat_alpha: float = 1.0,
        gat_sigma: float = 0.03,
        gat_mu: float = 0.0
    ):
        super().__init__()
        self.channels = list(channels)
        self.homo = HomomorphicTransform(c=homo_c, return_shift=False)
        self.gat = GeneralizedAnscombeTransform(alpha=gat_alpha, sigma_g=gat_sigma, mu_g=gat_mu)
        self.quant_norm = RobustQuantileNormalizer()

    @property
    def out_channels(self) -> int:
        return len(self.channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dim = x.dim()
        if orig_dim == 2:
            x_4d = x.unsqueeze(0).unsqueeze(0)
        elif orig_dim == 3:
            x_4d = x.unsqueeze(0)
        else:
            x_4d = x
            
        tensors = []
        for ch in self.channels:
            if ch == 'raw':
                tensors.append(x_4d)
            elif ch == 'homo':
                tensors.append(self.homo.forward_safe(x_4d))
            elif ch == 'gat':
                tensors.append(self.gat(x_4d))
            elif ch == 'robust_norm':
                normed, _, _ = self.quant_norm.normalize_with_params(x_4d)
                tensors.append(normed)
            else:
                raise ValueError(f"Unknown physics channel type: '{ch}'")
                
        out = torch.cat(tensors, dim=1)
        if orig_dim == 3:
            out = out.squeeze(0)
        elif orig_dim == 2:
            out = out.squeeze(0).squeeze(0)
        return out


class DWT2D(nn.Module):
    """
    2D Discrete Wavelet Transform (Haar Wavelet) in pure PyTorch for sub-band frequency decomposition:
    Decomposes (B, C, H, W) -> (B, 4C, H/2, W/2) [LL, LH, HL, HH subbands].
    """
    def __init__(self):
        super().__init__()
        ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float32)
        lh = torch.tensor([[-0.5, -0.5], [0.5, 0.5]], dtype=torch.float32)
        hl = torch.tensor([[-0.5, 0.5], [-0.5, 0.5]], dtype=torch.float32)
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]], dtype=torch.float32)
        
        filters = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)  # (4, 1, 2, 2)
        self.register_buffer('filters', filters)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        w_filter = self.filters.repeat(c, 1, 1, 1)
        y = F.conv2d(x, w_filter, stride=2, groups=c)
        return y


class IDWT2D(nn.Module):
    """
    Inverse 2D Discrete Wavelet Transform (Haar Wavelet):
    Reconstructs (B, 4C, H/2, W/2) -> (B, C, H, W).
    """
    def __init__(self):
        super().__init__()
        ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float32)
        lh = torch.tensor([[-0.5, -0.5], [0.5, 0.5]], dtype=torch.float32)
        hl = torch.tensor([[-0.5, 0.5], [-0.5, 0.5]], dtype=torch.float32)
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]], dtype=torch.float32)
        
        filters = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)
        self.register_buffer('filters', filters)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c4, h, w = x.shape
        c = c4 // 4
        w_filter = self.filters.repeat(c, 1, 1, 1)
        y = F.conv_transpose2d(x, w_filter, stride=2, groups=c)
        return y


# ============================================================================
# NumPy / CPU Array Functions
# ============================================================================

def float32_pass_through_np(arr: np.ndarray) -> np.ndarray:
    """Ensure array is float32 without clipping."""
    return arr.astype(np.float32, copy=False)


def quantile_normalize_np(
    arr: np.ndarray,
    q_low: float = 0.005,
    q_high: float = 0.995,
    eps: float = 1e-6
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    NumPy Robust Quantile Normalizer.
    Computes quantiles over the spatial dimensions.
    """
    ql = np.percentile(arr, q_low * 100.0, axis=(-2, -1), keepdims=True)
    qh = np.percentile(arr, q_high * 100.0, axis=(-2, -1), keepdims=True)
    scale = qh - ql + eps
    normed = (arr - ql) / scale
    return normed.astype(np.float32), ql.astype(np.float32), scale.astype(np.float32)


def quantile_denormalize_np(
    normed: np.ndarray,
    ql: np.ndarray,
    scale: np.ndarray
) -> np.ndarray:
    """NumPy Quantile Denormalizer."""
    return (normed * scale + ql).astype(np.float32)


def homomorphic_transform_np(arr: np.ndarray, c: float = 0.5) -> np.ndarray:
    """NumPy Homomorphic Forward Transform."""
    arr_shifted = np.maximum(0.0, arr + c)
    return np.log1p(arr_shifted).astype(np.float32)


def homomorphic_inverse_np(arr_log: np.ndarray, c: float = 0.5) -> np.ndarray:
    """NumPy Homomorphic Inverse Transform."""
    return (np.expm1(arr_log) - c).astype(np.float32)


def gat_forward_np(
    arr: np.ndarray,
    alpha: float = 1.0,
    sigma_g: float = 0.03,
    mu_g: float = 0.0,
    eps: float = 1e-8
) -> np.ndarray:
    """NumPy Generalized Anscombe Forward Transform."""
    c1 = (3.0 / 8.0) * (alpha ** 2) + (sigma_g ** 2) - alpha * mu_g
    radicand = alpha * arr + c1
    radicand_safe = np.maximum(eps, radicand)
    return ((2.0 / alpha) * np.sqrt(radicand_safe)).astype(np.float32)


def gat_inverse_algebraic_np(
    arr_gat: np.ndarray,
    alpha: float = 1.0,
    sigma_g: float = 0.03,
    mu_g: float = 0.0
) -> np.ndarray:
    """NumPy Generalized Anscombe Algebraic Inverse."""
    c1 = (3.0 / 8.0) * (alpha ** 2) + (sigma_g ** 2) - alpha * mu_g
    val = (alpha * arr_gat / 2.0) ** 2 - c1
    return (val / alpha).astype(np.float32)


def gat_inverse_unbiased_np(
    arr_gat: np.ndarray,
    alpha: float = 1.0,
    sigma_g: float = 0.03,
    mu_g: float = 0.0
) -> np.ndarray:
    """NumPy Generalized Anscombe Mäkitalo-Foi Unbiased Inverse."""
    c1 = (3.0 / 8.0) * (alpha ** 2) + (sigma_g ** 2) - alpha * mu_g
    c_sqrt = math.sqrt(1.5)
    z_safe = np.maximum(arr_gat, 1e-4)
    term1 = 0.25 * (arr_gat ** 2)
    term2 = 0.25 * c_sqrt / z_safe
    term3 = - (11.0 / 8.0) / (z_safe ** 2)
    term4 = (5.0 / 8.0) * c_sqrt / (z_safe ** 3)
    val = term1 + term2 + term3 + term4 - c1
    return (val / alpha).astype(np.float32)


def build_physics_tensor_np(
    arr: np.ndarray,
    channels: Union[List[str], Tuple[str, ...]] = ('raw', 'homo', 'gat'),
    homo_c: float = 0.5,
    gat_alpha: float = 1.0,
    gat_sigma: float = 0.03
) -> np.ndarray:
    """
    NumPy Physics Tensor Builder:
    Converts (H, W) or (1, H, W) array to (C, H, W) float32 array.
    """
    if arr.ndim == 2:
        raw = arr[np.newaxis, ...]  # (1, H, W)
    else:
        raw = arr
        
    ch_list = []
    for ch in channels:
        if ch == 'raw':
            ch_list.append(raw)
        elif ch == 'homo':
            ch_list.append(homomorphic_transform_np(raw, c=homo_c))
        elif ch == 'gat':
            ch_list.append(gat_forward_np(raw, alpha=gat_alpha, sigma_g=gat_sigma))
        elif ch == 'robust_norm':
            normed, _, _ = quantile_normalize_np(raw)
            ch_list.append(normed)
        else:
            raise ValueError(f"Unknown channel: {ch}")
            
    return np.concatenate(ch_list, axis=0).astype(np.float32)
