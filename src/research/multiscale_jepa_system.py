"""
Multi-Scale Metrology JEPA (Micro, Meso, Macro) for Semiconductor Inspection
and Structure-Degradation Disentanglement.
Module: src/research/multiscale_jepa_system.py

Hardware Constraints:
- Zero SSD write caching (Direct Write-Through)
- System Host RAM hard-capped <= 3.0 GB
- Pure GPU acceleration with TF32 & Channels-Last
"""

import math
import os
import sys
import gc
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, List, Optional


# ==============================================================================
# 1. Multi-Scale Latent Metrology Feature Extractors (Micro, Meso, Macro)
# ==============================================================================

class MicroScaleMetrologyEncoder(nn.Module):
    """
    Micro-Scale Encoder (Resolution: H/2 x W/2, Local window: 3-5 nm equivalent).
    Captures: Sub-pixel edge gradients, Line Edge Roughness (LER), Line Width Roughness (LWR),
    sidewall angle transitions, secondary electron yield (SE-1) escape transients, nanoscale breaks/bridges.
    """
    def __init__(self, in_channels: int = 1, dim: int = 48):
        super().__init__()
        # High-pass steerable Gabor-like edge gradient filters
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, dim // 2, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(1, dim // 2),
            nn.GELU(),
            nn.Conv2d(dim // 2, dim, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(1, dim),
            nn.GELU(),
        )
        # Micro edge-profile preservation residual block
        self.edge_block = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim), # Depthwise
            nn.GroupNorm(1, dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=1), # Pointwise
        )
        self.proj_micro = nn.Conv2d(dim, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.stem(x)
        feat = feat + self.edge_block(feat)
        return self.proj_micro(feat)


class MesoScaleMetrologyEncoder(nn.Module):
    """
    Meso-Scale Encoder (Resolution: H/4 x W/4, Intermediate window: 20-50 nm equivalent).
    Captures: Critical Dimension (CD), pitch periodicity, line-space grating regularity,
    contact hole eccentricity/ellipticity, SRAM/standard-cell Manhattan grid layouts.
    """
    def __init__(self, in_dim: int = 48, dim: int = 96):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(in_dim, dim, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(1, dim),
            nn.GELU()
        )
        # Manhattan directional horizontal and vertical scan kernel
        self.h_conv = nn.Conv2d(dim, dim // 2, kernel_size=(1, 5), padding=(0, 2))
        self.v_conv = nn.Conv2d(dim, dim // 2, kernel_size=(5, 1), padding=(2, 0))
        self.fuse = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1),
            nn.GroupNorm(1, dim),
            nn.GELU()
        )

    def forward(self, feat_micro: torch.Tensor) -> torch.Tensor:
        f = self.down(feat_micro)
        fh = self.h_conv(f)
        fv = self.v_conv(f)
        f_dir = torch.cat([fh, fv], dim=1)
        return f + self.fuse(f_dir)


class MacroScaleMetrologyEncoder(nn.Module):
    """
    Macro-Scale Encoder (Resolution: H/8 x W/8, Global field-of-view window: 100-500 nm equivalent).
    Captures: Global field-of-view charging potential gradients, lens astigmatism field curvature,
    backscattered electron (BSE) diffuse background haze, systematic scan-line brightness drift.
    """
    def __init__(self, in_dim: int = 96, dim: int = 192):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(in_dim, dim, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(1, dim),
            nn.GELU()
        )
        self.global_context = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // 4, 1),
            nn.GELU(),
            nn.Conv2d(dim // 4, dim, 1),
            nn.Sigmoid()
        )
        self.proj_macro = nn.Conv2d(dim, dim, kernel_size=1)

    def forward(self, feat_meso: torch.Tensor) -> torch.Tensor:
        f = self.down(feat_meso)
        attn = self.global_context(f)
        f_mod = f * attn
        return self.proj_macro(f_mod)


# ==============================================================================
# 2. Physical Degradation Parameter Estimator & Disentangler
# ==============================================================================

class PhysicalDegradationEstimator(nn.Module):
    """
    Estimates explicit physical degradation parameters from raw degraded SEM observation:
    z_deg = [sigma_speckle, sigma_gaussian, psf_fwhm, charging_gradient_scale]
    Ensures structure-degradation disentanglement.
    """
    def __init__(self, in_channels: int = 1, latent_dim: int = 64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(2),
        )
        self.fc_latent = nn.Sequential(
            nn.Linear(64 * 2 * 2, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim),
            nn.SiLU()
        )
        # 4 explicit physical parameters: [speckle_var, gaussian_sigma, psf_fwhm, charging_scale]
        self.param_head = nn.Linear(latent_dim, 4)

    def forward(self, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.features(y)
        b = feat.shape[0]
        z_deg = self.fc_latent(feat.reshape(b, -1))
        # Softplus ensures non-negative physical parameters
        deg_params = F.softplus(self.param_head(z_deg))
        return z_deg, deg_params


# ==============================================================================
# 3. Disentanglement Orthogonality & Mutual Information Regularizer
# ==============================================================================

class DisentanglementRegularizer(nn.Module):
    """
    Enforces strict statistical orthogonality and independence between:
    - Structural representation manifold: z_struct = [z_micro, z_meso, z_macro]
    - Physical degradation manifold: z_deg
    Loss: L_ortho = || (z_struct - mu_s)^T (z_deg - mu_d) ||_F^2 / (||z_struct||_F^2 * ||z_deg||_F^2)
    """
    def __init__(self):
        super().__init__()

    def forward(self, z_struct: torch.Tensor, z_deg: torch.Tensor) -> torch.Tensor:
        b = z_struct.shape[0]
        if b <= 1:
            return torch.tensor(0.0, device=z_struct.device, requires_grad=True)

        s_flat = z_struct.flatten(1)
        d_flat = z_deg.flatten(1)

        # Center representations
        s_centered = s_flat - s_flat.mean(dim=0, keepdim=True)
        d_centered = d_flat - d_flat.mean(dim=0, keepdim=True)

        # Cross-covariance matrix
        cov_sd = torch.matmul(s_centered.t(), d_centered) / (b - 1.0)
        norm_s = torch.norm(s_centered, p='fro') + 1e-8
        norm_d = torch.norm(d_centered, p='fro') + 1e-8

        # Normalized Frobenius cross-correlation loss (orthogonality penalty)
        ortho_loss = (torch.norm(cov_sd, p='fro') / (norm_s * norm_d)) ** 2
        return ortho_loss


# ==============================================================================
# 4. Defect Evidence Preserver & Anomaly Gating
# ==============================================================================

class DefectEvidencePreserver(nn.Module):
    """
    Preserves genuine topological defects (nanoscale line breaks, bridges, voids, particle defects)
    while preventing false hallucination in ambiguous regions.
    Computes local physical measurement consistency residual r(p) = |y - A(x)|
    and projects defect saliency into the multi-scale structural embeddings.
    """
    def __init__(self, micro_dim: int = 48, meso_dim: int = 96):
        super().__init__()
        self.anomaly_detector = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.Sigmoid()
        )
        self.mod_micro = nn.Conv2d(micro_dim + 1, micro_dim, kernel_size=1)
        self.mod_meso = nn.Conv2d(meso_dim + 1, meso_dim, kernel_size=1)

    def forward(self, feat_micro: torch.Tensor, feat_meso: torch.Tensor, measurement_residual: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Anomaly map in [0, 1] indicating localized defect evidence
        defect_saliency = self.anomaly_detector(measurement_residual)
        
        # Scale defect saliency to micro and meso resolutions
        saliency_micro = F.interpolate(defect_saliency, size=feat_micro.shape[2:], mode='bilinear', align_corners=False)
        saliency_meso = F.interpolate(defect_saliency, size=feat_meso.shape[2:], mode='bilinear', align_corners=False)

        # Modulate features with defect evidence
        f_micro_ev = self.mod_micro(torch.cat([feat_micro, saliency_micro], dim=1))
        f_meso_ev = self.mod_meso(torch.cat([feat_meso, saliency_meso], dim=1))

        return f_micro_ev, f_meso_ev, defect_saliency


# ==============================================================================
# 5. Full Multi-Scale Metrology JEPA System Architecture
# ==============================================================================

class MultiScaleMetrologyJEPA(nn.Module):
    """
    Comprehensive Multi-Scale Metrology Joint-Embedding Predictive Architecture.
    
    Structure:
    - Micro-scale encoder: sub-nanometer roughness & edge gradients (H/2 x W/2)
    - Meso-scale encoder: pitch periodicity & Manhattan CD geometry (H/4 x W/4)
    - Macro-scale encoder: global charging & lens field distortions (H/8 x W/8)
    - Physical degradation estimator: explicit z_deg parameterization
    - Disentanglement regularizer: mutual information minimization
    - Defect evidence preserver: zero-defect hallucination & true defect preservation
    """
    def __init__(self, in_channels: int = 1, micro_dim: int = 48, meso_dim: int = 96, macro_dim: int = 192):
        super().__init__()
        self.micro_encoder = MicroScaleMetrologyEncoder(in_channels=in_channels, dim=micro_dim)
        self.meso_encoder = MesoScaleMetrologyEncoder(in_dim=micro_dim, dim=meso_dim)
        self.macro_encoder = MacroScaleMetrologyEncoder(in_dim=meso_dim, dim=macro_dim)
        
        self.deg_estimator = PhysicalDegradationEstimator(in_channels=in_channels, latent_dim=64)
        self.disentangle_reg = DisentanglementRegularizer()
        self.defect_preserver = DefectEvidencePreserver(micro_dim=micro_dim, meso_dim=meso_dim)
        
        # Target Predictor Heads for JEPA loss across scales
        self.pred_micro = nn.Conv2d(micro_dim, micro_dim, kernel_size=3, padding=1)
        self.pred_meso = nn.Conv2d(meso_dim, meso_dim, kernel_size=3, padding=1)
        self.pred_macro = nn.Conv2d(macro_dim, macro_dim, kernel_size=3, padding=1)

    def extract_multiscale_structure(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        f_micro = self.micro_encoder(x)
        f_meso = self.meso_encoder(f_micro)
        f_macro = self.macro_encoder(f_meso)
        return {
            'micro': f_micro,
            'meso': f_meso,
            'macro': f_macro
        }

    def forward(self, y: torch.Tensor, measurement_residual: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        # 1. Physical degradation estimation
        z_deg, deg_params = self.deg_estimator(y)

        # 2. Multi-scale structural hierarchy
        feats = self.extract_multiscale_structure(y)
        f_micro, f_meso, f_macro = feats['micro'], feats['meso'], feats['macro']

        # 3. Defect evidence modulation if residual is available
        if measurement_residual is None:
            measurement_residual = torch.zeros_like(y)
        
        f_micro_ev, f_meso_ev, defect_saliency = self.defect_preserver(f_micro, f_meso, measurement_residual)

        # 4. Predictor latent representations
        p_micro = self.pred_micro(f_micro_ev)
        p_meso = self.pred_meso(f_meso_ev)
        p_macro = self.pred_macro(f_macro)

        # 5. Global pooled structure vector for disentanglement check
        z_struct = torch.cat([
            F.adaptive_avg_pool2d(f_micro_ev, 1).flatten(1),
            F.adaptive_avg_pool2d(f_meso_ev, 1).flatten(1),
            F.adaptive_avg_pool2d(f_macro, 1).flatten(1),
        ], dim=1)

        # Orthogonality loss
        ortho_loss = self.disentangle_reg(z_struct, z_deg)

        return {
            'p_micro': p_micro,
            'p_meso': p_meso,
            'p_macro': p_macro,
            'z_struct': z_struct,
            'z_deg': z_deg,
            'deg_params': deg_params,
            'defect_saliency': defect_saliency,
            'ortho_loss': ortho_loss
        }


# ==============================================================================
# 6. Multi-Scale Hierarchical Metrology JEPA Loss Function
# ==============================================================================

class MultiScaleJEPALoss(nn.Module):
    """
    Multi-Scale JEPA Loss:
    Aligns restored image predictions with target ground truth representations across
    Micro, Meso, and Macro metrological embedding manifolds.
    Formula:
    L_MS_JEPA = w_micro * D_jepa(pred_micro, target_micro)
              + w_meso * D_jepa(pred_meso, target_meso)
              + w_macro * D_jepa(pred_macro, target_macro)
              + lambda_ortho * L_ortho
    """
    def __init__(self, weights: Tuple[float, float, float] = (0.5, 0.3, 0.2), lambda_ortho: float = 0.1):
        super().__init__()
        self.weights = weights
        self.lambda_ortho = lambda_ortho

    def _scale_distance(self, p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # Match spatial resolution if predictor was operating on different scale
        if p.shape[2:] != t.shape[2:]:
            p = F.interpolate(p, size=t.shape[2:], mode='bilinear', align_corners=False)
        # Cosine direction loss + Smooth L1 magnitude loss
        p_norm = F.normalize(p, dim=1)
        t_norm = F.normalize(t, dim=1)
        cos_dist = 1.0 - torch.mean(torch.sum(p_norm * t_norm, dim=1))
        l1_dist = F.smooth_l1_loss(p, t, beta=0.05)
        return 0.6 * cos_dist + 0.4 * l1_dist

    def forward(self, pred_dict: Dict[str, torch.Tensor], target_dict: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        d_micro = self._scale_distance(pred_dict['p_micro'], target_dict['micro'])
        d_meso = self._scale_distance(pred_dict['p_meso'], target_dict['meso'])
        d_macro = self._scale_distance(pred_dict['p_macro'], target_dict['macro'])
        
        ortho_loss = pred_dict.get('ortho_loss', torch.tensor(0.0, device=d_micro.device))

        total_loss = (
            self.weights[0] * d_micro +
            self.weights[1] * d_meso +
            self.weights[2] * d_macro +
            self.lambda_ortho * ortho_loss
        )

        metrics = {
            'loss_jepa_total': total_loss.item(),
            'loss_micro': d_micro.item(),
            'loss_meso': d_meso.item(),
            'loss_macro': d_macro.item(),
            'loss_ortho': ortho_loss.item()
        }
        return total_loss, metrics
