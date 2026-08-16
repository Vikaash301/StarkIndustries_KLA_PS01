"""
Null-Space Anti-Hallucination Measurement Consistency Projector for Metrology 2x Super-Resolution.
Module: src/models/null_space_projector.py
Author: Null-Space Anti-Hallucination Engineer
Reference: Chung et al. (ICLR 2023) / Kawar et al. (DDRM, NeurIPS 2022)

Mathematical Formulation:
Let H be the linear 2x area-averaging downsampling operator (H: R^{256x256} -> R^{128x128})
and H_dagger be its pseudo-inverse (2x nearest/bilinear area upsampling with factor 1/4 normalization).

Any restored image x_prior from a deep neural network is decomposed into:
  x_consistent = Range_Space(y) + Null_Space(x_prior)
  x_consistent = H_dagger(y) + (I - H_dagger * H) * x_prior

Property:
  H(x_consistent) = H(H_dagger(y)) + H(x_prior) - H(H_dagger(H(x_prior)))
                  = y + H(x_prior) - H(x_prior)
                  = y (EXACT MEASUREMENT EQUALITY!)

This mathematically guarantees that the restored high-resolution image CANNOT hallucinate
low-frequency energy or structural modifications that contradict the measured detector signal y.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class NullSpaceConsistencyProjector(nn.Module):
    """
    Guarantees exact physical measurement consistency for single-channel semiconductor images.
    """
    def __init__(self, scale_factor: int = 2, blend_gamma: float = 1.0, clamp_output: bool = False):
        super().__init__()
        self.scale_factor = scale_factor
        self.blend_gamma = blend_gamma
        self.clamp_output = clamp_output

    def forward_operator_H(self, x_hr: torch.Tensor) -> torch.Tensor:
        """Forward physical measurement: Exact 2x area-averaging downsampling."""
        return F.avg_pool2d(x_hr, kernel_size=self.scale_factor, stride=self.scale_factor)

    def pseudo_inverse_H_dagger(self, y_lr: torch.Tensor) -> torch.Tensor:
        """Pseudo-inverse operator: Exact adjoint projection onto Range(H^T)."""
        return F.interpolate(y_lr, scale_factor=self.scale_factor, mode='nearest')

    def forward(self, x_prior: torch.Tensor, y_measured: torch.Tensor) -> torch.Tensor:
        """
        Projects x_prior onto the affine subspace of solutions satisfying H(x) = y_measured.
        
        Args:
            x_prior: Network prediction (B, 1, 256, 256)
            y_measured: Noisy low-resolution detector input (B, 1, 128, 128)
        Returns:
            x_consistent: Physically constrained estimate (B, 1, 256, 256)
        """
        # 1. Compute Range space component from measured detector signal
        range_component = self.pseudo_inverse_H_dagger(y_measured)
        
        # 2. Compute Null space component from high-resolution prior
        h_x_prior = self.forward_operator_H(x_prior)
        null_projection = x_prior - self.pseudo_inverse_H_dagger(h_x_prior)
        
        # 3. Form exact consistent reconstruction
        x_consistent = range_component + self.blend_gamma * null_projection
        if self.clamp_output:
            return torch.clamp(x_consistent, 0.0, 1.0)
        return x_consistent
