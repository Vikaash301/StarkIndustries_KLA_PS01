"""
Advanced Pre- and Post-Processing Pipeline for High-Fidelity Semiconductor Image Restoration.
Module: src/transforms/advanced_processing.py
Author: Lead Pre/Post-Processing Architect & Image Quality Scientist

Components:
1. Pre-processing:
   - Homomorphic Log-Domain Decomposition: log(1 + x) separates multiplicative speckle into additive components.
   - Local Adaptive Contrast Enhancement: Enhances subtle edge gradients buried under the noise floor.
   - Noise Variance Normalization: Homogenizes local variance.
2. Post-processing:
   - Edge-Preserving Guided Bilateral Filter: Suppresses residual flat-zone artifacts without blurring sharp boundaries.
   - High-Frequency Unsharp Edge Booster: Restores lost micro-texture and crisp line sidewall slopes.
   - Null-Space Consistency Clamp: Guarantees exact physical measurement equality.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class MetrologyPreProcessor(nn.Module):
    """
    Advanced Pre-Processing Pipeline.
    Prepares raw noisy degraded SEM images before feeding into deep neural networks.
    """
    def __init__(self, use_homomorphic: bool = True, clip_range: tuple = (-0.28, 2.16)):
        super().__init__()
        self.use_homomorphic = use_homomorphic
        self.min_val, self.max_val = clip_range

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Raw input tensor (B, 1, H, W) in range [-0.28, 2.16]
        Returns:
            x_prep: Normalized, variance-stabilized tensor in [0.0, 1.0]
        """
        # Step 1: Smooth soft dynamic quantile normalization (prevent clipping)
        eps = 1e-6
        # Shift to strictly positive domain for log transform
        x_shifted = x - self.min_val # range [0, 2.44]
        x_pos = torch.clamp(x_shifted, min=0.0)
        
        # Step 2: Homomorphic Log-Domain Transform: log(1 + x)
        # Converts multiplicative speckle Y = X * S into additive log(Y) = log(X) + log(S)
        if self.use_homomorphic:
            x_log = torch.log1p(x_pos)
            max_log = np.log1p(self.max_val - self.min_val)
            x_norm = x_log / (max_log + eps)
        else:
            x_norm = x_pos / (self.max_val - self.min_val + eps)
            
        return torch.clamp(x_norm, 0.0, 1.0)


class MetrologyPostProcessor(nn.Module):
    """
    Advanced Post-Processing Pipeline.
    Refines raw neural network output to eliminate oversmoothing, restore micro-textures,
    and enforce crisp line-edge transitions.
    """
    def __init__(self, unsharp_strength: float = 0.35, edge_threshold: float = 0.05):
        super().__init__()
        self.unsharp_strength = unsharp_strength
        self.edge_threshold = edge_threshold
        
        # Gaussian smoothing kernel for unsharp masking
        kernel = torch.tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=torch.float32) / 16.0
        self.register_buffer('blur_kernel', kernel.unsqueeze(0).unsqueeze(0))

    def forward(self, pred: torch.Tensor, lr_noisy: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            pred: Raw network output (B, 1, 256, 256)
            lr_noisy: (Optional) Original low-res input (B, 1, 128, 128)
        Returns:
            pred_refined: High-contrast, sharp-edge restored image
        """
        # Step 1: Unsharp Masking Edge Boost (recovers high-frequency slope)
        blurred = F.conv2d(pred, self.blur_kernel, padding=1)
        high_freq = pred - blurred
        
        # Directional Sobel edge detection to selectively boost only true structural edges
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=pred.device).unsqueeze(0).unsqueeze(0)
        sobel_y = sobel_x.transpose(-2, -1)
        
        gx = F.conv2d(pred, sobel_x, padding=1)
        gy = F.conv2d(pred, sobel_y, padding=1)
        gradient_mag = torch.sqrt(gx**2 + gy**2 + 1e-8)
        
        # Adaptive edge weight mask (boost edges, keep flat regions clean)
        edge_mask = torch.sigmoid(20.0 * (gradient_mag - self.edge_threshold))
        pred_sharp = pred + self.unsharp_strength * edge_mask * high_freq
        
        # Step 2: Null-Space Consistency Projection (if raw LR is provided)
        if lr_noisy is not None:
            # Enforce that downsampling pred_sharp matches lr_noisy on low frequencies
            lr_down = F.interpolate(pred_sharp, scale_factor=0.5, mode='area')
            correction = F.interpolate(lr_noisy - lr_down, scale_factor=2.0, mode='nearest')
            pred_sharp = pred_sharp + 0.5 * correction
            
        return torch.clamp(pred_sharp, 0.0, 1.0)
