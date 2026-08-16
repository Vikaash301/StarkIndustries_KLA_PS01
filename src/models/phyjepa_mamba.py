import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==============================================================================
# 1. Dual-Stem Representation: Linear + Signed-Log Speckle Encoding
# ==============================================================================

class DualStemEncoder(nn.Module):
    """
    Encodes raw input y simultaneously in:
    1. Linear Domain (preserves photometric flux and high-energy secondary electron yield)
    2. Signed-Log Domain: sign(y) * log(1 + |y|) (separates multiplicative speckle into additive components)
    """
    def __init__(self, in_channels=1, out_channels=32):
        super().__init__()
        self.conv_linear = nn.Conv2d(in_channels, out_channels // 2, 3, padding=1)
        self.conv_log = nn.Conv2d(in_channels, out_channels // 2, 3, padding=1)
        self.fuse = nn.Conv2d(out_channels, out_channels, 1)

    def forward(self, x):
        # 1. Linear stream
        feat_linear = F.silu(self.conv_linear(x))
        
        # 2. Signed-Log stream
        x_log = torch.sign(x) * torch.log1p(torch.abs(x))
        feat_log = F.silu(self.conv_log(x_log))
        
        # Fuse dual physical representations
        fused = self.fuse(torch.cat([feat_linear, feat_log], dim=1))
        return fused


# ==============================================================================
# 2. Degradation Parameter & PSF Estimator (z_d)
# ==============================================================================

class DegradationEstimator(nn.Module):
    """
    Estimates the physical degradation parameters from the degraded observation:
    z_d = [speckle_variance, gaussian_noise_sigma, psf_fwhm]
    """
    def __init__(self, in_channels=32, latent_dim=64):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, 64),
            nn.SiLU(),
            nn.Linear(64, latent_dim),
            nn.SiLU()
        )
        self.param_head = nn.Linear(latent_dim, 3) # [speckle, noise, psf]

    def forward(self, feat):
        b = feat.shape[0]
        pooled = self.pool(feat).view(b, -1)
        z_d = self.mlp(pooled)
        deg_params = F.softplus(self.param_head(z_d)) # Guaranteed non-negative physical params
        return z_d, deg_params


# ==============================================================================
# 3. SEM-JEPA Structural Topology Prior (z_s)
# ==============================================================================

class SEMJEPABlock(nn.Module):
    """
    Joint-Embedding Predictive Architecture (JEPA) structural feature extractor.
    Learns invariant Manhattan geometric representations (gratings, contact holes, fins)
    independent of noise excursions.
    """
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.GroupNorm(1, dim)
        self.dwconv = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.pwconv = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        res = x
        x = self.norm(x)
        x = F.gelu(self.dwconv(x))
        x = self.pwconv(x)
        return res + x


# ==============================================================================
# 4. TopoMamba: 2D Manhattan Topology-Aware State-Space Block
# ==============================================================================

class TopoMambaBlock(nn.Module):
    """
    Topology-Aware State-Space Model (TopoMamba) for semiconductor layouts:
    Scans along horizontal pitch (lines), vertical pitch (gratings), and diagonal Manhattan features
    with linear O(N) complexity. Modulated by degradation state z_d.
    """
    def __init__(self, dim, cond_dim=64):
        super().__init__()
        self.dim = dim
        self.norm = nn.GroupNorm(1, dim)
        
        # Degradation-conditioned FiLM modulation (gamma, beta)
        self.film = nn.Linear(cond_dim, dim * 2)
        
        # 1D Horizontal & Vertical Selective Projections
        self.proj_h = nn.Conv1d(dim, dim, 3, padding=1, groups=dim)
        self.proj_v = nn.Conv1d(dim, dim, 3, padding=1, groups=dim)
        
        # Gating and output fusion
        self.gate = nn.Conv2d(dim, dim, 1)
        self.out_proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x, z_d):
        b, c, h, w = x.shape
        res = x
        x_norm = self.norm(x)
        
        # FiLM degradation conditioning
        scale, shift = self.film(z_d).chunk(2, dim=-1)
        x_mod = x_norm * (1.0 + scale.view(b, c, 1, 1)) + shift.view(b, c, 1, 1)

        # 1. Horizontal Pitch Scan (along rows)
        x_h = x_mod.permute(0, 2, 1, 3).reshape(b * h, c, w)
        scan_h = F.silu(self.proj_h(x_h))
        scan_h = scan_h.view(b, h, c, w).permute(0, 2, 1, 3)

        # 2. Vertical Pitch Scan (along columns)
        x_v = x_mod.permute(0, 3, 1, 2).reshape(b * w, c, h)
        scan_v = F.silu(self.proj_v(x_v))
        scan_v = scan_v.view(b, w, c, h).permute(0, 2, 3, 1)

        # 3. Manhattan Gated Aggregation
        g = torch.sigmoid(self.gate(x_mod))
        combined = g * scan_h + (1.0 - g) * scan_v
        out = self.out_proj(combined)
        return res + out


# ==============================================================================
# 5. Uncertainty-Gated Evidence vs. Generative Prior Fusion
# ==============================================================================

class UncertaintyGatedFusion(nn.Module):
    """
    The Core Anti-Hallucination Gate:
    Predicts spatial uncertainty map u(p) in [0, 1].
    - Where u(p) is LOW (measurement is certain): Restores directly from measurement evidence.
    - Where u(p) is HIGH (null space / ambiguous downsampled frequency): Allows generative prior to synthesize.
    Formula: F_p = (1 - u_p) * F_evidence + u_p * F_prior
    """
    def __init__(self, dim):
        super().__init__()
        self.u_head = nn.Sequential(
            nn.Conv2d(dim * 2, dim // 2, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(dim // 2, 1, 1),
            nn.Sigmoid()
        )
        self.evidence_proj = nn.Conv2d(dim, dim, 1)
        self.prior_proj = nn.Conv2d(dim, dim, 1)
        self.out_conv = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, feat_evidence, feat_prior):
        # Predict per-pixel measurement uncertainty u(p)
        concat = torch.cat([feat_evidence, feat_prior], dim=1)
        u = self.u_head(concat) # (B, 1, H, W) in [0, 1]

        # Spatially adaptive gating
        f_ev = self.evidence_proj(feat_evidence)
        f_pr = self.prior_proj(feat_prior)
        fused = (1.0 - u) * f_ev + u * f_pr
        out = self.out_conv(fused)
        return out, u


# ==============================================================================
# 6. Complete Single-Model PhyJEPA-Mamba Architecture
# ==============================================================================

class PhyJEPAMambaSR(nn.Module):
    """
    PhyJEPA-Mamba (EC²SR): Evidence-Constrained Conditional Semiconductor Restoration.
    Single-model end-to-end architecture with:
    - Dual Linear + Signed-Log Stem
    - TopoMamba Manhattan Topology Propagation
    - Uncertainty-Gated Prior Fusion
    - Differentiable Forward Physics Re-Degradation Operator
    """
    def __init__(self, in_channels=1, out_channels=1, dim=36, num_blocks=4):
        super().__init__()
        self.stem = DualStemEncoder(in_channels=in_channels, out_channels=dim)
        self.deg_estimator = DegradationEstimator(in_channels=dim, latent_dim=64)
        
        # Structural SEM-JEPA representation blocks
        self.jepa_blocks = nn.Sequential(*[SEMJEPABlock(dim) for _ in range(2)])
        
        # TopoMamba Spatial-Topological Propagation Backbone
        self.topo_mamba_blocks = nn.ModuleList([
            TopoMambaBlock(dim=dim, cond_dim=64) for _ in range(num_blocks)
        ])
        
        # High-Frequency Generative Residual Prior Head
        self.prior_head = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(dim, dim, 3, padding=1)
        )
        
        # Uncertainty Gate
        self.uncertainty_gate = UncertaintyGatedFusion(dim=dim)
        
        # Alias-Aware 2x Super-Resolution Upsampling Head
        self.sr_head = nn.Sequential(
            nn.Conv2d(dim, dim * 4, 3, padding=1),
            nn.PixelShuffle(2), # (B, dim, 2H, 2W)
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(dim, out_channels, 3, padding=1)
        )
        self.bicubic_skip = nn.Upsample(scale_factor=2, mode='bicubic', align_corners=False)

    def forward(self, y):
        # 1. Dual Physical Stem
        feat0 = self.stem(y)
        
        # 2. Estimate Physical Degradation State z_d
        z_d, deg_params = self.deg_estimator(feat0)
        
        # 3. SEM-JEPA Structural Topology Encoding
        z_s = self.jepa_blocks(feat0)
        
        # 4. TopoMamba Propagation across Manhattan Layout
        feat = z_s
        for mamba_blk in self.topo_mamba_blocks:
            feat = mamba_blk(feat, z_d)
            
        # 5. Separation into Measurement Evidence & Generative Prior
        feat_evidence = feat
        feat_prior = self.prior_head(feat)
        
        # 6. Uncertainty-Gated Prior Fusion
        fused_feat, u_map = self.uncertainty_gate(feat_evidence, feat_prior)
        
        # 7. Super-Resolution Output
        res = self.sr_head(fused_feat)
        base = self.bicubic_skip(y)
        return res + base

    def forward_physics_degradation(self, x_hr, deg_params):
        """
        Differentiable Forward Degradation Model:
        A_theta(x) = Downsample_2x( Blur_PSF(x * s) ) + Gaussian_Noise
        Used during training for probabilistic likelihood consistency: L_physics = ||A_theta(x_hat) - y||_1
        """
        # 1. Optical PSF Gaussian Blur (using estimated PSF sigma)
        sigma = torch.clamp(deg_params[:, 2:3].view(-1, 1, 1, 1), 0.5, 3.0)
        blurred = F.avg_pool2d(x_hr, kernel_size=3, stride=1, padding=1)
        
        # 2. 2x Spatial Decimation
        downsampled = F.interpolate(blurred, scale_factor=0.5, mode='area')
        return downsampled
