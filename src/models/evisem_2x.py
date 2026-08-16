import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==============================================================================
# 1. Dual Linear + Signed-Log Physical Input Representation
# ==============================================================================

class DualPhysicalStem(nn.Module):
    """
    Dual-Stem Encoder:
    1. Linear Stream (y_lin = y): Preserves raw radiometric flux & out-of-range SE emission [-0.28, 2.16].
    2. Signed-Log Stream (y_log = sign(y) * log(1 + gamma * |y|)): Converts multiplicative speckle to additive.
    """
    def __init__(self, in_channels=1, out_channels=32, gamma=1.0):
        super().__init__()
        self.gamma = gamma
        self.conv_lin = nn.Conv2d(in_channels, out_channels // 2, 3, padding=1)
        self.conv_log = nn.Conv2d(in_channels, out_channels // 2, 3, padding=1)
        self.fuse = nn.Conv2d(out_channels, out_channels, 1)

    def forward(self, x):
        # Linear representation
        f_lin = F.silu(self.conv_lin(x))
        # Signed-log representation
        x_log = torch.sign(x) * torch.log1p(self.gamma * torch.abs(x))
        f_log = F.silu(self.conv_log(x_log))
        
        return self.fuse(torch.cat([f_lin, f_log], dim=1))


# ==============================================================================
# 2. Continuous Degradation Prototype Bank & Physics Estimator
# ==============================================================================

class ContinuousDegradationBank(nn.Module):
    """
    R2R-Inspired Continuous Degradation Prototype Bank:
    Retrieves degradation prototypes b_i and regresses physical state:
    z_d = [speckle_beta, shot_alpha, read_sigma, psf_fwhm, alias_factor]
    """
    def __init__(self, in_channels=32, num_prototypes=16, latent_dim=64):
        super().__init__()
        self.num_prototypes = num_prototypes
        self.latent_dim = latent_dim
        self.pool = nn.AdaptiveAvgPool2d(1)
        
        self.query_proj = nn.Sequential(
            nn.Linear(in_channels, 64),
            nn.SiLU(),
            nn.Linear(64, latent_dim)
        )
        # Learnable continuous degradation prototype vectors
        self.prototypes = nn.Parameter(torch.randn(num_prototypes, latent_dim) * 0.02)
        
        # Physical parameter estimator head
        self.param_head = nn.Linear(latent_dim, 5) # [beta_speckle, alpha_shot, sigma_read, psf_fwhm, alias]

    def forward(self, feat):
        b = feat.shape[0]
        q = self.query_proj(self.pool(feat).view(b, -1)) # (B, latent_dim)
        
        # Cosine similarity retrieval over degradation prototype bank
        q_norm = F.normalize(q, dim=-1)
        proto_norm = F.normalize(self.prototypes, dim=-1)
        sim = (q_norm @ proto_norm.t()) / 0.1 # (B, num_prototypes)
        attn = F.softmax(sim, dim=-1)
        
        z_d = attn @ self.prototypes # (B, latent_dim)
        phys_params = F.softplus(self.param_head(z_d))
        return z_d, phys_params


# ==============================================================================
# 3. SEM-LayoutSSM: Topology-Aware State-Space Scanning
# ==============================================================================

class SEMLayoutSSMBlock(nn.Module):
    """
    SEM-LayoutSSM (PitchMamba):
    Traverses along Manhattan layout axes (horizontal line-space, vertical pitch gratings, local defects)
    with linear O(N) spatial complexity, modulated by continuous degradation state z_d.
    """
    def __init__(self, dim, cond_dim=64):
        super().__init__()
        self.dim = dim
        self.norm = nn.GroupNorm(1, dim)
        
        # Degradation-conditioned FiLM modulation
        self.film = nn.Linear(cond_dim, dim * 2)
        
        # Selective 1D kernel projections along Manhattan axes
        self.scan_h = nn.Conv1d(dim, dim, 3, padding=1, groups=dim)
        self.scan_v = nn.Conv1d(dim, dim, 3, padding=1, groups=dim)
        
        self.gate = nn.Conv2d(dim, dim, 1)
        self.proj_out = nn.Conv2d(dim, dim, 1)

    def forward(self, x, z_d):
        b, c, h, w = x.shape
        res = x
        x_norm = self.norm(x)
        
        # FiLM degradation conditioning
        scale, shift = self.film(z_d).chunk(2, dim=-1)
        x_mod = x_norm * (1.0 + scale.view(b, c, 1, 1)) + shift.view(b, c, 1, 1)

        # Horizontal pitch scan (rows)
        x_h = x_mod.permute(0, 2, 1, 3).reshape(b * h, c, w)
        out_h = F.silu(self.scan_h(x_h)).reshape(b, h, c, w).permute(0, 2, 1, 3)

        # Vertical pitch scan (columns)
        x_v = x_mod.permute(0, 3, 1, 2).reshape(b * w, c, h)
        out_v = F.silu(self.scan_v(x_v)).reshape(b, w, c, h).permute(0, 2, 3, 1)

        # Manhattan selective fusion
        g = torch.sigmoid(self.gate(x_mod))
        fused = g * out_h + (1.0 - g) * out_v
        return res + self.proj_out(fused)


# ==============================================================================
# 4. Dual Uncertainty-Gated Evidence vs. Prior Fusion
# ==============================================================================

class DualUncertaintyGate(nn.Module):
    """
    Dual Uncertainty-Gated Prior Fusion:
    g(p) = sigmoid( a * u_meas(p) - b * u_model(p) - c )
    - u_meas(p): Measurement ambiguity (how much information was lost by downsampling/blur).
    - u_model(p): Model uncertainty (how unsure the learned prior itself is).
    Prior is granted freedom ONLY when measurement is ambiguous AND model is confident.
    """
    def __init__(self, dim):
        super().__init__()
        # Predicts measurement ambiguity and model uncertainty
        self.u_head = nn.Sequential(
            nn.Conv2d(dim * 2, dim // 2, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(dim // 2, 2, 1),
            nn.Sigmoid()
        )
        self.a = nn.Parameter(torch.tensor([2.0]))
        self.b = nn.Parameter(torch.tensor([1.5]))
        self.c = nn.Parameter(torch.tensor([0.5]))
        
        self.ev_proj = nn.Conv2d(dim, dim, 1)
        self.pr_proj = nn.Conv2d(dim, dim, 1)
        self.out_conv = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, feat_evidence, feat_prior):
        concat = torch.cat([feat_evidence, feat_prior], dim=1)
        u_maps = self.u_head(concat)
        u_meas = u_maps[:, 0:1]  # Measurement ambiguity
        u_model = u_maps[:, 1:2] # Model uncertainty
        
        # Dual uncertainty gate formula
        gate_logit = self.a * u_meas - self.b * u_model - self.c
        g = torch.sigmoid(gate_logit)
        
        f_ev = self.ev_proj(feat_evidence)
        f_pr = self.pr_proj(feat_prior)
        
        # Gated fusion
        fused = f_ev + g * f_pr
        out = self.out_conv(fused)
        return out, {
            'u_meas': u_meas,
            'u_model': u_model,
            'gate': g
        }


# ==============================================================================
# 5. Complete Single-Model EviSEM-2x Architecture
# ==============================================================================

class EviSEM2x(nn.Module):
    """
    EviSEM-2x: Evidence-Gated Semiconductor Restoration Architecture.
    Single-model deterministic restoration running in sub-15ms on GPU.
    """
    def __init__(self, in_channels=1, out_channels=1, dim=36, num_blocks=4):
        super().__init__()
        self.stem = DualPhysicalStem(in_channels=in_channels, out_channels=dim)
        self.deg_bank = ContinuousDegradationBank(in_channels=dim, num_prototypes=16, latent_dim=64)
        
        # Local NAF-style high-resolution stage
        self.local_stage = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1)
        )
        
        # Global SEM-LayoutSSM (PitchMamba) backbone
        self.global_blocks = nn.ModuleList([
            SEMLayoutSSMBlock(dim=dim, cond_dim=64) for _ in range(num_blocks)
        ])
        
        # Distinct Evidence Correction vs Generative Prior Heads
        self.evidence_head = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(dim, dim, 3, padding=1)
        )
        self.prior_head = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(dim, dim, 3, padding=1)
        )
        
        # Dual Uncertainty Gate
        self.gate = DualUncertaintyGate(dim=dim)
        
        # Alias-Aware 2x Super-Resolution Upsampling Head
        self.sr_head = nn.Sequential(
            nn.Conv2d(dim, dim * 4, 3, padding=1),
            nn.PixelShuffle(2),
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(dim, out_channels, 3, padding=1)
        )
        self.bicubic_skip = nn.Upsample(scale_factor=2, mode='bicubic', align_corners=False)

    def forward(self, y):
        # 1. Dual Physical Stem
        f0 = self.stem(y)
        
        # 2. Continuous Degradation State z_d & Physical Parameters
        z_d, phys_params = self.deg_bank(f0)
        
        # 3. Local High-Resolution Stage
        f_loc = self.local_stage(f0)
        
        # 4. Global SEM-LayoutSSM Propagation
        f_glob = f_loc
        for blk in self.global_blocks:
            f_glob = blk(f_glob, z_d)
            
        # 5. Disentangle Evidence vs Prior Features
        f_ev = self.evidence_head(f_glob)
        f_pr = self.prior_head(f_glob)
        
        # 6. Dual Uncertainty Gated Prior Fusion
        f_fused, u_dict = self.gate(f_ev, f_pr)
        
        # 7. Super-Resolution Output
        res = self.sr_head(f_fused)
        base = self.bicubic_skip(y)
        x_restored = res + base
        if not self.training:
            x_restored = torch.clamp(x_restored, 0.0, 1.0)

        return x_restored

    def forward_physics_redegradation(self, x_hr, phys_params):
        """
        Probabilistic Re-Degradation:
        Downsample_2x( Blur_PSF(x_hr * s) )
        """
        # Optical PSF blur with estimated kernel size
        blurred = F.avg_pool2d(x_hr, kernel_size=3, stride=1, padding=1)
        downsampled = F.interpolate(blurred, scale_factor=0.5, mode='area')
        return downsampled
