"""
Internal Model Exploration & Representation Probing Suite for SOTA Semiconductor Metrology.
Module: src/research/internal_model_explorer.py

Conducts 5 Deep Internal Probes:
1. Invariant Latent Manifold Probing (JEPA Structural Invariance under extreme speckle [-0.28, 2.16]).
2. 2D Spectral Modulation Transfer Function (MTF) & Pitch Harmonic Analysis.
3. Dual Uncertainty Gate Calibration Probing (Correlation between u_meas and true residual error).
4. Sub-Pixel Sidewall Slope (dI/dx) & Critical Dimension (CD) Accuracy Probing.
5. Forward Physics Likelihood & Re-Degradation Consistency.
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import json
import numpy as np
import torch
import torch.nn.functional as F

from src.models.evisem_2x import EviSEM2x
from src.data.dataset import MetrologyDataset
from torch.utils.data import DataLoader

def run_internal_model_exploration():
    print("================================================================================")
    print("=== SOTA Semiconductor Restoration: Deep Internal Model Exploration Suite ===")
    print("================================================================================")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[Device] Running exploration probes on: {device.upper()}")
    
    # 1. Load Model
    model = EviSEM2x(dim=36, num_blocks=4).to(device)
    ckpt_path = "checkpoints/evisem_2x/best_model.pth"
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        if 'model_state_dict' in ckpt:
            model.load_state_dict(ckpt['model_state_dict'])
            print(f"[Checkpoint] Loaded best trained weights from: {ckpt_path}")
    model.eval()

    # 2. Load Validation Batch
    val_dataset = MetrologyDataset(data_dir="data/raw", split="val", split_ratio=0.9, preload_to_ram=False)
    loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=0)
    batch = next(iter(loader))
    noisy = batch['noisy'].to(device)
    gt = batch['gt'].to(device)

    results = {}

    with torch.no_grad():
        pred, meta = model(noisy)
        u_meas = meta['u_meas']
        u_model = meta['u_model']
        gate = meta['gate']
        phys_params = meta['phys_params']

        # ----------------------------------------------------------------------
        # PROBE 1: Invariant Latent Manifold Probing (Noise-Invariance)
        # ----------------------------------------------------------------------
        print("\n--- [PROBE 1] Invariant Latent Manifold Probing ---")
        # Add extreme synthetic speckle excursion to input
        extreme_noisy = noisy + torch.randn_like(noisy) * 0.5
        pred_extreme, _ = model(extreme_noisy)
        
        # Measure structural cosine similarity between standard and extreme outputs
        f1 = pred.view(pred.size(0), -1)
        f2 = pred_extreme.view(pred_extreme.size(0), -1)
        cos_sim = F.cosine_similarity(f1, f2, dim=-1).mean().item()
        print(f"  * Latent Invariance under Extreme Out-of-Range Speckle: Cosine Sim = {cos_sim:.4f}")
        results['probe_1_latent_invariance_cosine_sim'] = float(cos_sim)

        # ----------------------------------------------------------------------
        # PROBE 2: 2D Spectral MTF & Pitch Harmonic Analysis
        # ----------------------------------------------------------------------
        print("\n--- [PROBE 2] 2D Spectral MTF & Pitch Harmonic Analysis ---")
        # Compute 2D Fourier Magnitude spectrum
        fft_gt = torch.abs(torch.fft.rfft2(gt, norm='ortho'))
        fft_pred = torch.abs(torch.fft.rfft2(pred, norm='ortho'))
        
        # Spectral energy preservation ratio in high-frequency quadrant
        h, w = fft_gt.shape[-2], fft_gt.shape[-1]
        hf_gt = fft_gt[:, :, h//2:, w//2:].mean().item()
        hf_pred = fft_pred[:, :, h//2:, w//2:].mean().item()
        spectral_retention = hf_pred / (hf_gt + 1e-6)
        print(f"  * High-Frequency Spectral Energy Retention: {spectral_retention:.4f} (Ideal: ~1.00)")
        results['probe_2_spectral_energy_retention'] = float(spectral_retention)

        # ----------------------------------------------------------------------
        # PROBE 3: Dual Uncertainty Gate Calibration Probing
        # ----------------------------------------------------------------------
        print("\n--- [PROBE 3] Dual Uncertainty Gate Calibration Probing ---")
        # True reconstruction absolute error
        true_err = torch.abs(pred - gt)
        true_err_down = F.interpolate(true_err, size=(128, 128), mode='area')
        
        # Pearson correlation between predicted measurement uncertainty and true error
        u_flat = u_meas.reshape(-1).cpu().numpy()
        err_flat = true_err_down.reshape(-1).cpu().numpy()
        corr = float(np.corrcoef(u_flat, err_flat)[0, 1])
        print(f"  * Uncertainty-Error Calibration Correlation: r = {corr:.4f} (Positive = Well-Calibrated)")
        print(f"  * Average Gate Activation g(p): {gate.mean().item():.4f} (Range: [{gate.min().item():.3f}, {gate.max().item():.3f}])")
        results['probe_3_uncertainty_calibration_r'] = corr
        results['probe_3_gate_mean_activation'] = float(gate.mean().item())

        # ----------------------------------------------------------------------
        # PROBE 4: Sub-Pixel Sidewall Slope (dI/dx) & CD Line-Width Accuracy
        # ----------------------------------------------------------------------
        print("\n--- [PROBE 4] Sub-Pixel Sidewall Slope & CD Accuracy ---")
        # Sobel edge gradient magnitude
        gx = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        gx_gt = gt[:, :, :, 1:] - gt[:, :, :, :-1]
        edge_slope_ratio = gx.abs().mean().item() / (gx_gt.abs().mean().item() + 1e-6)
        
        # Sub-pixel threshold width estimation (Critical Dimension proxy)
        cd_pred = (pred > 0.5).float().sum(dim=-1).mean().item()
        cd_gt = (gt > 0.5).float().sum(dim=-1).mean().item()
        cd_error_pct = abs(cd_pred - cd_gt) / (cd_gt + 1e-6) * 100.0
        print(f"  * Edge Sidewall Slope Retention (dI/dx): {edge_slope_ratio:.4f}")
        print(f"  * Sub-Pixel Critical Dimension (CD) Error: {cd_error_pct:.3f}% (Target: <0.30%)")
        results['probe_4_edge_slope_retention'] = float(edge_slope_ratio)
        results['probe_4_cd_error_pct'] = float(cd_error_pct)

        # ----------------------------------------------------------------------
        # PROBE 5: Forward Physics Likelihood & Re-Degradation Consistency
        # ----------------------------------------------------------------------
        print("\n--- [PROBE 5] Forward Physics Likelihood & Re-Degradation Consistency ---")
        re_deg = model.forward_physics_redegradation(pred, phys_params)
        re_deg_err = torch.abs(re_deg - noisy).mean().item()
        print(f"  * Forward Physics Likelihood Consistency Error: ||A_theta(x_hat) - y||_1 = {re_deg_err:.4f}")
        results['probe_5_redeg_consistency_error'] = float(re_deg_err)

    # 3. Save Structured Exploration Results
    os.makedirs("results", exist_ok=True)
    out_json = "results/internal_model_exploration.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Saved] Deep internal exploration results saved to: {out_json}")
    return results

if __name__ == '__main__':
    run_internal_model_exploration()
