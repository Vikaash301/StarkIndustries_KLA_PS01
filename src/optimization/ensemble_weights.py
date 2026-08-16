"""
Bayes-Optimal Ensemble Weight Optimizer using Nelder-Mead Simplex on Metrology Loss.
Module: src/optimization/ensemble_weights.py
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import json
import numpy as np
import torch
from scipy.optimize import minimize
from torch.utils.data import DataLoader

from src.models.s_nafnet import SNAFNetSR
from src.models.restormer import RestormerSEM
from src.models.fft_net import FFTNetSR
from src.models.ensemble import ModelEnsemble, TestTimeAugmentation
from src.data.dataset import get_dataloaders
from src.losses.composite_loss import SemiconductorCompositeLoss
from src.benchmark.metrics import MetricEvaluator

def optimize_weights():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"=== Optimizing Ensemble Weights on {device.upper()} via Nelder-Mead Simplex ===")

    # 1. Load trained models
    models = []
    names = []

    snaf_path = 'checkpoints/s_nafnet/best_model.pth'
    if os.path.exists(snaf_path):
        m1 = SNAFNetSR(width=36).to(device)
        ckpt = torch.load(snaf_path, map_location=device)
        m1.load_state_dict(ckpt.get('model_state_dict', ckpt), strict=False)
        m1.eval()
        models.append(m1)
        names.append('S-NAFNet')

    rest_path = 'checkpoints/restormer/best_model.pth'
    if os.path.exists(rest_path):
        m2 = RestormerSEM(dim=36).to(device)
        ckpt = torch.load(rest_path, map_location=device)
        m2.load_state_dict(ckpt.get('model_state_dict', ckpt), strict=False)
        m2.eval()
        models.append(m2)
        names.append('Restormer-SEM')

    fft_path = 'checkpoints/fft_net/best_model.pth'
    if os.path.exists(fft_path):
        m3 = FFTNetSR(width=36).to(device)
        ckpt = torch.load(fft_path, map_location=device)
        m3.load_state_dict(ckpt.get('model_state_dict', ckpt), strict=False)
        m3.eval()
        models.append(m3)
        names.append('FFT-Net')

    if len(models) < 2:
        print("Need at least 2 models to optimize weights.")
        return

    # 2. Get Validation Loader directly from MetrologyDataset
    from src.data.dataset import MetrologyDataset
    val_dataset = MetrologyDataset(data_dir="data/train", split="val", split_ratio=0.9, preload_to_ram=True, augment=False)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=0)
    print(f"Loaded validation set: {len(val_dataset)} samples.")
    evaluator = MetricEvaluator(device=device)
    criterion = SemiconductorCompositeLoss(w_charb=1.0, w_fft=0.1, w_ssim=0.2, w_sobel=0.05).to(device)

    # 3. Precompute validation predictions from each model to make Nelder-Mead instant
    print(f"Precomputing validation predictions for {len(models)} models across {len(val_loader)} batches...")
    all_preds = [[] for _ in models]
    all_gts = []

    with torch.no_grad():
        for batch in val_loader:
            noisy = batch['noisy'].to(device)
            gt = batch['gt'].to(device)
            all_gts.append(gt)

            for i, model in enumerate(models):
                pred = model(noisy)
                all_preds[i].append(pred)

    num_models = len(models)

    # 4. Define Objective Function (Metrology Loss on Simplex)
    def objective_fn(raw_weights):
        # Softmax normalization ensures convex weights on the simplex (sum(w) = 1, w_i >= 0)
        exp_w = np.exp(raw_weights - np.max(raw_weights))
        weights = exp_w / np.sum(exp_w)

        total_loss = 0.0
        with torch.no_grad():
            for b_idx in range(len(all_gts)):
                gt_b = all_gts[b_idx]
                fused_pred = sum(weights[i] * all_preds[i][b_idx] for i in range(num_models))
                fused_pred = torch.clamp(fused_pred, 0.0, 1.0)
                loss_val, _ = criterion(fused_pred, gt_b)
                total_loss += loss_val.item()

        return total_loss / len(all_gts)

    # 5. Nelder-Mead Optimization
    initial_guess = np.ones(num_models) / num_models
    print(f"Initial uniform weights: {initial_guess}")
    init_loss = objective_fn(np.zeros(num_models))
    print(f"Initial Metrology Loss: {init_loss:.6f}")

    res = minimize(objective_fn, np.zeros(num_models), method='Nelder-Mead', options={'maxiter': 200, 'disp': True})

    exp_w = np.exp(res.x - np.max(res.x))
    opt_weights = (exp_w / np.sum(exp_w)).tolist()

    print("\n" + "="*60)
    print("=== OPTIMAL BAYES ENSEMBLE WEIGHTS FOUND ===")
    for name, w in zip(names, opt_weights):
        print(f"  * {name:<18}: {w:.4f} ({w*100:.2f}%)")
    print(f"Optimized Metrology Loss: {res.fun:.6f} (Gain: {init_loss - res.fun:+.6f})")
    print("="*60)

    # Save to json config
    out_path = 'results/optimal_ensemble_weights.json'
    os.makedirs('results', exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump({'weights': dict(zip(names, opt_weights)), 'metrology_loss': res.fun, 'gain': init_loss - res.fun}, f, indent=2)
    print(f"Saved optimal weights to {out_path}")

if __name__ == '__main__':
    optimize_weights()
