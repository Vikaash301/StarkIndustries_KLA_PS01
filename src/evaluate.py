import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
import glob
import json
import time
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from src.data.dataset import MetrologyDataset, SemiconductorDataset
from src.models.s_nafnet import SNAFNetSR
from src.models.restormer import RestormerSEM
from src.models.fft_net import FFTNetSR
from src.models.ensemble import ModelEnsemble, TestTimeAugmentation
from src.benchmark.metrics import MetricEvaluator
from src.evaluation.visualize import create_comparison_grid

class BicubicBaseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bicubic', align_corners=False)
    def forward(self, x):
        return torch.clamp(self.up(x), 0.0, 1.0)


class SyntheticEvaluationDataset(Dataset):
    """Dataset for OOD Synthetic Semiconductor Morphology evaluation."""
    def __init__(self, synthetic_dir="data/synthetic", morphology=None):
        super().__init__()
        self.samples = []
        if morphology:
            m_dirs = [os.path.join(synthetic_dir, morphology)]
        else:
            m_dirs = [os.path.join(synthetic_dir, m) for m in ["line_space", "contact_holes", "finfet", "sram"] if os.path.exists(os.path.join(synthetic_dir, m))]
        
        for m_dir in m_dirs:
            gt_files = sorted(glob.glob(os.path.join(m_dir, "gt_*.npy")))
            for gt_p in gt_files:
                base = os.path.basename(gt_p).replace("gt_", "noisy_lr_")
                lr_p = os.path.join(m_dir, base)
                if os.path.exists(lr_p):
                    self.samples.append((lr_p, gt_p, os.path.basename(gt_p), os.path.basename(m_dir)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        lr_p, gt_p, fname, morph = self.samples[idx]
        lr = np.load(lr_p).astype(np.float32)
        gt = np.load(gt_p).astype(np.float32)
        return {
            'noisy': torch.from_numpy(lr).unsqueeze(0),
            'gt': torch.from_numpy(gt).unsqueeze(0),
            'filename': fname,
            'morphology': morph,
            'idx': idx
        }


def evaluate_model_on_split(model, loader, evaluator, device, name="Model", save_vis_dirs=None, max_vis_samples=5, prefix="val"):
    model.eval()
    psnrs = []
    ssims = []
    ms_ssims = []
    lpips_list = []

    if save_vis_dirs is None:
        save_vis_dirs = []
    elif isinstance(save_vis_dirs, str):
        save_vis_dirs = [save_vis_dirs]

    vis_count = 0
    with torch.no_grad():
        for i, batch in enumerate(tqdm(loader, desc=f"Evaluating {name} ({prefix})", leave=False)):
            noisy = batch['noisy'].to(device)
            gt = batch['gt'].to(device)

            with torch.amp.autocast('cuda', enabled=(device == 'cuda')):
                pred = model(noisy)

            for b in range(noisy.shape[0]):
                p = pred[b:b+1]
                g = gt[b:b+1]
                psnr_val = evaluator.calculate_psnr(p, g)
                ssim_val = evaluator.calculate_ssim(p, g)
                ms_ssim_val = evaluator.calculate_ms_ssim(p, g)

                psnrs.append(psnr_val)
                ssims.append(ssim_val)
                ms_ssims.append(ms_ssim_val)

                if vis_count < max_vis_samples and save_vis_dirs:
                    lp = evaluator.calculate_lpips(p, g)
                    lpips_list.append(lp)
                    clean_name = name.lower().replace(' ', '_').replace('+', '').replace('x', '')
                    for d in save_vis_dirs:
                        os.makedirs(d, exist_ok=True)
                        vis_path = os.path.join(d, f"{prefix}_{clean_name}_sample_{vis_count}.png")
                        title = f"{name} | {prefix.upper()} Sample {vis_count} | PSNR: {psnr_val:.2f}dB | SSIM: {ssim_val:.4f}"
                        create_comparison_grid(noisy[b], pred[b], gt[b], vis_path, title=title)
                    vis_count += 1
                elif len(lpips_list) < 20 and (i % 2 == 0):
                    # compute some sample lpips for fast evaluation
                    lp = evaluator.calculate_lpips(p, g)
                    lpips_list.append(lp)

    # Profile Latency and VRAM
    profile = evaluator.profile_latency(model, input_shape=(1, 1, 128, 128), device=device)

    return {
        'name': name,
        'psnr': float(np.mean(psnrs)),
        'ssim': float(np.mean(ssims)),
        'ms_ssim': float(np.mean(ms_ssims)),
        'lpips': float(np.mean(lpips_list)) if lpips_list else 0.0,
        'latency_ms': profile['latency_ms_avg'],
        'latency_ms_std': profile.get('latency_ms_std', 0.0),
        'fps': profile['fps'],
        'params_m': profile['params_m'],
        'vram_mb': profile.get('vram_mb', 0.0)
    }


def main():
    parser = argparse.ArgumentParser(description="Semiconductor Multi-Model Benchmark Evaluation")
    parser.add_argument('--data_root', type=str, default='data/train')
    parser.add_argument('--synthetic_dir', type=str, default='data/synthetic')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--output_dir', type=str, default='results')
    parser.add_argument('--deliverables_dir', type=str, default='deliverables')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"=== Running Full Benchmark & OOD Suite on {device.upper()} ===")

    # 1. In-Distribution Validation Dataset
    val_data_path = args.data_root
    if not os.path.exists(val_data_path) and os.path.exists("data/raw/train"):
        val_data_path = "data/raw/train"
    elif not os.path.exists(val_data_path) and os.path.exists("data/raw"):
        val_data_path = "data/raw"

    val_dataset = MetrologyDataset(data_dir=val_data_path, split='val', split_ratio=0.9, augment=False, preload_to_ram=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)
    evaluator = MetricEvaluator(device=device)

    # 2. Synthetic OOD Datasets (4 morphologies)
    ood_loaders = {}
    morphologies = ["line_space", "contact_holes", "finfet", "sram"]
    for m in morphologies:
        ds = SyntheticEvaluationDataset(synthetic_dir=args.synthetic_dir, morphology=m)
        if len(ds) > 0:
            ood_loaders[m] = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
    
    # Combined OOD Loader
    ds_all_ood = SyntheticEvaluationDataset(synthetic_dir=args.synthetic_dir, morphology=None)
    if len(ds_all_ood) > 0:
        ood_loaders['ood_combined'] = DataLoader(ds_all_ood, batch_size=16, shuffle=False, num_workers=0)

    # Visualization Output Directories
    vis_dirs = [
        os.path.join(args.output_dir, 'comparisons'),
        os.path.join(args.output_dir, 'visuals'),
        os.path.join(args.deliverables_dir, 'visual_evidence')
    ]
    for d in vis_dirs:
        os.makedirs(d, exist_ok=True)

    # Instantiate Models
    models_to_eval = {}

    # Model 0: Bicubic Baseline
    models_to_eval['Bicubic Baseline'] = BicubicBaseline().to(device)

    # Model 1: S-NAFNet
    snafnet_path = os.path.join(args.checkpoint_dir, 's_nafnet', 'best_model.pth')
    if os.path.exists(snafnet_path):
        ckpt = torch.load(snafnet_path, map_location=device)
        state_dict = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
        intro_weight = state_dict.get('intro.weight', None)
        width = intro_weight.shape[0] if intro_weight is not None else 36
        m_snaf = SNAFNetSR(width=width).to(device)
        m_snaf.load_state_dict(state_dict, strict=False)
        models_to_eval['S-NAFNet'] = m_snaf

    # Model 2: Restormer-SEM
    restormer_path = os.path.join(args.checkpoint_dir, 'restormer', 'best_model.pth')
    if os.path.exists(restormer_path):
        m_rest = RestormerSEM(dim=36).to(device)
        ckpt = torch.load(restormer_path, map_location=device)
        state_dict = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
        m_rest.load_state_dict(state_dict, strict=False)
        models_to_eval['Restormer-SEM'] = m_rest

    # Model 3: FFT-Net
    fft_path = os.path.join(args.checkpoint_dir, 'fft_net', 'best_model.pth')
    if os.path.exists(fft_path):
        m_fft = FFTNetSR(width=36).to(device)
        ckpt = torch.load(fft_path, map_location=device)
        state_dict = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
        m_fft.load_state_dict(state_dict, strict=False)
        models_to_eval['FFT-Net'] = m_fft

    # Model 4: Multi-Model Ensemble + 8x TTA
    candidate_models = [models_to_eval[k] for k in ['S-NAFNet', 'Restormer-SEM', 'FFT-Net'] if k in models_to_eval]
    if len(candidate_models) >= 2:
        opt_weights_path = os.path.join(args.output_dir, 'optimal_ensemble_weights.json')
        weights = None
        if os.path.exists(opt_weights_path):
            try:
                with open(opt_weights_path, 'r') as f:
                    w_data = json.load(f)
                    w_dict = w_data.get('weights', {})
                    weights = [w_dict.get('S-NAFNet', 0.0945), w_dict.get('Restormer-SEM', 0.9055)]
                    if len(candidate_models) == 3:
                        weights.append(w_dict.get('FFT-Net', 0.0))
                    w_sum = sum(weights)
                    weights = [w / w_sum for w in weights]
            except Exception as e:
                print(f"Note: Using default Bayes weights: {e}")
                weights = [0.0945, 0.9055, 0.0][:len(candidate_models)]
        else:
            weights = [0.0945, 0.9055, 0.0][:len(candidate_models)]

        ensemble_tta = ModelEnsemble(candidate_models, weights=weights, use_tta=True).to(device)
        models_to_eval['Ensemble + 8x TTA'] = ensemble_tta

    results = []

    print("\n" + "="*95)
    print(f"{'Evaluating In-Distribution Validation Split (320 pairs)':^95}")
    print("="*95)

    for name, model in models_to_eval.items():
        print(f"-> Evaluating {name}...")
        res = evaluate_model_on_split(
            model, val_loader, evaluator, device,
            name=name, save_vis_dirs=vis_dirs, max_vis_samples=5, prefix="val"
        )
        
        # Also run OOD evaluations on this model
        ood_breakdown = {}
        for m_name, ood_loader in ood_loaders.items():
            print(f"   -> OOD {m_name}...")
            ood_res = evaluate_model_on_split(
                model, ood_loader, evaluator, device,
                name=name, save_vis_dirs=vis_dirs if name in ['Restormer-SEM', 'Ensemble + 8x TTA'] else None,
                max_vis_samples=3, prefix=f"ood_{m_name}"
            )
            ood_breakdown[m_name] = {
                'psnr': ood_res['psnr'],
                'ssim': ood_res['ssim'],
                'ms_ssim': ood_res['ms_ssim'],
                'lpips': ood_res['lpips']
            }

        res['ood_breakdown'] = ood_breakdown
        results.append(res)

    # Save summary tables to results and deliverables
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.deliverables_dir, exist_ok=True)

    summary_path_1 = os.path.join(args.output_dir, 'benchmark_results.json')
    summary_path_2 = os.path.join(args.deliverables_dir, 'benchmark_results.json')

    with open(summary_path_1, 'w') as f:
        json.dump(results, f, indent=2)

    with open(summary_path_2, 'w') as f:
        json.dump(results, f, indent=2)

    # Print In-Distribution Summary Table
    print("\n" + "="*105)
    print(f"{'Model':<24} | {'PSNR (dB)':<10} | {'SSIM':<8} | {'MS-SSIM':<8} | {'LPIPS':<8} | {'Latency':<10} | {'FPS':<8} | {'VRAM (MB)':<10} | {'Params (M)':<10}")
    print("-"*105)
    for r in results:
        vram_str = f"{r.get('vram_mb', 0.0):.1f}"
        print(f"{r['name']:<24} | {r['psnr']:<10.2f} | {r['ssim']:<8.4f} | {r['ms_ssim']:<8.4f} | {r['lpips']:<8.4f} | {r['latency_ms']:<8.2f}ms | {r['fps']:<8.1f} | {vram_str:<10} | {r['params_m']:<10.2f}")
    print("="*105 + "\n")

    # Print OOD Robustness Summary Table
    print("="*105)
    print(f"{'Model':<24} | {'Line-Space':<15} | {'Contact Holes':<15} | {'FinFET':<15} | {'SRAM':<15} | {'Combined OOD':<15}")
    print("-"*105)
    for r in results:
        ood = r.get('ood_breakdown', {})
        ls = f"{ood.get('line_space', {}).get('psnr', 0.0):.2f}dB / {ood.get('line_space', {}).get('ssim', 0.0):.3f}"
        ch = f"{ood.get('contact_holes', {}).get('psnr', 0.0):.2f}dB / {ood.get('contact_holes', {}).get('ssim', 0.0):.3f}"
        ff = f"{ood.get('finfet', {}).get('psnr', 0.0):.2f}dB / {ood.get('finfet', {}).get('ssim', 0.0):.3f}"
        sr = f"{ood.get('sram', {}).get('psnr', 0.0):.2f}dB / {ood.get('sram', {}).get('ssim', 0.0):.3f}"
        co = f"{ood.get('ood_combined', {}).get('psnr', 0.0):.2f}dB / {ood.get('ood_combined', {}).get('ssim', 0.0):.3f}"
        print(f"{r['name']:<24} | {ls:<15} | {ch:<15} | {ff:<15} | {sr:<15} | {co:<15}")
    print("="*105 + "\n")

    print(f"Benchmark results successfully saved to:\n- {summary_path_1}\n- {summary_path_2}")


if __name__ == '__main__':
    main()
