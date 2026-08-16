import os, sys
if os.environ.get('ALLOW_LOCAL_TRAINING') != '1':
    raise RuntimeError('LOCAL TRAINING IS PERMANENTLY BLOCKED. ALL TRAINING MUST RUN ON RUNPOD H100 SXM.')
"""
Master Automated Sequential & Parallel 100-Epoch Pipeline.
Module: src/training/sequential_100epoch_orchestrator.py

Execution Paradigm:
- Trains all 6 architectures in strict, automated succession for 100 epochs each:
  1. EviSEM-2X (Dual Physical Stem + Continuous Degradation Bank + SEM-LayoutSSM + Uncertainty Gate)
  2. NNT-WNet++-SymSR (Conv-LoRA + Neural Noise Translation + Dual-Path WNet++ + Neuro-Symbolic Certification)
  3. PhyJEPA-Mamba (SEM-DCJEPA Invariant Topology + PitchMamba)
  4. UMDT-Hybrid (Unified Multi-Degradation Transformer + FDCA + FiLM-DiT Prior)
  5. Restormer-SEM (Multi-Dconv Headed Transposed Channel Attention)
  6. FFT-Net (2D Real Spectral Residual Fourier Network)

Hardware & Metrology Guarantees:
- Pure GPU FP32 / TF32 Acceleration on NVIDIA GeForce RTX 5070 Ti.
- System RAM hard-locked strictly <= 3.0 GB.
- SSD write caching PERMANENTLY DISABLED via Direct Write-Through.
- Pre-Flight Verification executed before each model starts.
- Automatic checkpointing and evaluation on validation split.
"""

import os
import sys
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import gc
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.dataset import MetrologyDataset
from src.models.evisem_2x import EviSEM2x
from src.models.nnt_wnet_sym_sr import NNTWNetSymSR
from src.models.phyjepa_mamba import PhyJEPAMambaSR
from src.models.umdt_hybrid import UMDTSR
from src.models.restormer import RestormerSEM
from src.models.fft_net import FFTNetSR
from src.losses.composite_loss import SemiconductorCompositeLoss
from src.benchmark.metrics import MetricEvaluator
from src.utils.preflight_verifier import verify_and_optimize_model_preflight, get_current_ram_mb, enforce_strict_hardware_rules

def instantiate_model_by_name(model_name: str, device: str):
    m = model_name.lower()
    if m in ('evisem_2x', 'evisem'):
        return EviSEM2x(dim=36, num_blocks=4).to(device)
    elif m in ('nnt_wnet_sym', 'nnt_wnet', 'nnt'):
        return NNTWNetSymSR(in_channels=1, out_channels=1, dim=36).to(device)
    elif m in ('phyjepa_mamba', 'phyjepa'):
        return PhyJEPAMambaSR(dim=36, num_blocks=4).to(device)
    elif m in ('umdt_hybrid', 'umdt', 'umdtsr'):
        return UMDTSR(in_channels=1, out_channels=1, dim=36).to(device)
    elif m == 'restormer':
        return RestormerSEM(dim=36, num_blocks=[2, 3, 3, 4], num_refinement_blocks=2, heads=[1, 2, 4, 8]).to(device)
    elif m == 'fft_net':
        return FFTNetSR(width=36).to(device)
    else:
        raise ValueError(f"Unknown architecture: {model_name}")

def train_single_architecture_100_epochs(
    model_name: str,
    epochs: int = 100,
    batch_size: int = 8,
    lr: float = 5e-4,
    device: str = 'cuda'
):
    print(f"\n{'='*80}")
    print(f"=== INITIALIZING 100-EPOCH TRAINING: {model_name.upper()} on {device.upper()} ===")
    print(f"{'='*80}")

    # 1. Enforce Hardware Laws
    enforce_strict_hardware_rules()

    # 2. Datasets (preload_to_ram=False for RAM <= 3.0 GB)
    train_dataset = MetrologyDataset(data_dir="data/raw", split="train", split_ratio=0.9, preload_to_ram=False, augment=True)
    val_dataset = MetrologyDataset(data_dir="data/raw", split="val", split_ratio=0.9, preload_to_ram=False, augment=False)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    # 3. Model Creation & Pre-Flight Verification Gate
    raw_model = instantiate_model_by_name(model_name, device)
    criterion = SemiconductorCompositeLoss(w_charb=1.0, w_fft=0.1, w_ssim=0.2, w_sobel=0.05).to(device)
    
    # Run Pre-Flight Audit (Verifies RAM <= 3 GB, SSD write-through, zero NaNs, channels-last layout)
    model = verify_and_optimize_model_preflight(raw_model, criterion, device=device)

    # 4. Fused Optimizer & Cosine Annealing Scheduler
    try:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, fused=True)
    except Exception:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    evaluator = MetricEvaluator(device=device)

    save_dir = os.path.join("checkpoints", model_name.lower())
    os.makedirs(save_dir, exist_ok=True)
    best_path = os.path.join(save_dir, "best_model.pth")
    latest_path = os.path.join(save_dir, "latest_model.pth")

    best_psnr = -1.0
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        epoch_start = time.time()

        for batch_idx, batch in enumerate(train_loader):
            noisy = batch['noisy'].to(device, memory_format=torch.channels_last, non_blocking=True)
            gt = batch['gt'].to(device, memory_format=torch.channels_last, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            pred_out = model(noisy)
            pred = pred_out[0] if isinstance(pred_out, tuple) else pred_out
            pred = torch.nan_to_num(pred, nan=0.5, posinf=1.0, neginf=0.0)

            loss_out = criterion(pred, gt)
            loss = loss_out[0] if isinstance(loss_out, tuple) else loss_out

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_losses.append(loss.item())

        scheduler.step()
        epoch_dur = time.time() - epoch_start
        mean_loss = float(np.mean(train_losses)) if train_losses else 0.0
        current_ram = get_current_ram_mb()

        # Validation Step
        if epoch % 2 == 0 or epoch == epochs:
            model.eval()
            val_psnrs, val_ssims, val_ms_ssims = [], [], []
            with torch.no_grad():
                for batch in val_loader:
                    noisy = batch['noisy'].to(device, memory_format=torch.channels_last, non_blocking=True)
                    gt = batch['gt'].to(device, memory_format=torch.channels_last, non_blocking=True)
                    pred_out = model(noisy)
                    pred = pred_out[0] if isinstance(pred_out, tuple) else pred_out
                    pred = torch.nan_to_num(pred, nan=0.5, posinf=1.0, neginf=0.0)

                    val_psnrs.append(evaluator.calculate_psnr(pred, gt))
                    val_ssims.append(evaluator.calculate_ssim(pred, gt))
                    val_ms_ssims.append(evaluator.calculate_ms_ssim(pred, gt))

            mean_psnr = float(np.mean(val_psnrs))
            mean_ssim = float(np.mean(val_ssims))
            mean_ms_ssim = float(np.mean(val_ms_ssims))

            # Save Latest Checkpoint
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'psnr': mean_psnr,
                'ssim': mean_ssim,
                'ms_ssim': mean_ms_ssim
            }, latest_path)

            # Save Best Checkpoint
            if mean_psnr > best_psnr:
                best_psnr = mean_psnr
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'best_psnr': best_psnr,
                    'best_ssim': mean_ssim,
                    'best_ms_ssim': mean_ms_ssim
                }, best_path)
                saved_mark = " [*BEST SAVED*]"
            else:
                saved_mark = ""

            print(f"[{model_name.upper()}] Epoch [{epoch:03d}/{epochs:03d}] ({epoch_dur:.2f}s) | Loss: {mean_loss:.4f} | Val PSNR: {mean_psnr:.2f}dB | SSIM: {mean_ssim:.4f} | MS-SSIM: {mean_ms_ssim:.4f} | Host RAM: {current_ram:.0f}MB{saved_mark}")
        else:
            print(f"[{model_name.upper()}] Epoch [{epoch:03d}/{epochs:03d}] ({epoch_dur:.2f}s) | Loss: {mean_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f} | Host RAM: {current_ram:.0f}MB")

        # Memory Cleanup & Cache Recycle
        if current_ram > 2600:
            gc.collect()
            torch.cuda.empty_cache()

    total_min = (time.time() - start_time) / 60.0
    print(f"\n>>> [COMPLETED 100 EPOCHS: {model_name.upper()}] Total Time: {total_min:.2f} min | Best Val PSNR: {best_psnr:.2f} dB <<<\n")
    
    # Free model memory before launching next architecture
    del model, optimizer, scheduler, train_loader, val_loader
    torch.cuda.empty_cache()
    gc.collect()
    
    return best_psnr

def run_automated_suite(epochs: int = 100, batch_size: int = 8, lr: float = 5e-4):
    models = ['evisem_2x', 'nnt_wnet_sym', 'phyjepa_mamba', 'umdt_hybrid', 'restormer', 'fft_net']
    print(f"\n================================================================================")
    print(f"=== LAUNCHING AUTOMATED SEQUENTIAL 100-EPOCH TRAINING SUITE (6 ARCHITECTURES) ===")
    print(f"================================================================================")
    
    suite_results = {}
    total_suite_start = time.time()

    for idx, model_name in enumerate(models, 1):
        print(f"\n################################################################################")
        print(f"### ARCHITECTURE {idx}/{len(models)}: {model_name.upper()} (100 EPOCHS) ###")
        print(f"################################################################################")
        
        best_score = train_single_architecture_100_epochs(
            model_name=model_name,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )
        suite_results[model_name] = best_score

    suite_total_min = (time.time() - total_suite_start) / 60.0
    print(f"\n================================================================================")
    print(f"=== ALL 6 ARCHITECTURES SUCCESSFULLY TRAINED FOR {epochs} EPOCHS EACH ===")
    print(f"=== Total Suite Runtime: {suite_total_min:.2f} minutes ===")
    print(f"================================================================================")
    for m, score in suite_results.items():
        print(f"  * {m.upper()}: Best Validation PSNR = {score:.2f} dB")
    print(f"================================================================================\n")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Automated 100-Epoch Multi-Model Orchestrator")
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=5e-4)
    args = parser.parse_args()

    run_automated_suite(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
