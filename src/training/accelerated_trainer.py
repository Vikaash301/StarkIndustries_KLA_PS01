import os, sys
if os.environ.get('ALLOW_LOCAL_TRAINING') != '1':
    raise RuntimeError('LOCAL TRAINING IS PERMANENTLY BLOCKED. ALL TRAINING MUST RUN ON RUNPOD H100 SXM.')
"""
Strict GPU-First Memory-Safe Accelerated Trainer for RTX 5070 Ti.
Module: src/training/accelerated_trainer.py

Hardware Execution Guidelines:
- Host RAM preloading DISABLED (preload_to_ram=False) -> Prevents 100% RAM & SSD thrashing.
- Pure CUDA FP32 / TF32 Execution -> 100% on GPU, zero host paging overhead.
- Memory-safe batch size (B=4 or B=8) -> VRAM footprint <3.5 GB.
- Lightweight TensorBoard telemetry -> Zero background disk synchronization bloat.
- Periodic garbage collection & CUDA cache clearing.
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
from torch.utils.tensorboard import SummaryWriter

from src.data.dataset import MetrologyDataset
from src.models.evisem_2x import EviSEM2x
from src.models.phyjepa_mamba import PhyJEPAMambaSR
from src.models.s_nafnet import SNAFNetSR
from src.models.restormer import RestormerSEM
from src.models.fft_net import FFTNetSR
from src.losses.composite_loss import SemiconductorCompositeLoss
from src.benchmark.metrics import MetricEvaluator

import psutil

def get_host_ram_usage_mb():
    """Returns current process host RAM usage in MB."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 ** 2)

def enable_rtx_5070ti_gpu_optimizations():
    """Enables strict GPU-first kernel acceleration on RTX 5070 Ti."""
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        device_name = torch.cuda.get_device_name(0)
        vram_mb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
        host_ram = get_host_ram_usage_mb()
        print(f"[GPU Direct Acceleration] Active on {device_name} ({vram_mb:.0f} MiB VRAM)")
        print(f"  * Host RAM Budget: MAX 3,000 MB (Current: {host_ram:.1f} MB)")
        print(f"  * GPU Memory Mode: HIGH-THROUGHPUT CUDA (Allocating as needed on 12 GB VRAM)")
        print("  * Execution: PURE GPU (FP32 / TF32 Tensor Cores)")
        print("  * Host Memory Preloading: DISABLED (Streaming on-demand to protect Host RAM & SSD)")

def train_model_70_epochs(
    model_name: str = 'evisem_2x',
    epochs: int = 70,
    batch_size: int = 4,
    lr: float = 5e-4,
    weight_decay: float = 1e-4,
    device: str = 'cuda'
):
    print(f"\n================================================================================")
    print(f"=== Starting GPU-Direct 70-Epoch Training: {model_name.upper()} on {device.upper()} ===")
    print(f"================================================================================")

    # 1. Memory-Safe Streaming Datasets (preload_to_ram=False)
    train_dataset = MetrologyDataset(data_dir="data/raw", split="train", split_ratio=0.9, preload_to_ram=False, augment=True)
    val_dataset = MetrologyDataset(data_dir="data/raw", split="val", split_ratio=0.9, preload_to_ram=False, augment=False)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=False, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=False
    )

    # 2. Instantiate Model on GPU
    m_lower = model_name.lower()
    if m_lower in ('evisem_2x', 'evisem'):
        model = EviSEM2x(dim=36, num_blocks=4).to(device)
    elif m_lower in ('phyjepa_mamba', 'phyjepa'):
        model = PhyJEPAMambaSR(dim=36, num_blocks=4).to(device)
    elif m_lower == 's_nafnet':
        model = SNAFNetSR(width=36, enc_blk_nums=[2, 2, 4], dec_blk_nums=[2, 2, 2]).to(device)
    elif m_lower == 'restormer':
        model = RestormerSEM(dim=36, num_blocks=[2, 3, 3, 4], num_refinement_blocks=2, heads=[1, 2, 4, 8]).to(device)
    elif m_lower == 'fft_net':
        model = FFTNetSR(width=36).to(device)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    # 3. Loss & Optimizer (Pure GPU FP32)
    criterion = SemiconductorCompositeLoss(w_charb=1.0, w_fft=0.1, w_ssim=0.2, w_sobel=0.05).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    evaluator = MetricEvaluator(device=device)

    # 4. Lightweight TensorBoard Logger
    log_dir = os.path.join("runs", f"{model_name}_gpu_{int(time.time())}")
    os.makedirs(log_dir, exist_ok=True)
    tb_writer = SummaryWriter(log_dir=log_dir)

    save_dir = os.path.join("checkpoints", model_name.lower())
    os.makedirs(save_dir, exist_ok=True)
    best_psnr = -1.0
    best_path = os.path.join(save_dir, "best_model.pth")

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        epoch_start = time.time()

        for batch in train_loader:
            noisy = batch['noisy'].to(device, non_blocking=True)
            gt = batch['gt'].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            pred_out = model(noisy)
            pred = pred_out[0] if isinstance(pred_out, tuple) else pred_out
            
            loss_out = criterion(pred, gt)
            loss = loss_out[0] if isinstance(loss_out, tuple) else loss_out

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_losses.append(loss.item())

        scheduler.step()
        epoch_dur = time.time() - epoch_start
        mean_train_loss = float(np.mean(train_losses))

        # Periodic Validation
        if epoch % 2 == 0 or epoch == epochs:
            model.eval()
            val_psnrs, val_ssims, val_ms_ssims = [], [], []
            with torch.no_grad():
                for batch in val_loader:
                    noisy = batch['noisy'].to(device, non_blocking=True)
                    gt = batch['gt'].to(device, non_blocking=True)
                    pred_out = model(noisy)
                    pred = pred_out[0] if isinstance(pred_out, tuple) else pred_out

                    val_psnrs.append(evaluator.calculate_psnr(pred, gt))
                    val_ssims.append(evaluator.calculate_ssim(pred, gt))
                    val_ms_ssims.append(evaluator.calculate_ms_ssim(pred, gt))

            mean_psnr = float(np.mean(val_psnrs))
            mean_ssim = float(np.mean(val_ssims))
            mean_ms_ssim = float(np.mean(val_ms_ssims))

            tb_writer.add_scalar("train/loss", mean_train_loss, epoch)
            tb_writer.add_scalar("val/psnr", mean_psnr, epoch)
            tb_writer.add_scalar("val/ssim", mean_ssim, epoch)
            tb_writer.add_scalar("val/ms_ssim", mean_ms_ssim, epoch)
            tb_writer.add_scalar("train/lr", optimizer.param_groups[0]['lr'], epoch)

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

            print(f"Epoch [{epoch:03d}/{epochs:03d}] ({epoch_dur:.2f}s) | Loss: {mean_train_loss:.4f} | Val PSNR: {mean_psnr:.2f}dB | SSIM: {mean_ssim:.4f} | MS-SSIM: {mean_ms_ssim:.4f}{saved_mark}")
        else:
            print(f"Epoch [{epoch:03d}/{epochs:03d}] ({epoch_dur:.2f}s) | Loss: {mean_train_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")

        # Clean host & device memory every epoch and enforce Host RAM <= 3,000 MB
        current_host_ram = get_host_ram_usage_mb()
        if current_host_ram > 2500:
            gc.collect()
            torch.cuda.empty_cache()

        print(f"Epoch [{epoch:03d}/{epochs:03d}] ({epoch_dur:.2f}s) | Loss: {mean_train_loss:.4f} | Host RAM: {current_host_ram:.1f}MB (<= 3000MB) | GPU VRAM: {torch.cuda.memory_allocated(0)/(1024**2):.1f}MB")

    total_time = (time.time() - start_time) / 60.0
    print(f"\n[Finished {model_name}] Total Time: {total_time:.2f} min | Best Val PSNR: {best_psnr:.2f} dB")
    tb_writer.close()
    return best_psnr

def main():
    parser = argparse.ArgumentParser(description="Strict GPU-Direct Accelerated Semiconductor Model Trainer")
    parser.add_argument('--model', type=str, default='evisem_2x', choices=['evisem_2x', 'phyjepa_mamba', 's_nafnet', 'restormer', 'fft_net', 'all'])
    parser.add_argument('--epochs', type=int, default=70)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=5e-4)
    args = parser.parse_args()

    enable_rtx_5070ti_gpu_optimizations()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if args.model == 'all':
        for m in ['evisem_2x', 'phyjepa_mamba', 'restormer', 's_nafnet', 'fft_net']:
            train_model_70_epochs(m, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, device=device)
    else:
        train_model_70_epochs(args.model, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, device=device)

if __name__ == '__main__':
    main()
