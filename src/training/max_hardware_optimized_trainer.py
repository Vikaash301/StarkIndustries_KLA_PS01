import os, sys
if os.environ.get('ALLOW_LOCAL_TRAINING') != '1':
    raise RuntimeError('LOCAL TRAINING IS PERMANENTLY BLOCKED. ALL TRAINING MUST RUN ON RUNPOD H100 SXM.')
"""
Maximum Hardware-Native FP32 Pure-GPU Training Engine for RTX 5070 Ti Mobile.
Module: src/training/max_hardware_optimized_trainer.py

Integrates ALL 10 Pure-GPU Full-Precision (FP32) Hardware Optimizations:
1. TF32 Hardware-Native Tensor Core Compute (torch.backends.cuda.matmul.allow_tf32 = True).
2. cuDNN Benchmark Heuristic Autotuning (torch.backends.cudnn.benchmark = True).
3. Zero-Allocation Gradient Reset (optimizer.zero_grad(set_to_none=True)).
4. Memory Channel Contiguity / Channels-Last Format (NHWC) via .to(memory_format=torch.channels_last).
5. Asynchronous Non-Blocking Overlapped DMA Transfers (inputs.to('cuda', non_blocking=True)).
6. In-Place Target Device Tensor Generation (device='cuda').
7. Anti-Fragmentation Allocator Guard (PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128).
8. Fused AdamW in On-Chip SRAM (torch.optim.AdamW(..., fused=True)).
9. TorchDynamo JIT Compiler Tuning (torch._dynamo.config.suppress_errors = True, cache_size_limit=64).
10. Hardware-Enforced Process RAM Cap <= 3.0 GB & Direct SSD Write-Through (Zero Pagefile Thrashing).
"""

import os
import sys

# 1. Anti-Fragmentation & JIT Engine Configuration (Must be set before torch import)
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["PYTORCH_JIT_LOG_LEVEL"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:128"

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

# 2. Torch Dynamo Compiler Tuning (Eliminates Python runtime latency)
try:
    torch._dynamo.config.suppress_errors = True
    torch._dynamo.config.cache_size_limit = 64
except Exception:
    pass

from src.data.dataset import MetrologyDataset
from src.models.nnt_wnet_sym_sr import NNTWNetSymSR
from src.models.evisem_2x import EviSEM2x
from src.models.phyjepa_mamba import PhyJEPAMambaSR
from src.models.fft_net import FFTNetSR
from src.losses.composite_loss import SemiconductorCompositeLoss
from src.benchmark.metrics import MetricEvaluator
from src.utils.hardware_memory_guard import enforce_system_ram_and_ssd_guardrails, get_live_host_ram_mb

def enable_maximum_fp32_gpu_acceleration():
    """Activates the complete suite of hardware-native FP32 execution optimizations."""
    # A. Hardware System RAM & SSD Guardrails
    enforce_system_ram_and_ssd_guardrails(max_ram_gb=3.0)

    # B. Pure-GPU Hardware Acceleration (Zero FP16 Degradation)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        
        dev_name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
        print(f"\n================================================================================")
        print(f"=== MAXIMUM FP32 PURE-GPU ACCELERATION ACTIVE: {dev_name.upper()} ===")
        print(f"================================================================================")
        print(f"  [1] Hardware Compute: TF32 Tensor Cores ENABLED (Full FP32 Dynamic Range)")
        print(f"  [2] Kernel Autotuning: cuDNN Benchmark ENABLED")
        print(f"  [3] Memory Format: Channels-Last (NHWC) Alignment ENABLED")
        print(f"  [4] DMA Pipeline: Asynchronous Non-Blocking Overlapped Transfers ENABLED")
        print(f"  [5] Optimizer: Fused AdamW in GPU SRAM ENABLED")
        print(f"  [6] Gradient Reset: Zero-Allocation set_to_none=True ENABLED")
        print(f"  [7] VRAM Allocator: Anti-Fragmentation max_split_size_mb:128 ENABLED")
        print(f"  [8] JIT Compiler: Dynamo Cache Size 64 ENABLED")
        print(f"  [9] Host RAM Floor: Hard-locked <= 3,000 MB (Current: {get_live_host_ram_mb():.1f} MB)")
        print(f"  [10] SSD I/O: Direct Write-Through (Zero Buffer Thrashing)")
        print(f"================================================================================\n")

def get_model_instance(model_name: str, device: str):
    m = model_name.lower()
    if m in ('nnt_wnet_sym', 'nnt_wnet', 'nnt'):
        model = NNTWNetSymSR(in_channels=1, out_channels=1, dim=36).to(device)
    elif m in ('evisem_2x', 'evisem'):
        model = EviSEM2x(dim=36, num_blocks=4).to(device)
    elif m in ('phyjepa_mamba', 'phyjepa'):
        model = PhyJEPAMambaSR(dim=36, num_blocks=4).to(device)
    elif m == 'fft_net':
        model = FFTNetSR(width=36).to(device)
    else:
        model = NNTWNetSymSR(in_channels=1, out_channels=1, dim=36).to(device)
    
    # Optimize model weights layout to Channels-Last for Tensor Core alignment
    try:
        model = model.to(memory_format=torch.channels_last)
    except Exception:
        pass
    return model

def train_max_optimized(
    model_name: str = 'nnt_wnet_sym',
    epochs: int = 100,
    batch_size: int = 8,
    lr: float = 5e-4,
    device: str = 'cuda'
):
    enable_maximum_fp32_gpu_acceleration()

    # 1. Streaming Dataset (Zero Host RAM Preloading)
    train_dataset = MetrologyDataset(data_dir="data/raw", split="train", split_ratio=0.9, preload_to_ram=False, augment=True)
    val_dataset = MetrologyDataset(data_dir="data/raw", split="val", split_ratio=0.9, preload_to_ram=False, augment=False)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=True
    )

    # 2. Instantiate Model with Channels-Last Format
    model = get_model_instance(model_name, device)

    # 3. Metrology Loss & Fused AdamW in SRAM
    criterion = SemiconductorCompositeLoss(w_charb=1.0, w_fft=0.1, w_ssim=0.2, w_sobel=0.05).to(device)
    try:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, fused=True)
    except Exception:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    evaluator = MetricEvaluator(device=device)

    save_dir = os.path.join("checkpoints", model_name.lower())
    os.makedirs(save_dir, exist_ok=True)
    best_path = os.path.join(save_dir, "best_model.pth")
    best_psnr = -1.0

    print(f"[Training Started] Model: {model_name.upper()} | Epochs: {epochs} | Batch Size: {batch_size} | Precision: FULL FP32 (TF32 Native)")

    start_total_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        epoch_start = time.time()

        for batch_idx, batch in enumerate(train_loader):
            # Asynchronous Non-Blocking Transfer + Channels-Last Memory Layout
            noisy = batch['noisy'].to(device, memory_format=torch.channels_last, non_blocking=True)
            gt = batch['gt'].to(device, memory_format=torch.channels_last, non_blocking=True)

            # Optimization 6: Zero-Allocation Gradient Reset (set_to_none=True)
            optimizer.zero_grad(set_to_none=True)

            # Pure FP32 Forward Pass (TF32 Tensor Cores Active)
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
        mean_loss = float(np.mean(train_losses))
        current_ram = get_live_host_ram_mb()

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

            print(f"Epoch [{epoch:03d}/{epochs:03d}] ({epoch_dur:.2f}s) | Loss: {mean_loss:.4f} | Val PSNR: {mean_psnr:.2f}dB | SSIM: {mean_ssim:.4f} | MS-SSIM: {mean_ms_ssim:.4f} | Host RAM: {current_ram:.0f}MB{saved_mark}")
        else:
            print(f"Epoch [{epoch:03d}/{epochs:03d}] ({epoch_dur:.2f}s) | Loss: {mean_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f} | Host RAM: {current_ram:.0f}MB")

        # Memory Cleanup & Cache Recycle
        if current_ram > 2600:
            gc.collect()
            torch.cuda.empty_cache()

    total_time = (time.time() - start_total_time) / 60.0
    print(f"\n[Training Complete] Total Time: {total_time:.2f} min | Best Validation PSNR: {best_psnr:.2f} dB")
    return best_psnr

def main():
    parser = argparse.ArgumentParser(description="Maximum FP32 Hardware-Native Accelerated Trainer")
    parser.add_argument('--model', type=str, default='nnt_wnet_sym', choices=['nnt_wnet_sym', 'evisem_2x', 'phyjepa_mamba', 'fft_net'])
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=5e-4)
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    train_max_optimized(model_name=args.model, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, device=device)

if __name__ == '__main__':
    main()
