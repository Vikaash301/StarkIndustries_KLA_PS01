import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
import time
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.data.dataset import SemiconductorDataset
from src.models.s_nafnet import SNAFNetSR
from src.models.restormer import RestormerSEM
from src.models.fft_net import FFTNetSR
from src.losses.composite_loss import SemiconductorCompositeLoss
from src.benchmark.metrics import MetricEvaluator
from src.evaluation.visualize import create_comparison_grid

def get_model(model_name):
    if model_name == 's_nafnet':
        return SNAFNetSR(width=36, enc_blk_nums=[2, 2, 4, 6], dec_blk_nums=[2, 2, 2, 2])
    elif model_name == 'restormer':
        return RestormerSEM(dim=36, num_blocks=[2, 2, 3, 3], num_heads=[1, 2, 4, 8])
    elif model_name == 'fft_net':
        return FFTNetSR(width=36, num_blocks=6)
    else:
        raise ValueError(f"Unknown model name: {model_name}")

def train_epoch(model, loader, criterion, optimizer, scaler, device, grad_accum_steps=2):
    model.train()
    total_loss = 0.0
    loss_breakdown = {}

    optimizer.zero_grad(set_to_none=True)

    for i, batch in enumerate(tqdm(loader, desc="Training", leave=False)):
        noisy = batch['noisy'].to(device, non_blocking=True)
        gt = batch['gt'].to(device, non_blocking=True)

        with torch.amp.autocast('cuda', enabled=(device == 'cuda')):
            pred = model(noisy)
            loss, bdown = criterion(pred, gt)
            loss_scaled = loss / grad_accum_steps

        scaler.scale(loss_scaled).backward()

        if (i + 1) % grad_accum_steps == 0 or (i + 1) == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item()
        for k, v in bdown.items():
            loss_breakdown[k] = loss_breakdown.get(k, 0.0) + v

    num_batches = len(loader)
    avg_loss = total_loss / num_batches
    avg_breakdown = {k: v / num_batches for k, v in loss_breakdown.items()}
    return avg_loss, avg_breakdown

def validate(model, loader, evaluator, device, save_visual_dir=None, epoch=0, writer=None, model_name=""):
    model.eval()
    if device == 'cuda':
        torch.cuda.empty_cache()

    psnrs = []
    ssims = []
    ms_ssims = []
    lpips_scores = []

    with torch.no_grad():
        for i, batch in enumerate(loader):
            noisy = batch['noisy'].to(device, non_blocking=True)
            gt = batch['gt'].to(device, non_blocking=True)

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
                
                if i == 0 and b < 3 and save_visual_dir is not None:
                    lp = evaluator.calculate_lpips(p, g)
                    lpips_scores.append(lp)
                    fname = f"{model_name}_epoch_{epoch:03d}_sample_{b}.png" if model_name else f"epoch_{epoch:03d}_sample_{b}.png"
                    vis_path = os.path.join(save_visual_dir, fname)
                    create_comparison_grid(
                        noisy[b], pred[b], gt[b], vis_path,
                        title=f"{model_name.upper()} Epoch {epoch} | Sample {b} | PSNR: {psnr_val:.2f}dB | SSIM: {ssim_val:.4f}"
                    )
                    if writer is not None:
                        trio = torch.cat([torch.nn.functional.interpolate(noisy[b:b+1], size=(256, 256), mode='bilinear'), pred[b:b+1], g], dim=3)
                        writer.add_image(f"Restoration_Trio/Sample_{b}", trio.squeeze(0).clamp(0, 1), epoch)

    mean_psnr = float(np.mean(psnrs))
    mean_ssim = float(np.mean(ssims))
    mean_ms_ssim = float(np.mean(ms_ssims))
    mean_lpips = float(np.mean(lpips_scores)) if lpips_scores else 0.0

    return {
        'val_psnr': mean_psnr,
        'val_ssim': mean_ssim,
        'val_ms_ssim': mean_ms_ssim,
        'val_lpips': mean_lpips
    }

def main():
    parser = argparse.ArgumentParser(description="Semiconductor Image Restoration Training")
    parser.add_argument('--model', type=str, default='s_nafnet', choices=['s_nafnet', 'restormer', 'fft_net'])
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--grad_accum', type=int, default=2)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--data_root', type=str, default='data/train/train')
    parser.add_argument('--output_dir', type=str, default='checkpoints')
    parser.add_argument('--visual_dir', type=str, default='results/visuals')
    parser.add_argument('--log_dir', type=str, default='runs')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"=== Starting Training for [{args.model.upper()}] on {device.upper()} (Batch={args.batch_size}, Accum={args.grad_accum}) ===")

    run_name = f"{args.model}_{int(time.time())}"
    writer = SummaryWriter(log_dir=os.path.join(args.log_dir, run_name))

    out_model_dir = os.path.join(args.output_dir, args.model)
    os.makedirs(out_model_dir, exist_ok=True)
    os.makedirs(args.visual_dir, exist_ok=True)

    # Datasets & Loaders
    train_dataset = SemiconductorDataset(data_root=args.data_root, split='train', val_ratio=0.1, augment=True, preload=True)
    val_dataset = SemiconductorDataset(data_root=args.data_root, split='val', val_ratio=0.1, augment=False, preload=True)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=(device=='cuda'))
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=(device=='cuda'))

    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    # Model & Optimization
    model = get_model(args.model).to(device)
    criterion = SemiconductorCompositeLoss().to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.99))
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler('cuda', enabled=(device == 'cuda'))
    evaluator = MetricEvaluator(device=device)

    # Latency Profiling
    profile_info = evaluator.profile_latency(model, input_shape=(1, 1, 128, 128), device=device)
    print(f"Model Parameters: {profile_info['params_m']:.2f}M | Avg Latency: {profile_info['latency_ms_avg']:.2f}ms | FPS: {profile_info['fps']:.1f}")

    best_psnr = 0.0
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, breakdown = train_epoch(model, train_loader, criterion, optimizer, scaler, device, grad_accum_steps=args.grad_accum)
        scheduler.step()

        val_metrics = validate(model, val_loader, evaluator, device, save_visual_dir=args.visual_dir, epoch=epoch, writer=writer, model_name=args.model)
        elapsed = time.time() - t0

        # TensorBoard scalar logging
        writer.add_scalar('Loss/total_train', train_loss, epoch)
        for k, v in breakdown.items():
            writer.add_scalar(f'Loss/{k}', v, epoch)
        writer.add_scalar('Metrics/val_psnr', val_metrics['val_psnr'], epoch)
        writer.add_scalar('Metrics/val_ssim', val_metrics['val_ssim'], epoch)
        writer.add_scalar('Metrics/val_ms_ssim', val_metrics['val_ms_ssim'], epoch)
        writer.add_scalar('LearningRate', optimizer.param_groups[0]['lr'], epoch)

        log_entry = {
            'epoch': epoch,
            'train_loss': train_loss,
            **breakdown,
            **val_metrics,
            'lr': optimizer.param_groups[0]['lr'],
            'time_s': elapsed
        }
        history.append(log_entry)

        print(f"Epoch [{epoch:02d}/{args.epochs:02d}] ({elapsed:.1f}s) | Loss: {train_loss:.4f} | Val PSNR: {val_metrics['val_psnr']:.2f}dB | Val SSIM: {val_metrics['val_ssim']:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")

        # Save latest and best checkpoint
        torch.save(model.state_dict(), os.path.join(out_model_dir, 'latest_model.pth'))
        if val_metrics['val_psnr'] > best_psnr:
            best_psnr = val_metrics['val_psnr']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_metrics': val_metrics,
                'args': vars(args)
            }, os.path.join(out_model_dir, 'best_model.pth'))
            print(f"  >>> New Best Model Saved with PSNR: {best_psnr:.2f}dB <<<")

        with open(os.path.join(out_model_dir, 'train_history.json'), 'w') as f:
            json.dump(history, f, indent=2)

    writer.close()
    print(f"=== Training Complete for [{args.model}]. Best Val PSNR: {best_psnr:.2f}dB ===")

if __name__ == '__main__':
    main()
