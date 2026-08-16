"""Generic V1 training driver shared by all 6 tournament architectures.

Usage (per architecture, launched by a dedicated agent on the shared pod):
    python -m src.training.v1_train_driver --model evisem_2x --time-budget-min 40

Trains one architecture with the shared V1 loss (src/losses/v1_core_loss.py) and
the existing physically-calibrated dataset/augmentation pipeline
(src/data/dataset.py, D4 dihedral flips/rotations + real degraded pairs).
Uses RTX Pro 6000 (Blackwell) friendly settings: TF32, bf16 autocast,
cudnn.benchmark, channels_last. Hard-stops at --time-budget-min and saves the
best-by-val-PSNR checkpoint under checkpoints/<model>/best.pt.
"""
from __future__ import annotations

import argparse
import importlib
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from src.data.dataset import get_dataloaders
from src.losses.v1_core_loss import v1_core_loss

MODEL_REGISTRY = {
    "evisem_2x": ("src.models.evisem_2x", "EviSEM2x"),
    "nnt_wnet_sym_sr": ("src.models.nnt_wnet_sym_sr", "NNTWNetSymSR"),
    "phyjepa_mamba": ("src.models.phyjepa_mamba", "PhyJEPAMambaSR"),
    "umdt_hybrid": ("src.models.umdt_hybrid", "UMDTSR"),
    "restormer": ("src.models.restormer", "RestormerSEM"),
    "fft_net": ("src.models.fft_net", "FFTNetSR"),
}


def build_model(name: str) -> nn.Module:
    module_path, cls_name = MODEL_REGISTRY[name]
    module = importlib.import_module(module_path)
    return getattr(module, cls_name)()


def psnr(pred: torch.Tensor, gt: torch.Tensor) -> float:
    pred = torch.clamp(pred, 0.0, 1.0)
    gt = torch.clamp(gt, 0.0, 1.0)
    mse = torch.mean((pred - gt) ** 2).item()
    if mse <= 1e-12:
        return 99.0
    return 10.0 * torch.log10(torch.tensor(1.0 / mse)).item()


@torch.no_grad()
def evaluate(model: nn.Module, loader, device: str) -> float:
    model.eval()
    total_psnr, n = 0.0, 0
    for batch in loader:
        noisy = batch["noisy"].to(device, non_blocking=True)
        gt = batch["gt"].to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            pred = model(noisy)
        total_psnr += psnr(pred.float(), gt.float()) * noisy.size(0)
        n += noisy.size(0)
    model.train()
    return total_psnr / max(n, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--data-dir", default="/workspace/ha2")
    parser.add_argument("--output", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--time-budget-min", type=float, default=40.0)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--init-checkpoint", type=Path, default=None, help="resume from an existing best.pt")
    args = parser.parse_args()

    output = Path(args.output or f"checkpoints/{args.model}")
    output.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = build_model(args.model).to(device, memory_format=torch.channels_last)
    best_psnr = -1.0
    if args.init_checkpoint is not None:
        ckpt = torch.load(args.init_checkpoint, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        best_psnr = ckpt.get("val_psnr", -1.0)
        print(f"[{args.model}] resumed from {args.init_checkpoint}, val_psnr={best_psnr:.4f}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    train_loader, val_loader, _ = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=4,
        pin_memory=True,
    )

    history_path = output / "history.jsonl"
    best_epoch = -1
    start = time.time()
    deadline = start + args.time_budget_min * 60

    with open(history_path, "w") as hist_f:
        for epoch in range(args.max_epochs):
            if time.time() >= deadline:
                print(f"[{args.model}] time budget reached before epoch {epoch}", flush=True)
                break
            model.train()
            epoch_loss = 0.0
            n_batches = 0
            for batch in train_loader:
                if time.time() >= deadline:
                    break
                noisy = batch["noisy"].to(device, non_blocking=True).to(memory_format=torch.channels_last)
                gt = batch["gt"].to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                    pred = model(noisy)
                    pred = torch.nan_to_num(pred, nan=0.0, posinf=1.0, neginf=0.0)
                    loss, parts = v1_core_loss(pred.float(), gt.float(), noisy.float())

                if not torch.isfinite(loss):
                    optimizer.zero_grad(set_to_none=True)
                    continue

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                epoch_loss += parts["total"]
                n_batches += 1

            val_psnr = evaluate(model, val_loader, device)
            record = {
                "epoch": epoch,
                "train_loss": epoch_loss / max(n_batches, 1),
                "val_psnr": val_psnr,
                "elapsed_sec": time.time() - start,
            }
            hist_f.write(json.dumps(record) + "\n")
            hist_f.flush()
            print(f"[{args.model}] epoch={epoch} train_loss={record['train_loss']:.4f} val_psnr={val_psnr:.4f}", flush=True)

            if val_psnr > best_psnr:
                best_psnr = val_psnr
                best_epoch = epoch
                torch.save({"model_state": model.state_dict(), "epoch": epoch, "val_psnr": val_psnr}, output / "best.pt")

    print(f"[{args.model}] DONE best_epoch={best_epoch} best_val_psnr={best_psnr:.4f}", flush=True)


if __name__ == "__main__":
    main()
