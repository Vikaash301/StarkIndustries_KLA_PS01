"""Stage-2 fine-tune: continue a V1-trained checkpoint with an added JEPA structural loss.

Usage:
    python -m src.training.v1_jepa_finetune --model restormer \
        --init checkpoints/restormer_jepa_ft/init.pt \
        --output checkpoints/restormer_jepa_ft --time-budget-min 15

Honest note: src/models/jepa_metrology.py's "I-JEPA" loss uses a randomly
initialized, never-pretrained frozen CNN as the target encoder. Real I-JEPA
pretrains (or EMA-updates) that encoder via self-supervised learning; without
that this is not the paper's method, it's a random-feature structural
regularizer. Included here as exactly that, at a low weight, as an ablation
on top of the already-validated v1_core_loss -- not a replacement for it.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from src.data.dataset import get_dataloaders
from src.losses.v1_core_loss import v1_core_loss
from src.models.jepa_metrology import JEPAMetrologyLoss
from src.training.v1_train_driver import MODEL_REGISTRY, build_model, evaluate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--init", required=True, type=Path, help="checkpoint to continue from")
    parser.add_argument("--data-dir", default="/workspace/ha2")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--jepa-weight", type=float, default=0.05)
    parser.add_argument("--time-budget-min", type=float, default=15.0)
    parser.add_argument("--max-epochs", type=int, default=50)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = build_model(args.model).to(device, memory_format=torch.channels_last)
    ckpt = torch.load(args.init, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    start_psnr = ckpt.get("val_psnr", -1.0)
    print(f"[{args.model}] loaded init checkpoint, val_psnr={start_psnr:.4f}", flush=True)

    jepa_loss_fn = JEPAMetrologyLoss(embed_dim=64).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    train_loader, val_loader, _ = get_dataloaders(
        data_dir=args.data_dir, batch_size=args.batch_size, num_workers=4, pin_memory=True,
    )

    history_path = args.output / "history.jsonl"
    best_psnr = start_psnr
    best_epoch = -1
    start = time.time()
    deadline = start + args.time_budget_min * 60

    with open(history_path, "w") as hist_f:
        for epoch in range(args.max_epochs):
            if time.time() >= deadline:
                print(f"[{args.model}] jepa-ft time budget reached before epoch {epoch}", flush=True)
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
                    core_loss, parts = v1_core_loss(pred.float(), gt.float(), noisy.float())
                jepa_term = jepa_loss_fn(pred.float(), gt.float())
                loss = core_loss + args.jepa_weight * jepa_term

                if not torch.isfinite(loss):
                    optimizer.zero_grad(set_to_none=True)
                    continue

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                epoch_loss += loss.item()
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
            print(f"[{args.model}-jepa-ft] epoch={epoch} train_loss={record['train_loss']:.4f} val_psnr={val_psnr:.4f}", flush=True)

            if val_psnr > best_psnr:
                best_psnr = val_psnr
                best_epoch = epoch
                torch.save({"model_state": model.state_dict(), "epoch": epoch, "val_psnr": val_psnr}, args.output / "best.pt")

    print(f"[{args.model}-jepa-ft] DONE start_psnr={start_psnr:.4f} best_epoch={best_epoch} best_val_psnr={best_psnr:.4f}", flush=True)


if __name__ == "__main__":
    main()
