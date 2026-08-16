"""Standalone inference for the KLA semiconductor restoration submission.

Usage:
    python deliverables/infer.py --input-dir path/to/NoisyLR --output-dir restored_outputs

Loads checkpoints/restormer/best.pt (RestormerSEM) and restores each
128x128 or 256x256 grayscale float32 .npy input to 2x spatial resolution.
No training-time dependencies required beyond torch and numpy.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.restormer import RestormerSEM


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", default=Path("checkpoints/restormer/best.pt"), type=Path)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = RestormerSEM().to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded checkpoint (val_psnr={ckpt.get('val_psnr', float('nan')):.4f}) on {device}")

    input_files = sorted(args.input_dir.glob("*.npy"))
    assert len(input_files) > 0, f"No .npy files found in {args.input_dir}"

    latencies_ms = []
    with torch.no_grad():
        for path in input_files:
            arr = np.load(path).astype(np.float32)
            assert arr.ndim == 2, f"Expected 2D array, got shape {arr.shape} for {path.name}"
            x = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            pred = model(x)
            if device == "cuda":
                torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            pred = torch.clamp(pred, 0.0, 1.0)
            pred_np = pred.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)
            np.save(args.output_dir / path.name, pred_np)

    lat = np.array(latencies_ms[1:])  # drop first call (cudnn warmup)
    print(f"Saved {len(input_files)} restored outputs to {args.output_dir}")
    print(f"Per-image latency (ms), excluding warmup: median={np.median(lat):.2f} p95={np.percentile(lat, 95):.2f} mean={lat.mean():.2f}")


if __name__ == "__main__":
    main()
