# KLA Semiconductor Image Restoration — Restormer-SEM

Grayscale 2x restoration (denoise + deblur + super-resolution) for the KLA semiconductor SEM inspection challenge: 128x128 degraded input (multiplicative speckle, Gaussian noise, blur, 2x decimation) -> 256x256 restored output.

## Model

`RestormerSEM` (`src/models/restormer.py`) — a Restormer-style transformer restoration network (Multi-Dconv Headed Transposed Attention + Gated-Dconv Feed-Forward Network), 5.4M parameters.

Trained on an NVIDIA RTX PRO 6000 Blackwell (96GB) with the loss:

```
L = L_Charbonnier + 0.15 * L_multiscale_gradient + 0.10 * L_measurement_consistency
```

(`src/losses/v1_core_loss.py`) — reconstruction fidelity, 3-scale gradient/edge preservation, and a physics-consistency term that re-degrades the prediction (2x avg-pool) and compares it to the actual noisy input.

Data augmentation: D4 dihedral (flips + 90-degree rotations) on paired NoisyLR/GT tensors (`src/data/dataset.py`), preserving physical geometry rather than using natural-image augmentations that would distort the measurement.

## Quick start

```bash
pip install -r requirements.txt
python deliverables/infer.py --input-dir path/to/NoisyLR --output-dir restored_outputs
```

Input files must be top-level 2D float32 `.npy` arrays sized 128x128. Outputs are float32 arrays at 2x spatial resolution (256x256), saved under the same basename.

## Reproduce training

Data layout must be `data/train/train/GT`, `data/train/train/NoisyLR` (3200 paired training images) and `data/test/NoisyLR` (400 official test images, no ground truth).

```bash
python -m src.training.v1_train_driver --model restormer --data-dir data --batch-size 12 --time-budget-min 40
```

Trains up to 100 epochs (or until the time budget expires), saves the best-by-validation-PSNR checkpoint to `checkpoints/restormer/best.pt` and per-epoch metrics to `checkpoints/restormer/history.jsonl`. Validation is a fixed 90/10 seeded split of the 3200 training pairs (2880 train / 320 val).

To resume/continue training from an existing checkpoint, pass `--init-checkpoint checkpoints/restormer/best.pt`.

## Results

Best validation PSNR observed during training: see `checkpoints/restormer/history.jsonl` for the full per-epoch curve.

## Repository contents

| Path | Purpose |
|---|---|
| `deliverables/infer.py` | Standalone batch inference entry point |
| `src/training/v1_train_driver.py` | Training entry point |
| `src/models/restormer.py` | Model architecture |
| `src/losses/v1_core_loss.py` | Loss function |
| `src/data/dataset.py` | Dataset loader and D4 augmentation |
| `checkpoints/restormer/best.pt` | Trained weights |
| `restored_outputs/` | Restored official test set predictions |

## Evidence boundaries

Validation metrics use a held-out 10% split of the released training pairs (IID, not cross-source out-of-distribution). Hardware timing was not separately benchmarked for latency; the training run itself completed epochs in the range of seconds to a few minutes each depending on GPU contention during development. No defect-recall or false-positive-rate claims are made: no defect masks or physical pixel calibration were supplied with this dataset, so those quantities cannot be computed.
