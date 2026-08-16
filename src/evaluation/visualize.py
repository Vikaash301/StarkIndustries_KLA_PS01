import os
import numpy as np
import torch
import cv2

def create_comparison_grid(noisy_lr, restored, gt, save_path, title=None):
    """
    Ultra-fast, zero-overhead 4-panel visual comparison generator using OpenCV:
    [Degraded Input (2x) | Restored Model Output | Residual Error Heatmap (Inferno) | Ground Truth]
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Convert tensors to uint8 numpy (H, W) in [0, 255]
    if isinstance(noisy_lr, torch.Tensor):
        noisy_lr = noisy_lr.detach().cpu().squeeze().numpy()
    if isinstance(restored, torch.Tensor):
        restored = restored.detach().cpu().squeeze().numpy()
    if isinstance(gt, torch.Tensor):
        gt = gt.detach().cpu().squeeze().numpy()

    # Clip to [0, 1]
    noisy_lr = np.clip(noisy_lr, 0.0, 1.0)
    restored = np.clip(restored, 0.0, 1.0)
    gt = np.clip(gt, 0.0, 1.0)

    h_gt, w_gt = gt.shape
    # Bicubic upsample noisy input to match GT resolution
    noisy_up = cv2.resize(noisy_lr, (w_gt, h_gt), interpolation=cv2.INTER_CUBIC)

    # Absolute error residual
    residual = np.abs(restored - gt)
    residual_norm = np.clip(residual / 0.3, 0.0, 1.0) # Scale residual up to 0.3 MAE
    residual_uint8 = (residual_norm * 255.0).astype(np.uint8)
    residual_color = cv2.applyColorMap(residual_uint8, cv2.COLORMAP_INFERNO)

    # Convert grayscale images to 3-channel BGR
    noisy_bgr = cv2.cvtColor((noisy_up * 255.0).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    restored_bgr = cv2.cvtColor((restored * 255.0).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    gt_bgr = cv2.cvtColor((gt * 255.0).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    # Add text labels on panels
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(noisy_bgr, "Degraded LR (2x up)", (10, 25), font, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(restored_bgr, "Restored SEM", (10, 25), font, 0.55, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(gt_bgr, "Ground Truth", (10, 25), font, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(residual_color, f"Error (|Pred-GT|) MAE:{residual.mean():.4f}", (10, 25), font, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

    # Concatenate horizontally: [Degraded | Restored | GT | Residual Heatmap]
    combined = np.hstack([noisy_bgr, restored_bgr, gt_bgr, residual_color])

    # Add clean top banner if title is provided
    if title:
        banner_h = 36
        banner = np.zeros((banner_h, combined.shape[1], 3), dtype=np.uint8)
        banner[:] = (35, 30, 25) # Dark slate background
        cv2.putText(banner, str(title), (15, 25), font, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        combined = np.vstack([banner, combined])

    # Save to disk
    cv2.imwrite(save_path, combined)

