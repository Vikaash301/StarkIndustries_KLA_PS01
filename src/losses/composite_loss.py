import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_msssim import ssim, ms_ssim

class CharbonnierLoss(nn.Module):
    """Charbonnier Loss (differentiable L1 approximation)."""
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps2 = eps ** 2

    def forward(self, pred, target):
        diff = pred - target
        loss = torch.mean(torch.sqrt(diff * diff + self.eps2))
        return loss


class FocalFrequencyLoss(nn.Module):
    """
    Focal Frequency Loss: Computes frequency distance in 2D FFT domain
    with dynamic spectrum weighting to force recovery of high-frequency semiconductor edges.
    """
    def __init__(self, alpha=1.0, eps=1e-6, max_weight=10.0):
        super().__init__()
        self.alpha = alpha
        self.eps = eps
        self.max_weight = max_weight

    def forward(self, pred, target):
        # 2D Real FFT in float32 for numerical stability
        pred_f = pred.float()
        target_f = target.float()
        pred_fft = torch.fft.rfft2(pred_f, norm='ortho')
        target_fft = torch.fft.rfft2(target_f, norm='ortho')

        pred_mag = torch.abs(pred_fft)
        target_mag = torch.abs(target_fft)

        diff = torch.abs(pred_fft - target_fft)
        # Dynamically scaled and bounded focal frequency weighting
        weight = torch.clamp((diff / (target_mag + self.eps)), 0.0, self.max_weight) ** self.alpha
        loss = torch.mean(weight * (diff ** 2))
        return loss


class SobelGradientLoss(nn.Module):
    """Sobel edge loss for crisp semiconductor feature preservation."""
    def __init__(self):
        super().__init__()
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

    def forward(self, pred, target):
        gx_pred = F.conv2d(pred, self.sobel_x, padding=1)
        gy_pred = F.conv2d(pred, self.sobel_y, padding=1)
        gx_tgt = F.conv2d(target, self.sobel_x, padding=1)
        gy_tgt = F.conv2d(target, self.sobel_y, padding=1)
        
        loss_x = F.l1_loss(gx_pred, gx_tgt)
        loss_y = F.l1_loss(gy_pred, gy_tgt)
        return loss_x + loss_y


class SemiconductorCompositeLoss(nn.Module):
    """
    Composite Metrology Loss:
    L = L_Charbonnier + 0.1 * L_FFT + 0.2 * L_SSIM + 0.05 * L_Sobel
    """
    def __init__(self, w_charb=1.0, w_fft=0.1, w_ssim=0.2, w_sobel=0.05):
        super().__init__()
        self.w_charb = w_charb
        self.w_fft = w_fft
        self.w_ssim = w_ssim
        self.w_sobel = w_sobel
        
        self.charb = CharbonnierLoss()
        self.fft_loss = FocalFrequencyLoss()
        self.sobel = SobelGradientLoss()

    def forward(self, pred, target):
        # Numerical stability: sanitize inputs
        pred = torch.nan_to_num(pred, nan=0.0, posinf=1.0, neginf=0.0)
        target = torch.nan_to_num(target, nan=0.0, posinf=1.0, neginf=0.0)

        loss_charb = self.charb(pred, target)
        loss_fft = self.fft_loss(pred, target)
        
        # SSIM requires [0, 1] bounded inputs
        p_clamped = torch.clamp(pred, 0.0, 1.0)
        t_clamped = torch.clamp(target, 0.0, 1.0)
        loss_ssim = 1.0 - ssim(p_clamped, t_clamped, data_range=1.0, size_average=True)
        loss_ssim = torch.nan_to_num(loss_ssim, nan=0.0)
        
        loss_sobel = self.sobel(pred, target)

        total_loss = (
            self.w_charb * loss_charb +
            self.w_fft * loss_fft +
            self.w_ssim * loss_ssim +
            self.w_sobel * loss_sobel
        )
        total_loss = torch.nan_to_num(total_loss, nan=0.1)
        
        return total_loss, {
            'loss_charb': float(loss_charb.item()) if not torch.isnan(loss_charb) else 0.0,
            'loss_fft': float(loss_fft.item()) if not torch.isnan(loss_fft) else 0.0,
            'loss_ssim': float(loss_ssim.item()) if not torch.isnan(loss_ssim) else 0.0,
            'loss_sobel': float(loss_sobel.item()) if not torch.isnan(loss_sobel) else 0.0,
            'total_loss': float(total_loss.item()) if not torch.isnan(total_loss) else 0.1
        }
