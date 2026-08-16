import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class FourierUnit(nn.Module):
    """
    2D Fast Fourier Transform Neural Operator:
    Transforms spatial features to frequency domain, applies complex convs, and inverses back to spatial domain.
    Captures global periodic grating harmonics.
    Supports both native torch.fft and matrix DFT for universal ONNX export compatibility.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv_real = nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False)
        self.conv_imag = nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False)

    def forward(self, x):
        # torch.complex/fft have no bf16 kernels, so this whole unit runs in fp32.
        with torch.amp.autocast(x.device.type, enabled=False):
            return self._forward(x)

    def _forward(self, x):
        b, c, h, w = x.shape
        orig_dtype = x.dtype
        x_f = x.float()

        if torch.jit.is_tracing():
            # Real Matrix DFT formulation for 100% ONNX graph & runtime equivalence
            nh = torch.arange(h, device=x.device).float()
            kh = torch.arange(h, device=x.device).float()
            nw = torch.arange(w, device=x.device).float()
            kw = torch.arange(w // 2 + 1, device=x.device).float()

            Wh_r = torch.cos(-2.0 * math.pi * kh[:, None] * nh[None, :] / float(h)) / math.sqrt(float(h))
            Wh_i = torch.sin(-2.0 * math.pi * kh[:, None] * nh[None, :] / float(h)) / math.sqrt(float(h))
            Ww_r = torch.cos(-2.0 * math.pi * kw[:, None] * nw[None, :] / float(w)) / math.sqrt(float(w))
            Ww_i = torch.sin(-2.0 * math.pi * kw[:, None] * nw[None, :] / float(w)) / math.sqrt(float(w))

            xw_r = torch.matmul(x_f, Ww_r.t())
            xw_i = torch.matmul(x_f, Ww_i.t())
            real = torch.matmul(Wh_r, xw_r) - torch.matmul(Wh_i, xw_i)
            imag = torch.matmul(Wh_i, xw_r) + torch.matmul(Wh_r, xw_i)

            # Complex matrix multiply
            out_real = self.conv_real(real) - self.conv_imag(imag)
            out_imag = self.conv_imag(real) + self.conv_real(imag)
            out_real = torch.nan_to_num(out_real, nan=0.0)
            out_imag = torch.nan_to_num(out_imag, nan=0.0)

            # Inverse 2D real FFT
            yw_r = torch.matmul(Wh_r.t(), out_real) + torch.matmul(Wh_i.t(), out_imag)
            yw_i = -torch.matmul(Wh_i.t(), out_real) + torch.matmul(Wh_r.t(), out_imag)
            ww = torch.ones(w // 2 + 1, device=x.device)
            ww[1:w // 2] = 2.0
            Ww_inv_r = Ww_r * ww[:, None]
            Ww_inv_i = Ww_i * ww[:, None]
            out_spatial = (torch.matmul(yw_r, Ww_inv_r) + torch.matmul(yw_i, Ww_inv_i)).to(orig_dtype)
            return torch.nan_to_num(out_spatial, nan=0.0)
        else:
            ffted = torch.fft.rfft2(x_f, norm='ortho') # (B, C, H, W//2 + 1) complex
            real = ffted.real
            imag = ffted.imag

            # Complex matrix multiply
            out_real = self.conv_real(real) - self.conv_imag(imag)
            out_imag = self.conv_imag(real) + self.conv_real(imag)
            out_real = torch.nan_to_num(out_real, nan=0.0)
            out_imag = torch.nan_to_num(out_imag, nan=0.0)

            out_complex = torch.complex(out_real, out_imag)
            # Inverse 2D real FFT
            out_spatial = torch.fft.irfft2(out_complex, s=(h, w), norm='ortho').to(orig_dtype)
            return torch.nan_to_num(out_spatial, nan=0.0)


class FourierBlock(nn.Module):
    """Hybrid Spatial-Frequency Residual Block."""
    def __init__(self, channels):
        super().__init__()
        self.norm1 = nn.GroupNorm(1, channels)
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1, groups=channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1)
        )
        self.fourier_unit = FourierUnit(channels, channels)
        self.fuse = nn.Conv2d(channels * 2, channels, 1)
        self.norm2 = nn.GroupNorm(1, channels)
        self.ffn = nn.Sequential(
            nn.Conv2d(channels, channels * 2, 1),
            nn.GELU(),
            nn.Conv2d(channels * 2, channels, 1)
        )

    def forward(self, x):
        normed = self.norm1(x)
        spatial = self.spatial_conv(normed)
        freq = self.fourier_unit(normed)
        fused = self.fuse(torch.cat([spatial, freq], dim=1))
        y = x + fused
        return y + self.ffn(self.norm2(y))


class FFTNetSR(nn.Module):
    """
    Focal Frequency Domain Super-Resolution Network for Semiconductor Images.
    """
    def __init__(self, in_channels=1, out_channels=1, width=36, num_blocks=6):
        super().__init__()
        self.intro = nn.Conv2d(in_channels, width, 3, 1, 1)
        
        self.blocks = nn.Sequential(
            *[FourierBlock(width) for _ in range(num_blocks)]
        )
        
        # 2x Super-Resolution Upsampling
        self.sr_head = nn.Sequential(
            nn.Conv2d(width, width * 4, 3, 1, 1),
            nn.PixelShuffle(2),
            FourierBlock(width),
            nn.Conv2d(width, out_channels, 3, 1, 1)
        )
        self.bicubic_skip = nn.Upsample(scale_factor=2, mode='bicubic', align_corners=False)

    def forward(self, inp):
        x = self.intro(inp)
        x = self.blocks(x)
        out = self.sr_head(x)
        base = self.bicubic_skip(inp)
        res = torch.nan_to_num(out + base, nan=0.0)
        # Clamping during training zeroes the gradient wherever the residual
        # overshoots [0,1], which stalls learning early on.
        return res if self.training else torch.clamp(res, 0.0, 1.0)
