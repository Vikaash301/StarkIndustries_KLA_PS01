import torch
import torch.nn as nn
import torch.nn.functional as F

class MDTA(nn.Module):
    """
    Multi-Dconv Head Transposed Attention (MDTA) from Restormer.
    Computes cross-covariance attention across channels (O(C^2) complexity) rather than spatial pixels.
    Captures global repetitive semiconductor layout context.
    """
    def __init__(self, channels, num_heads=4, bias=False):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(channels * 3, channels * 3, kernel_size=3, stride=1, padding=1, groups=channels * 3, bias=bias)
        self.project_out = nn.Conv2d(channels, channels, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        q = q.view(b, self.num_heads, c // self.num_heads, h * w)
        k = k.view(b, self.num_heads, c // self.num_heads, h * w)
        v = v.view(b, self.num_heads, c // self.num_heads, h * w)

        q = F.normalize(q, dim=-1, eps=1e-6)
        k = F.normalize(k, dim=-1, eps=1e-6)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = torch.nan_to_num(attn, nan=0.0)
        attn = attn.softmax(dim=-1)

        out = (attn @ v)
        out = out.view(b, c, h, w)
        out = self.project_out(out)
        return torch.nan_to_num(out, nan=0.0)


class GDFN(nn.Module):
    """
    Gated-Dconv Feed-Forward Network (GDFN).
    Nonlinear gating + depthwise conv for local feature processing.
    """
    def __init__(self, channels, expansion_factor=2.66, bias=False):
        super().__init__()
        hidden_dim = int(channels * expansion_factor)
        self.project_in = nn.Conv2d(channels, hidden_dim * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(hidden_dim * 2, hidden_dim * 2, kernel_size=3, stride=1, padding=1, groups=hidden_dim * 2, bias=bias)
        self.project_out = nn.Conv2d(hidden_dim, channels, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x


class TransformerBlock(nn.Module):
    """Restormer Transformer Block: MDTA + GDFN with LayerNorm."""
    def __init__(self, dim, num_heads=4, ffn_expansion_factor=2.66, bias=False):
        super().__init__()
        self.norm1 = nn.GroupNorm(1, dim)
        self.attn = MDTA(dim, num_heads, bias)
        self.norm2 = nn.GroupNorm(1, dim)
        self.ffn = GDFN(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class RestormerSEM(nn.Module):
    """
    Restormer Architecture customized for Grayscale Semiconductor Inspection & 2x Super-Resolution.
    """
    def __init__(self, in_channels=1, out_channels=1, dim=36, num_blocks=[2, 2, 3, 3], num_heads=[1, 2, 4, 8]):
        super().__init__()
        self.embed = nn.Conv2d(in_channels, dim, 3, 1, 1)

        # Encoder Levels
        self.enc1 = nn.Sequential(*[TransformerBlock(dim, num_heads[0]) for _ in range(num_blocks[0])])
        self.down1 = nn.Conv2d(dim, dim * 2, 2, 2)

        self.enc2 = nn.Sequential(*[TransformerBlock(dim * 2, num_heads[1]) for _ in range(num_blocks[1])])
        self.down2 = nn.Conv2d(dim * 2, dim * 4, 2, 2)

        self.enc3 = nn.Sequential(*[TransformerBlock(dim * 4, num_heads[2]) for _ in range(num_blocks[2])])
        self.down3 = nn.Conv2d(dim * 4, dim * 8, 2, 2)

        # Bottleneck
        self.latent = nn.Sequential(*[TransformerBlock(dim * 8, num_heads[3]) for _ in range(num_blocks[3])])

        # Decoder Levels
        self.up3 = nn.Sequential(nn.Conv2d(dim * 8, dim * 16, 1, bias=False), nn.PixelShuffle(2))
        self.dec3 = nn.Sequential(*[TransformerBlock(dim * 4, num_heads[2]) for _ in range(num_blocks[2])])

        self.up2 = nn.Sequential(nn.Conv2d(dim * 4, dim * 8, 1, bias=False), nn.PixelShuffle(2))
        self.dec2 = nn.Sequential(*[TransformerBlock(dim * 2, num_heads[1]) for _ in range(num_blocks[1])])

        self.up1 = nn.Sequential(nn.Conv2d(dim * 2, dim * 4, 1, bias=False), nn.PixelShuffle(2))
        self.dec1 = nn.Sequential(*[TransformerBlock(dim, num_heads[0]) for _ in range(num_blocks[0])])

        # 2x Super-Resolution Upsampling Head
        self.sr_head = nn.Sequential(
            nn.Conv2d(dim, dim * 4, 3, 1, 1),
            nn.PixelShuffle(2),
            TransformerBlock(dim, num_heads[0]),
            nn.Conv2d(dim, out_channels, 3, 1, 1)
        )

        self.bicubic_skip = nn.Upsample(scale_factor=2, mode='bicubic', align_corners=False)

    def forward(self, inp):
        x = self.embed(inp)

        # Encoder
        x1 = self.enc1(x)
        x2 = self.enc2(self.down1(x1))
        x3 = self.enc3(self.down2(x2))

        # Latent
        latent = self.latent(self.down3(x3))

        # Decoder
        d3 = self.dec3(self.up3(latent) + x3)
        d2 = self.dec2(self.up2(d3) + x2)
        d1 = self.dec1(self.up1(d2) + x1)

        # 2x Super-Resolution Output
        out = self.sr_head(d1)
        base = self.bicubic_skip(inp)
        res = torch.nan_to_num(out + base, nan=0.0)
        return res if self.training else torch.clamp(res, 0.0, 1.0)
