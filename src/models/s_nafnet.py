import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleGate(nn.Module):
    """SimpleGate splits channels into two halves and computes elementwise product: X1 * X2"""
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2

class NAFBlock(nn.Module):
    """
    Nonlinear Activation Free Block:
    - LayerNorm -> 1x1 Conv -> 3x3 Depthwise Conv -> SimpleGate -> Simplified Channel Attention -> 1x1 Conv -> Residual
    - LayerNorm -> 1x1 Conv -> SimpleGate -> 1x1 Conv -> Residual
    """
    def __init__(self, c, DW_Expand=2, FFN_Expand=2, drop_out_rate=0.):
        super().__init__()
        dw_channel = c * DW_Expand
        self.conv1 = nn.Conv2d(c, dw_channel, 1, 1, 0, bias=True)
        self.conv2 = nn.Conv2d(dw_channel, dw_channel, 3, 1, 1, groups=dw_channel, bias=True)
        self.conv3 = nn.Conv2d(dw_channel // 2, c, 1, 1, 0, bias=True)
        
        # Simplified Channel Attention (SCA)
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_channel // 2, dw_channel // 2, 1, 1, 0, bias=True),
        )

        # SimpleGate
        self.sg = SimpleGate()

        ffn_channel = FFN_Expand * c
        self.conv4 = nn.Conv2d(c, ffn_channel, 1, 1, 0, bias=True)
        self.conv5 = nn.Conv2d(ffn_channel // 2, c, 1, 1, 0, bias=True)

        self.norm1 = nn.GroupNorm(1, c) # GroupNorm(1, c) == LayerNorm over (C, H, W)
        self.norm2 = nn.GroupNorm(1, c)

        self.dropout1 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()
        self.dropout2 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()

        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

    def forward(self, inp):
        x = inp

        x = self.norm1(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)
        x = self.dropout1(x)
        y = inp + x * self.beta

        x = self.norm2(y)
        x = self.conv4(x)
        x = self.sg(x)
        x = self.conv5(x)
        x = self.dropout2(x)
        return y + x * self.gamma


class SNAFNetSR(nn.Module):
    """
    Semiconductor NAFNet for Joint Denoising and 2x Super-Resolution.
    Input: (B, 1, 128, 128) [Grayscale Noisy LR]
    Output: (B, 1, 256, 256) [Grayscale Restored HR]
    """
    def __init__(self, in_channels=1, out_channels=1, width=36, enc_blk_nums=[2, 2, 4, 6], dec_blk_nums=[2, 2, 2, 2]):
        super().__init__()
        self.intro = nn.Conv2d(in_channels, width, 3, 1, 1, bias=True)
        
        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.middle_blks = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.ups = nn.ModuleList()

        chan = width
        # Encoder
        for num in enc_blk_nums:
            self.encoders.append(
                nn.Sequential(*[NAFBlock(chan) for _ in range(num)])
            )
            self.downs.append(
                nn.Conv2d(chan, chan * 2, 2, 2)
            )
            chan = chan * 2

        # Middle
        self.middle_blks = nn.Sequential(
            *[NAFBlock(chan) for _ in range(enc_blk_nums[-1])]
        )

        # Decoder
        for num in dec_blk_nums:
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(chan, chan * 2, 1, bias=False),
                    nn.PixelShuffle(2)
                )
            )
            chan = chan // 2
            self.decoders.append(
                nn.Sequential(*[NAFBlock(chan) for _ in range(num)])
            )

        self.body_tail = nn.Conv2d(width, width, 3, 1, 1, bias=True)
        
        # 2x Super-Resolution Upsampling Head
        self.sr_head = nn.Sequential(
            nn.Conv2d(width, width * 4, 3, 1, 1, bias=True),
            nn.PixelShuffle(2),
            NAFBlock(width),
            nn.Conv2d(width, out_channels, 3, 1, 1, bias=True)
        )
        
        # Global Bicubic Residual Skip for fast gradient flow
        self.bicubic_skip = nn.Upsample(scale_factor=2, mode='bicubic', align_corners=False)

    def forward(self, inp):
        # Initial projection
        x = self.intro(inp)
        
        skips = []
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            skips.append(x)
            x = down(x)

        x = self.middle_blks(x)

        for decoder, up, skip in zip(self.decoders, self.ups, reversed(skips)):
            x = up(x)
            x = x + skip
            x = decoder(x)

        x = self.body_tail(x)
        out = self.sr_head(x)
        
        # Residual connection over bicubic upsampled base
        base = self.bicubic_skip(inp)
        res = torch.nan_to_num(out + base, nan=0.0)
        return torch.clamp(res, 0.0, 1.0)
