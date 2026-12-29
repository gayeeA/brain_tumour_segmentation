"""Conventional 2D U-Net (baseline)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """(3x3 conv -> BatchNorm -> ReLU) x 2"""

    def __init__(self, c_in, c_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    """Four-level encoder/decoder with concatenation skip connections.

    Input: (B, 3, H, W) with H and W divisible by 16. Output: (B, 1, H, W) logits.
    """
    block = DoubleConv

    def __init__(self, in_channels=3, out_channels=1, width=24):
        super().__init__()
        c = [width * 2 ** i for i in range(5)]
        self.enc = nn.ModuleList([self.block(in_channels if i == 0 else c[i - 1], c[i]) for i in range(5)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[i + 1], c[i], 2, stride=2) for i in range(4)])
        self.dec = nn.ModuleList([self.block(2 * c[i], c[i]) for i in range(4)])
        self.head = nn.Conv2d(width, out_channels, 1)

    def skip_connection(self, level, skip, gate):
        return skip

    def decode(self, x):
        skips = []
        for i, enc in enumerate(self.enc):
            x = enc(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        outputs = [None] * 4
        for i in range(3, -1, -1):
            g = self.up[i](x)
            x = self.dec[i](torch.cat([self.skip_connection(i, skips[i], g), g], dim=1))
            outputs[i] = x
        return outputs

    def forward(self, x):
        return self.head(self.decode(x)[0])
