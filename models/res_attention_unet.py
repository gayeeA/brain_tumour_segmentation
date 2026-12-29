"""Improved candidate: Attention U-Net + residual blocks + multi-scale deep supervision."""
import torch.nn as nn
import torch.nn.functional as F

from .attention_unet import AttentionUNet


class ResidualBlock(nn.Module):
    """Two 3x3 convolutions with an identity (or 1x1 projected) shortcut."""

    def __init__(self, c_in, c_out):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out))
        self.shortcut = nn.Identity() if c_in == c_out else nn.Sequential(
            nn.Conv2d(c_in, c_out, 1, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        return F.relu(self.body(x) + self.shortcut(x))


class ResAttentionUNet(AttentionUNet):
    """In training mode returns [full, 1/2, 1/4] logits; in eval mode only the full-resolution logits."""
    block = ResidualBlock

    def __init__(self, in_channels=3, out_channels=1, width=24):
        super().__init__(in_channels, out_channels, width)
        self.aux_heads = nn.ModuleList([nn.Conv2d(width * 2 ** i, out_channels, 1) for i in (1, 2)])

    def forward(self, x):
        d = self.decode(x)
        main = self.head(d[0])
        if not self.training:
            return main
        return [main] + [h(d[i]) for h, i in zip(self.aux_heads, (1, 2))]
