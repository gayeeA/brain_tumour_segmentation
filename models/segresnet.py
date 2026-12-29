"""3D SegResNet (Myronenko, 2018), layer-compatible with the MONAI implementation (Apache-2.0),
so that the MONAI Model Zoo BraTS weights load with strict=True without installing MONAI."""
import torch.nn as nn
import torch.nn.functional as F


class Conv(nn.Module):
    def __init__(self, c_in, c_out, k=3, stride=1, bias=False):
        super().__init__()
        self.conv = nn.Conv3d(c_in, c_out, k, stride, padding=k // 2, bias=bias)

    def forward(self, x):
        return self.conv(x)


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1, self.norm2 = nn.GroupNorm(8, c), nn.GroupNorm(8, c)
        self.conv1, self.conv2 = Conv(c, c), Conv(c, c)

    def forward(self, x):
        y = self.conv1(F.relu(self.norm1(x)))
        return x + self.conv2(F.relu(self.norm2(y)))


class Upsample(nn.Module):
    def forward(self, x):
        return F.interpolate(x, scale_factor=2, mode="trilinear", align_corners=False)


class SegResNet(nn.Module):
    """Inputs must have spatial sizes divisible by 8."""

    def __init__(self, in_channels=4, out_channels=3, f=16, blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1)):
        super().__init__()
        self.convInit = Conv(in_channels, f)
        self.down_layers = nn.ModuleList()
        for i, n in enumerate(blocks_down):
            c = f * 2 ** i
            pre = Conv(c // 2, c, stride=2) if i else nn.Identity()
            self.down_layers.append(nn.Sequential(pre, *[ResBlock(c) for _ in range(n)]))
        self.up_layers, self.up_samples = nn.ModuleList(), nn.ModuleList()
        for i, n in enumerate(blocks_up):
            c = f * 2 ** (len(blocks_up) - i)
            self.up_layers.append(nn.Sequential(*[ResBlock(c // 2) for _ in range(n)]))
            self.up_samples.append(nn.Sequential(Conv(c, c // 2, k=1), Upsample()))
        self.conv_final = nn.Sequential(nn.GroupNorm(8, f), nn.ReLU(), Conv(f, out_channels, k=1, bias=True))

    def forward(self, x):
        x = self.convInit(x)
        skips = []
        for down in self.down_layers:
            x = down(x)
            skips.append(x)
        skips.reverse()
        for i, (up, layer) in enumerate(zip(self.up_samples, self.up_layers)):
            x = layer(up(x) + skips[i + 1])
        return self.conv_final(x)
