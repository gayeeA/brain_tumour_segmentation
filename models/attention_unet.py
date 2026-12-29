"""Attention U-Net: additive attention gates on every skip connection (Oktay et al., 2018)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .unet import UNet


class AttentionGate(nn.Module):
    """alpha = sigmoid(psi(relu(Wx*skip + Wg*gate))); returns skip * alpha."""

    def __init__(self, channels, inter=None):
        super().__init__()
        inter = inter or max(channels // 2, 1)
        self.w_x = nn.Sequential(nn.Conv2d(channels, inter, 1, bias=False), nn.BatchNorm2d(inter))
        self.w_g = nn.Sequential(nn.Conv2d(channels, inter, 1, bias=False), nn.BatchNorm2d(inter))
        self.psi = nn.Conv2d(inter, 1, 1)
        self.last_alpha = None

    def forward(self, skip, gate):
        alpha = torch.sigmoid(self.psi(F.relu(self.w_x(skip) + self.w_g(gate))))
        self.last_alpha = alpha.detach()
        return skip * alpha


class AttentionUNet(UNet):
    def __init__(self, in_channels=3, out_channels=1, width=24):
        super().__init__(in_channels, out_channels, width)
        self.gates = nn.ModuleList([AttentionGate(width * 2 ** i) for i in range(4)])

    def skip_connection(self, level, skip, gate):
        return self.gates[level](skip, gate)
