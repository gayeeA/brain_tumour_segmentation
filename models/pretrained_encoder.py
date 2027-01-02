"""U-Net, Attention U-Net and Residual Attention U-Net on an ImageNet-pretrained ResNet-34 encoder.

The encoder is layer-compatible with torchvision's resnet34 (BSD-3-Clause), so its ImageNet weights load with
strict=True, but torchvision is not needed to run the models. The decoders reuse this project's own blocks.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention_unet import AttentionGate
from .res_attention_unet import ResidualBlock
from .unet import DoubleConv

IMAGENET_URL = "https://download.pytorch.org/models/resnet34-b627a593.pth"


class BasicBlock(nn.Module):
    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.downsample = None if stride == 1 and c_in == c_out else nn.Sequential(
            nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        y = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
        return F.relu(y + (x if self.downsample is None else self.downsample(x)))


class ResNet34Encoder(nn.Module):
    """Returns features at 1/2, 1/4, 1/8, 1/16 and 1/32 resolution."""
    channels = (64, 64, 128, 256, 512)

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        c = 64
        for i, (width, blocks) in enumerate(((64, 3), (128, 4), (256, 6), (512, 3)), 1):
            layer = [BasicBlock(c if j == 0 else width, width, 2 if i > 1 and j == 0 else 1) for j in range(blocks)]
            setattr(self, f"layer{i}", nn.Sequential(*layer))
            c = width

    def forward(self, x):
        out = [F.relu(self.bn1(self.conv1(x)))]
        x = self.layer1(F.max_pool2d(out[0], 3, 2, 1))
        out.append(x)
        for layer in (self.layer2, self.layer3, self.layer4):
            x = layer(x)
            out.append(x)
        return out

    def load_imagenet(self):
        state = torch.hub.load_state_dict_from_url(IMAGENET_URL, map_location="cpu", check_hash=True)
        self.load_state_dict({k: v for k, v in state.items() if not k.startswith("fc.")}, strict=True)


class PretrainedUNet(nn.Module):
    """Input (B, 3, H, W), H and W divisible by 32. Output (B, 1, H, W) logits.

    attention: additive attention gate on every skip. residual: residual decoder blocks and deep supervision
    (in training mode the output is then [full, 1/2, 1/4] logits).
    """

    def __init__(self, attention=False, residual=False):
        super().__init__()
        c = ResNet34Encoder.channels
        block = ResidualBlock if residual else DoubleConv
        self.encoder = ResNet34Encoder()
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[i + 1], c[i], 2, stride=2) for i in range(4)])
        self.gates = nn.ModuleList([AttentionGate(c[i]) for i in range(4)]) if attention else None
        self.dec = nn.ModuleList([block(2 * c[i], c[i]) for i in range(4)])
        self.up_full = nn.ConvTranspose2d(c[0], 32, 2, stride=2)
        self.dec_full = block(32, 32)
        self.head = nn.Conv2d(32, 1, 1)
        self.aux_heads = nn.ModuleList([nn.Conv2d(c[i], 1, 1) for i in (0, 1)]) if residual else None

    def forward(self, x):
        skips = self.encoder(x)
        x, outputs = skips[4], [None] * 4
        for i in range(3, -1, -1):
            g = self.up[i](x)
            skip = self.gates[i](skips[i], g) if self.gates is not None else skips[i]
            x = outputs[i] = self.dec[i](torch.cat([skip, g], dim=1))
        main = self.head(self.dec_full(self.up_full(x)))
        if self.aux_heads is None or not self.training:
            return main
        return [main] + [h(o) for h, o in zip(self.aux_heads, outputs)]


PRETRAINED_MODELS = {"unet": {}, "attention_unet": {"attention": True},
                     "res_attention_unet": {"attention": True, "residual": True}}
