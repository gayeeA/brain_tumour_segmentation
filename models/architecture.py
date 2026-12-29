"""Model factory and checkpoint loading."""
import os

import torch

from .attention_unet import AttentionUNet
from .res_attention_unet import ResAttentionUNet
from .segresnet import SegResNet
from .unet import UNet

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
SLICE_MODELS = {"unet": UNet, "attention_unet": AttentionUNet, "res_attention_unet": ResAttentionUNet}


def build_slice_model(name, width=24):
    return SLICE_MODELS[name](in_channels=3, out_channels=1, width=width)


def load_slice_model(name, path=None):
    """Load one of the three 2D models trained in this project."""
    path = path or os.path.join(MODEL_DIR, f"{name}.pth")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Model weights not found: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_slice_model(ckpt["model_name"], ckpt["width"])
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return model.eval(), ckpt


def load_volume_model(path=None):
    """Load the PRETRAINED 3D SegResNet (MONAI Model Zoo, BraTS 2018). Not trained in this project."""
    path = path or os.path.join(MODEL_DIR, "pretrained_segresnet_brats.pt")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Model weights not found: {path}")
    model = SegResNet()
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("model", state), strict=True)
    return model.eval()
