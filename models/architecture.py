"""Model factory and checkpoint loading."""
import os

import torch

from .attention_unet import AttentionUNet
from .pretrained_encoder import PRETRAINED_MODELS, PretrainedUNet
from .res_attention_unet import ResAttentionUNet
from .segresnet import SegResNet
from .unet import UNet
from utils.preprocessing import INPUT_SIZE

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
SLICE_MODELS = {"unet": UNet, "attention_unet": AttentionUNet, "res_attention_unet": ResAttentionUNet}


def build_slice_model(name, width=24):
    return SLICE_MODELS[name](in_channels=3, out_channels=1, width=width)


def load_slice_model(name, path=None):
    """Load a 2D model trained in this project: original (160 px) or with a pretrained encoder (256 px)."""
    path = path or os.path.join(MODEL_DIR, f"{name}.pth")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Model weights not found: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("encoder") == "resnet34":
        model = PretrainedUNet(**PRETRAINED_MODELS[ckpt["model_name"]])
    else:
        model = build_slice_model(ckpt["model_name"], ckpt["width"])
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.input_size = ckpt.get("size", INPUT_SIZE)
    return model.eval(), ckpt


def volume_model_path(folder=MODEL_DIR):
    """The model fine-tuned by training/finetune_3d.py if it is installed, otherwise the pretrained one."""
    tuned = os.path.join(folder, "finetuned_segresnet_brats.pt")
    return tuned if os.path.isfile(tuned) else os.path.join(folder, "pretrained_segresnet_brats.pt")


def load_volume_model(path=None):
    """Load the 3D SegResNet: MONAI Model Zoo weights (BraTS 2018), or a checkpoint fine-tuned from them."""
    path = path or volume_model_path()
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Model weights not found: {path}")
    model = SegResNet()
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("model", state), strict=True)
    model.post = state.get("post")          # thresholds tuned on validation patients, if any
    model.epoch = state.get("epoch")        # 0 if best.pt kept pretrained weights, >0 if fine-tuned
    return model.eval()
