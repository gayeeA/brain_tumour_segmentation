"""Preprocessing shared by training, evaluation and the application."""
import numpy as np
import torch
import torch.nn.functional as F

INPUT_SIZE = 160          # default input resolution; newer checkpoints store their own


def normalize_channels(x):
    """Per-image, per-channel z-score over non-zero pixels; background stays 0.

    x: array (C, ...) -> float32 array of the same shape.
    """
    x = np.asarray(x, dtype=np.float32)
    out = np.zeros_like(x)
    for c in range(x.shape[0]):
        mask = x[c] != 0
        if mask.any():
            v = x[c][mask]
            out[c][mask] = (v - v.mean()) / (v.std() + 1e-6)
    return out


def prepare_slice(img, size=INPUT_SIZE):
    """(3, H, W) raw slice [T1 pre-contrast, FLAIR, T1 post-contrast] -> (3, size, size) tensor."""
    x = torch.from_numpy(normalize_channels(img))[None]
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)[0]
