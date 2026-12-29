"""Display helpers."""
import numpy as np

COLORS = {"Whole tumour": (0, 168, 150), "Oedema": (0, 168, 150), "Necrotic / non-enhancing": (230, 57, 70),
          "Enhancing tumour": (255, 190, 11)}


def to_gray8(img):
    """Robust window (1-99th percentile of non-zero pixels) to uint8."""
    img = np.asarray(img, np.float32)
    v = img[img != 0]
    if v.size == 0:
        return np.zeros(img.shape, np.uint8)
    lo, hi = np.percentile(v, (1, 99))
    return (np.clip((img - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8)


def overlay(gray, layers, alpha=0.45):
    """gray: uint8 (H, W); layers: list of (mask, rgb) drawn in order."""
    rgb = np.repeat(gray[..., None], 3, axis=2).astype(np.float32)
    for mask, color in layers:
        m = np.asarray(mask, bool)
        rgb[m] = (1 - alpha) * rgb[m] + alpha * np.array(color, np.float32)
    return rgb.astype(np.uint8)


def plane(volume, axis_name, index):
    """Slice an LPS volume (X, Y, Z) for radiological display."""
    if axis_name == "Axial":
        return volume[:, :, index].T
    if axis_name == "Coronal":
        return volume[:, index, :].T[::-1]
    return volume[index, :, :].T[::-1]


def label_layers(label_slice):
    return [(label_slice == 2, COLORS["Oedema"]), (label_slice == 1, COLORS["Necrotic / non-enhancing"]),
            (label_slice == 4, COLORS["Enhancing tumour"])]
