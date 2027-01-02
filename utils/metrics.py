"""Segmentation metrics for binary masks."""
import numpy as np
from scipy import ndimage


def overlap_metrics(pred, ref):
    """Dice, IoU, precision, recall. Empty prediction and empty reference count as perfect."""
    pred, ref = np.asarray(pred, bool), np.asarray(ref, bool)
    tp = float(np.logical_and(pred, ref).sum())
    fp = float(pred.sum()) - tp
    fn = float(ref.sum()) - tp
    ratio = lambda n, d, empty: n / d if d else empty
    both_empty = (tp + fp + fn) == 0
    return {"dice": ratio(2 * tp, 2 * tp + fp + fn, 1.0),
            "iou": ratio(tp, tp + fp + fn, 1.0),
            "precision": ratio(tp, tp + fp, 1.0 if both_empty else 0.0),
            "recall": ratio(tp, tp + fn, 1.0 if both_empty else 0.0)}


def hd95(pred, ref, spacing=None):
    """95th percentile symmetric surface distance. NaN if either mask is empty.

    Units are those of `spacing` (millimetres for NIfTI, pixels if spacing is None).
    """
    pred, ref = np.asarray(pred, bool), np.asarray(ref, bool)
    if not pred.any() or not ref.any():
        return float("nan")
    box = ndimage.find_objects((pred | ref).astype(np.uint8))[0]
    pred, ref = np.pad(pred[box], 1), np.pad(ref[box], 1)
    sp = pred & ~ndimage.binary_erosion(pred)
    sr = ref & ~ndimage.binary_erosion(ref)
    d_to_ref = ndimage.distance_transform_edt(~sr, sampling=spacing)[sp]
    d_to_pred = ndimage.distance_transform_edt(~sp, sampling=spacing)[sr]
    return float(np.percentile(np.concatenate([d_to_ref, d_to_pred]), 95))


def voxel_accuracy(pred, ref, brain):
    """Share of correctly labelled brain voxels, and the share an EMPTY prediction would get right.

    Tumour is a small part of the brain, so the second number is high as well. Always report both, with Dice.
    """
    pred, ref, brain = (np.asarray(a, bool) for a in (pred, ref, brain))
    return {"voxel_accuracy": float((pred == ref)[brain].mean()), "empty_mask_accuracy": float((~ref)[brain].mean())}
