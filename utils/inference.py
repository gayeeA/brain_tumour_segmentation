"""Inference for the 2D (trained here) and 3D (pretrained) models."""
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from nibabel.orientations import apply_orientation, axcodes2ornt, io_orientation, ornt_transform

from .preprocessing import normalize_channels, prepare_slice

VOLUME_ORDER = ("T1ce", "T1", "T2", "FLAIR")        # channel order expected by the pretrained 3D model
REGIONS = ("TC", "WT", "ET")                          # its output channel order


@torch.inference_mode()
def predict_slices(model, slices, threshold=0.5, batch=16):
    """slices: (N, 3, H, W) raw [T1, FLAIR, T1ce]. Returns (N, H, W) probabilities."""
    slices = np.asarray(slices)
    h, w = slices.shape[-2:]
    probs = []
    for i in range(0, len(slices), batch):
        x = torch.stack([prepare_slice(s) for s in slices[i:i + batch]])
        p = torch.sigmoid(model(x))
        probs.append(F.interpolate(p, size=(h, w), mode="bilinear", align_corners=False)[:, 0])
    probs = torch.cat(probs).numpy()
    # slices with no signal at all cannot contain tumour
    probs[~slices.reshape(len(slices), -1).any(1)] = 0
    return probs


def to_lps(img):
    """Return the array of a NIfTI image re-oriented to LPS (BraTS storage order), plus the inverse transform."""
    src = io_orientation(img.affine)
    dst = axcodes2ornt(("L", "P", "S"))
    data = apply_orientation(np.asanyarray(img.dataobj), ornt_transform(src, dst))
    return data, ornt_transform(dst, src)


def check_aligned(images):
    ref = images[0]
    for im in images[1:]:
        if im.shape != ref.shape or not np.allclose(im.affine, ref.affine, atol=1e-2):
            raise ValueError("The uploaded volumes are not co-registered (shape or affine differ).")
    if len(ref.shape) != 3:
        raise ValueError(f"Each modality must be a 3D volume; got shape {ref.shape}.")


def predict_volume_2d(model, t1, flair, t1ce, threshold=0.5):
    """Run a 2D model slice by slice on NIfTI volumes. Returns (mask in input orientation, lps arrays)."""
    check_aligned([t1, flair, t1ce])
    arrays, inverse = [], None
    for im in (t1, flair, t1ce):
        a, inverse = to_lps(im)
        arrays.append(a.astype(np.float32))
    stack = np.stack(arrays)                                  # (3, X, Y, Z)
    slices = stack.transpose(3, 0, 2, 1)                      # (Z, 3, rows=Y, cols=X): radiological display
    mask = (predict_slices(model, slices) > threshold).astype(np.uint8)
    mask_lps = mask.transpose(2, 1, 0)                        # (X, Y, Z)
    return apply_orientation(mask_lps, inverse), stack, mask_lps


@torch.inference_mode()
def predict_volume_3d(model, volumes, threshold=0.5):
    """volumes: dict with keys T1ce, T1, T2, FLAIR -> NIfTI images (1 mm, skull-stripped, co-registered).

    Returns (labels in input orientation, region masks in LPS (3, X, Y, Z), LPS image stack).
    Label values: 1 = necrotic/non-enhancing core, 2 = oedema, 4 = enhancing tumour (BraTS 2018).
    """
    images = [volumes[m] for m in VOLUME_ORDER]
    check_aligned(images)
    arrays, inverse = [], None
    for im in images:
        a, inverse = to_lps(im)
        arrays.append(a.astype(np.float32))
    stack = np.stack(arrays)
    brain = np.any(stack != 0, axis=0)
    if not brain.any():
        raise ValueError("The uploaded volumes are empty.")
    norm = normalize_channels(stack)                          # z-score over non-zero voxels, as in the bundle
    idx = np.nonzero(brain)
    box = tuple(slice(i.min(), i.max() + 1) for i in idx)
    crop = torch.from_numpy(norm[(slice(None),) + box])[None]
    shape = crop.shape[2:]
    pad = [(8 - s % 8) % 8 for s in shape]
    crop = F.pad(crop, (0, pad[2], 0, pad[1], 0, pad[0]))
    logits = model(crop)
    prob = torch.sigmoid(logits)[0, :, :shape[0], :shape[1], :shape[2]].numpy()
    regions = np.zeros((3,) + brain.shape, bool)
    regions[(slice(None),) + box] = prob > threshold
    regions &= brain
    tc, wt, et = regions
    tc = tc | et                                              # enforce ET within TC within WT
    wt = wt | tc
    regions = np.stack([tc, wt, et])
    labels = np.zeros(brain.shape, np.uint8)
    labels[wt] = 2
    labels[tc] = 1
    labels[et] = 4
    return apply_orientation(labels, inverse), regions, stack


def nifti_bytes(mask, like):
    """Serialise a mask as .nii.gz with the geometry of the reference image."""
    import gzip
    header = like.header.copy()
    header.set_data_dtype(np.uint8)
    header.set_slope_inter(1, 0)
    return gzip.compress(nib.Nifti1Image(np.ascontiguousarray(mask, dtype=np.uint8), like.affine, header).to_bytes())
