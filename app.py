"""Brain tumour segmentation - Streamlit application.

Run:  streamlit run app.py
"""
import io
import os
import tempfile

import nibabel as nib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from models.architecture import MODEL_DIR, load_slice_model, load_volume_model, volume_model_path
from utils import inference as inf
from utils.metrics import overlap_metrics
from utils.visualization import COLORS, label_layers, overlay, plane, to_gray8

ROOT = os.path.dirname(os.path.abspath(__file__))
SAMPLES = os.path.join(ROOT, "sample_data")
MODE_2D = "2D MRI slice / volume - Attention U-Net (trained in this project)"
MODE_3D = "3D multimodal (FLAIR, T1, T1ce, T2) - WT / TC / ET"
SLICE_NAMES = {"Attention U-Net (main model)": "attention_unet", "U-Net (baseline)": "unet",
               "Residual Attention U-Net (improved variant)": "res_attention_unet"}

st.set_page_config(page_title="Brain Tumour Segmentation", layout="wide")
st.markdown("""<style>
.block-container{padding-top:4.5rem;max-width:1150px}
.hero{background:#12263f;border-left:8px solid #0f7c80;border-radius:8px;padding:18px 24px;margin-bottom:14px}
.hero h1{color:#fff;font-size:1.7rem;margin:0;padding:0}.hero p{color:#cfe8e8;margin:6px 0 0}
</style>
<div class="hero"><h1>Brain Tumour Segmentation from MRI</h1>
<p>Deep-learning segmentation with U-Net, Attention U-Net and a multimodal 3D network</p></div>""",
            unsafe_allow_html=True)
st.caption("Academic research prototype. Not a medical device and not for diagnosis or treatment decisions.")


@st.cache_resource
def slice_model(name):
    return load_slice_model(name)


@st.cache_resource
def volume_model():
    return load_volume_model()


def load_nifti(upload):
    """Read an uploaded .nii / .nii.gz fully into memory."""
    name = upload.name.lower()
    if not name.endswith((".nii", ".nii.gz")):
        raise ValueError(f"'{upload.name}' is not a NIfTI file (.nii or .nii.gz).")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "v.nii.gz" if name.endswith(".gz") else "v.nii")
        with open(path, "wb") as f:
            f.write(upload.getvalue())
        img = nib.load(path)
        data = np.asanyarray(img.dataobj).copy()
    if not np.isfinite(data).all():
        raise ValueError(f"'{upload.name}' contains NaN or infinite values.")
    return nib.Nifti1Image(data, img.affine, img.header)


def split_4d(img):
    """MSD Task01 layout: 4D volume with channels FLAIR, T1, T1ce, T2."""
    if len(img.shape) != 4 or img.shape[3] != 4:
        raise ValueError("A combined file must be 4D with four channels (FLAIR, T1, T1ce, T2).")
    d = np.asanyarray(img.dataobj)
    return {k: nib.Nifti1Image(d[..., i], img.affine) for i, k in enumerate(("FLAIR", "T1", "T1ce", "T2"))}


def read_rgb_slice(upload):
    im = Image.open(upload)
    if im.format not in ("TIFF", "PNG"):
        raise ValueError("Only TIFF or PNG slices are accepted (JPEG artefacts and screenshots are rejected).")
    a = np.array(im)
    if a.ndim != 3 or a.shape[2] != 3 or a.shape[0] != a.shape[1] or a.shape[0] < 128:
        raise ValueError("Expected a square 3-channel slice (channels: T1, FLAIR, T1 post-contrast), "
                         "as in the TCGA-LGG dataset. Grayscale or non-square images are not valid input.")
    return a.transpose(2, 0, 1)


def png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def sample_path(*parts):
    return os.path.join(SAMPLES, *parts)


def run_2d_slice(model_name):
    examples = sorted(f for f in os.listdir(sample_path("slices")) if not f.endswith("_mask.tif")) \
        if os.path.isdir(sample_path("slices")) else []
    source = st.radio("Input source", ["Upload a slice", "Use a bundled test-patient slice"], horizontal=True)
    ref = None
    if source == "Upload a slice":
        up = st.file_uploader("3-channel axial slice (.tif or .png): T1, FLAIR, T1 post-contrast",
                              type=["tif", "tiff", "png"])
        if not up:
            return
        img, stem = read_rgb_slice(up), os.path.splitext(up.name)[0]
    else:
        choice = st.selectbox("Sample (patients never used in training)", examples)
        with open(sample_path("slices", choice), "rb") as f:
            img = read_rgb_slice(io.BytesIO(f.read()))
        stem = os.path.splitext(choice)[0]
        mpath = sample_path("slices", stem + "_mask.tif")
        if os.path.exists(mpath):
            ref = np.array(Image.open(mpath)) > 127
    st.subheader("Preview")
    for col, chan, label in zip(st.columns(3), img, ("T1 (pre-contrast)", "FLAIR", "T1 post-contrast")):
        col.image(chan, caption=label, width="stretch")
    threshold = st.slider("Decision threshold", 0.1, 0.9, 0.5, 0.05)
    if not st.button("Segment tumour", type="primary"):
        return
    with st.spinner("Loading model and running inference..."):
        model, ck = slice_model(model_name)
        prob = inf.predict_slices(model, img[None], tta=True)[0]
    mask = prob > threshold
    st.subheader("Result")
    gray = to_gray8(img[1])
    cols = st.columns(3 if ref is None else 4)
    cols[0].image(gray, caption="FLAIR", width="stretch")
    cols[1].image((mask * 255).astype(np.uint8), caption="Predicted mask", width="stretch")
    cols[2].image(overlay(gray, [(mask, COLORS["Whole tumour"])]), caption="Overlay", width="stretch")
    if ref is not None:
        cols[3].image(overlay(gray, [(ref, (230, 57, 70))]), caption="Expert annotation", width="stretch")
    a, b, c = st.columns(3)
    a.metric("Tumour detected", "Yes" if mask.any() else "No")
    b.metric("Tumour pixels", f"{int(mask.sum()):,}")
    if ref is None:
        c.metric("Share of image", f"{100 * mask.mean():.2f}%")
    else:
        c.metric("Dice vs annotation", f"{overlap_metrics(mask, ref)['dice']:.3f}")
    st.download_button("Download mask (PNG)", png_bytes((mask * 255).astype(np.uint8)),
                       f"{stem}_pred_mask.png", "image/png")


def show_volume(stack_flair, labels_lps, key):
    """Three orthogonal views of an LPS label volume over FLAIR."""
    gray = to_gray8(stack_flair)
    where = np.nonzero(labels_lps)
    centre = [int(np.median(w)) if len(w) else s // 2 for w, s in zip(where, labels_lps.shape)]
    for col, (name, axis) in zip(st.columns(3), (("Axial", 2), ("Coronal", 1), ("Sagittal", 0))):
        with col:
            i = st.slider(f"{name} slice", 0, labels_lps.shape[axis] - 1, centre[axis], key=f"{key}_{name}")
            g, lab = plane(gray, name, i), plane(labels_lps, name, i)
            st.image(g, caption=f"{name} FLAIR", width="stretch")
            st.image(overlay(g, label_layers(lab)), caption=f"{name} segmentation", width="stretch")


def plot_3d(labels_lps):
    import plotly.graph_objects as go
    from skimage.measure import marching_cubes
    fig = go.Figure()
    for name, mask, colour, opacity in (("Whole tumour", labels_lps > 0, "#00a896", 0.25),
                                        ("Tumour core", np.isin(labels_lps, (1, 4)), "#e63946", 0.55),
                                        ("Enhancing tumour", labels_lps == 4, "#ffbe0b", 0.9)):
        if mask.sum() < 50:
            continue
        v, f, _, _ = marching_cubes(np.pad(mask, 1).astype(np.float32), 0.5, step_size=2)
        fig.add_trace(go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2],
                                color=colour, opacity=opacity, name=name, showlegend=True))
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=0, b=0), scene=dict(aspectmode="data"))
    st.plotly_chart(fig, width="stretch")


def run_2d_volume(model_name):
    st.write("Upload three co-registered NIfTI volumes of one patient. Each axial slice is segmented.")
    st.warning("These 2D models were trained on lower-grade glioma images that include the skull. On skull-stripped "
               "BraTS-style scans they often miss much of the tumour. For such data, use the pretrained 3D mode.")
    ups = [col.file_uploader(label, type=["nii", "gz"], key=label) for col, label in
           zip(st.columns(3), ("T1", "FLAIR", "T1ce (post-contrast)"))]
    if not all(ups):
        return
    t1, flair, t1ce = (load_nifti(u) for u in ups)
    inf.check_aligned([t1, flair, t1ce])
    preview = inf.to_lps(flair)[0]
    st.image(to_gray8(preview[:, :, preview.shape[2] // 2]).T, caption="FLAIR preview (middle axial slice)", width=260)
    if st.button("Segment tumour", type="primary"):
        with st.spinner("Running inference on every slice..."):
            model, _ = slice_model(model_name)
            mask, stack, mask_lps = inf.predict_volume_2d(model, t1, flair, t1ce, tta=True)
        st.session_state["res2d"] = (stack[1], mask_lps * 2, inf.nifti_bytes(mask, flair),
                                     float(mask.sum()) * float(np.prod(flair.header.get_zooms()[:3])) / 1000,
                                     tuple(u.file_id for u in ups), model_name)
    res = st.session_state.get("res2d")
    if res and res[4] == tuple(u.file_id for u in ups) and res[5] == model_name:
        st.subheader("Result")
        st.metric("Predicted tumour (FLAIR abnormality) volume", f"{res[3]:.1f} mL")
        show_volume(res[0], res[1], "v2")
        st.download_button("Download mask (NIfTI)", res[2], "tumour_mask.nii.gz", "application/gzip")


def run_3d():
    tuned = "finetuned" in os.path.basename(volume_model_path())
    st.info("This mode uses a SegResNet from the MONAI Model Zoo (pretrained by its authors on BraTS 2018)"
            + (", **fine-tuned in this project** on BraTS 2020." if tuned else ". It was not trained in this project."))
    tta = st.checkbox("Higher accuracy: average 8 flipped versions (several times slower)", value=False)
    st.write("Input must be **skull-stripped, co-registered, 1 mm** MRI in BraTS format.")
    example = sample_path("volume_case")
    options = ["Four separate NIfTI files", "One 4D NIfTI (FLAIR, T1, T1ce, T2)"]
    if os.path.isdir(example):
        options.append("Use the bundled sample case")
    source = st.radio("Input source", options, horizontal=True)
    volumes, key = None, None
    if source == options[0]:
        ups = {m: col.file_uploader(m, type=["nii", "gz"], key="3d_" + m)
               for col, m in zip(st.columns(4), ("FLAIR", "T1", "T1ce", "T2"))}
        if all(ups.values()):
            volumes = {m: load_nifti(u) for m, u in ups.items()}
            key = tuple(u.file_id for u in ups.values())
    elif source == options[1]:
        up = st.file_uploader("4D NIfTI", type=["nii", "gz"])
        if up:
            volumes, key = split_4d(load_nifti(up)), up.file_id
    else:
        volumes, key = split_4d(nib.load(os.path.join(example, "image.nii.gz"))), "sample"
    if volumes is None:
        return
    inf.check_aligned(list(volumes.values()))
    zooms = volumes["FLAIR"].header.get_zooms()[:3]
    if not np.allclose(zooms, 1.0, atol=0.05):
        st.error(f"Voxel spacing is {tuple(round(float(z), 2) for z in zooms)} mm; this model requires 1 mm "
                 "isotropic, BraTS-preprocessed volumes.")
        return
    st.subheader("Preview")
    for col, m in zip(st.columns(4), ("FLAIR", "T1", "T1ce", "T2")):
        a = inf.to_lps(volumes[m])[0]
        col.image(to_gray8(a[:, :, a.shape[2] // 2]).T, caption=m, width="stretch")
    key = (key, tta)
    brain = np.asanyarray(volumes["FLAIR"].dataobj) != 0
    if brain.mean() > 0.6:
        st.warning("The volume does not look skull-stripped (most voxels are non-zero). Results will be unreliable.")
    if st.button("Segment tumour", type="primary"):
        with st.spinner("Running 3D inference (a few minutes on a CPU)..." if tta else "Running 3D inference (about 10-60 s on a CPU)..."):
            labels, regions, stack = inf.predict_volume_3d(volume_model(), volumes, tta=tta)
        lps = np.zeros(regions.shape[1:], np.uint8)
        lps[regions[1]] = 2
        lps[regions[0]] = 1
        lps[regions[2]] = 4
        ml = float(np.prod(zooms)) / 1000
        table = pd.DataFrame({"Region": ["Whole tumour (WT)", "Tumour core (TC)", "Enhancing tumour (ET)"],
                              "Volume (mL)": [round(float(regions[i].sum()) * ml, 1) for i in (1, 0, 2)]})
        st.session_state["res3d"] = (key, stack[3], lps, table, inf.nifti_bytes(labels, volumes["FLAIR"]))
    res = st.session_state.get("res3d")
    if res and res[0] == key:
        st.subheader("Result")
        st.markdown("Colour key: :green[**teal** = oedema] &nbsp; :red[**red** = necrotic / non-enhancing core] "
                    "&nbsp; :orange[**yellow** = enhancing tumour]")
        show_volume(res[1], res[2], "v3")
        st.dataframe(res[3], hide_index=True)
        if st.checkbox("Show 3D view"):
            plot_3d(res[2])
        st.download_button("Download segmentation (NIfTI, labels 1/2/4)", res[4],
                           "brain_tumour_seg.nii.gz", "application/gzip")


with st.sidebar:
    st.header("Model")
    mode = st.radio("Segmentation mode", [MODE_2D, MODE_3D])
    model_name, kind = None, None
    if mode == MODE_2D:
        model_name = SLICE_NAMES[st.selectbox("Network", list(SLICE_NAMES))]
        kind = st.radio("Input type", ["Single slice (TIFF / PNG)", "NIfTI volumes"])
        if os.path.isfile(os.path.join(MODEL_DIR, model_name + ".pth")):
            ck = slice_model(model_name)[1]
            st.caption(f"Trained here on TCGA-LGG (77 patients), {ck['epoch']} epochs, "
                       f"validation Dice {ck['val_dice']:.3f}. Segments FLAIR abnormality (whole tumour) only.")
    results = os.path.join(ROOT, "evaluation", "improved_results", "summary.csv")
    if os.path.exists(results):
        with st.expander("Measured test results"):
            st.dataframe(pd.read_csv(results), hide_index=True)

try:
    if mode == MODE_3D:
        run_3d()
    elif kind.startswith("Single"):
        run_2d_slice(model_name)
    else:
        run_2d_volume(model_name)
except (ValueError, FileNotFoundError, OSError, nib.filebasedimages.ImageFileError) as e:
    st.error(f"Could not process the input: {e}")
