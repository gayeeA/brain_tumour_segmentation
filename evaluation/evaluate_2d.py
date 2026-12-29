"""Test-set evaluation of the three 2D models trained in this project, plus figures.

Usage: python evaluation/evaluate_2d.py --data work/lgg.npz
Metrics are computed per test patient over all of that patient's slices at 256x256.
HD95 is computed slice-wise in PIXELS (the dataset has no physical spacing) on slices where
both the prediction and the annotation are non-empty, then averaged per patient.
"""
import argparse, csv, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from models.architecture import load_slice_model
from utils.inference import predict_slices
from utils.metrics import overlap_metrics, hd95
from utils.visualization import to_gray8, overlay

MODELS = {"unet": ("U-Net", "#2a78d6"), "attention_unet": ("Attention U-Net", "#eb6834"),
          "res_attention_unet": ("Residual Attention U-Net", "#1baf7a")}
FIG = os.path.join(ROOT, "evaluation", "figures")

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); args = ap.parse_args()
d = np.load(args.data, allow_pickle=False)
X, Y, P, names = d["X"], d["Y"].astype(bool), d["P"], d["names"].tolist()
split = json.load(open(os.path.join(ROOT, "training", "split.json")))
test = [names.index(n) for n in split["test"]]
idx = np.where(np.isin(P, test))[0]
Xt, Yt, Pt = X[idx], Y[idx], P[idx]

probs, per_patient, summary, curves = {}, [], {}, {}
for key, (label, _) in MODELS.items():
    model, ck = load_slice_model(key)
    probs[key] = predict_slices(model, Xt)
    pred = probs[key] > 0.5
    for p in test:
        m = Pt == p
        r = overlap_metrics(pred[m], Yt[m])
        h = [hd95(a, b) for a, b in zip(pred[m], Yt[m]) if a.any() and b.any()]
        per_patient.append({"model": key, "patient": names[p], **r,
                            "hd95_px": float(np.mean(h)) if h else float("nan")})
    rows = [r for r in per_patient if r["model"] == key]
    pooled = overlap_metrics(pred, Yt)
    hasT, hasP = Yt.any((1, 2)), pred.any((1, 2))
    summary[key] = {"Model": label, "Parameters": sum(q.numel() for q in model.parameters()),
                    "Best epoch": ck["epoch"], "Val Dice": ck["val_dice"],
                    **{f"Test {n}": float(np.mean([r[k] for r in rows])) for n, k in
                       (("Dice", "dice"), ("IoU", "iou"), ("Precision", "precision"), ("Recall", "recall"))},
                    "Test Dice SD": float(np.std([r["dice"] for r in rows], ddof=1)),
                    "Test HD95 (px)": float(np.nanmean([r["hd95_px"] for r in rows])),
                    "Pooled Dice": pooled["dice"], "Pooled IoU": pooled["iou"],
                    "Slice sensitivity": float((hasP & hasT).sum() / hasT.sum()),
                    "Slice specificity": float((~hasP & ~hasT).sum() / (~hasT).sum())}
    print(label, {k: round(v, 4) for k, v in summary[key].items() if isinstance(v, float)})

def write(name, rows):
    with open(os.path.join(ROOT, "evaluation", name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

write("results.csv", [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()} for s in summary.values()])
write("per_patient_test.csv", per_patient)

# paired bootstrap over patients
rng = np.random.RandomState(0); boot = []
dice = {k: np.array([r["dice"] for r in per_patient if r["model"] == k]) for k in MODELS}
for a, b in (("attention_unet", "unet"), ("res_attention_unet", "attention_unet"), ("res_attention_unet", "unet")):
    diff = dice[a] - dice[b]
    bs = diff[rng.randint(0, len(diff), (20000, len(diff)))].mean(1)
    lo, hi = np.percentile(bs, (2.5, 97.5))
    boot.append({"comparison": f"{MODELS[a][0]} minus {MODELS[b][0]}", "mean_dice_difference": round(float(diff.mean()), 4),
                 "ci95_low": round(float(lo), 4), "ci95_high": round(float(hi), 4)})
    print(boot[-1])
write("paired_bootstrap.csv", boot)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#888", "axes.grid": True,
                     "grid.color": "#e5e5e5", "axes.axisbelow": True})

def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=220, bbox_inches="tight", facecolor="white"); plt.close(fig)

hist = {k: json.load(open(os.path.join(ROOT, "training", f"history_{k}.json"))) for k in MODELS}
for field, ylabel, name in (("train_loss", "Training loss (BCE + Dice)", "training_loss.png"),
                            ("val_dice", "Validation Dice (mean per patient)", "validation_dice.png")):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for k, (label, col) in MODELS.items():
        ax.plot([h["epoch"] for h in hist[k]], [h[field] for h in hist[k]], color=col, lw=2, label=label)
    ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel); ax.legend(frameon=False); save(fig, name)

metrics = ["Test Dice", "Test IoU", "Test Precision", "Test Recall"]
fig, ax = plt.subplots(figsize=(7.4, 3.8))
for j, (k, (label, col)) in enumerate(MODELS.items()):
    x = np.arange(len(metrics)) + (j - 1) * 0.27
    bars = ax.bar(x, [summary[k][m] for m in metrics], 0.25, color=col, label=label, edgecolor="white", linewidth=1)
    ax.bar_label(bars, fmt="%.3f", fontsize=7.5, padding=2)
ax.set_xticks(range(len(metrics)), [m.replace("Test ", "") for m in metrics]); ax.set_ylim(0, 1.0)
ax.grid(axis="x", visible=False); ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.13))
save(fig, "test_metrics.png")

fig, ax = plt.subplots(figsize=(6.4, 3.4))
bp = ax.boxplot([dice[k] for k in MODELS], tick_labels=[v[0] for v in MODELS.values()], patch_artist=True, widths=.5)
for patch, (_, col) in zip(bp["boxes"], MODELS.values()):
    patch.set_facecolor(col); patch.set_alpha(.55)
for med in bp["medians"]:
    med.set_color("#111")
ax.set_ylabel("Per-patient Dice (22 test patients)"); ax.set_ylim(0, 1); save(fig, "dice_distribution.png")

# qualitative examples: fixed rule, not hand-picked. Patients ranked by Attention U-Net Dice:
order = np.argsort(dice["attention_unet"])
chosen = [("Best", test[order[-1]]), ("Upper quartile", test[order[int(.75 * 21)]]),
          ("Median", test[order[11]]), ("Worst", test[order[0]])]
cols = ["FLAIR", "Expert mask"] + [v[0] for v in MODELS.values()]
fig, axes = plt.subplots(len(chosen), len(cols), figsize=(10, 8.4))
for row, (tag, p) in zip(axes, chosen):
    ids = np.where(Pt == p)[0]; i = ids[Yt[ids].sum((1, 2)).argmax()]     # largest annotated slice
    g = to_gray8(Xt[i, 1])
    panels = [g, overlay(g, [(Yt[i], (230, 57, 70))])] + [overlay(g, [(probs[k][i] > .5, (0, 190, 170))]) for k in MODELS]
    for j, (ax, im) in enumerate(zip(row, panels)):
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        if j >= 2:
            ax.set_xlabel(f"slice Dice {overlap_metrics(probs[list(MODELS)[j-2]][i] > .5, Yt[i])['dice']:.3f}", fontsize=8)
    row[0].set_ylabel(f"{tag} case", fontsize=10)
for ax, c in zip(axes[0], cols):
    ax.set_title(c, fontsize=9.5)
fig.tight_layout(); save(fig, "qualitative_results.png")

# attention maps of the finest gate
import torch
from utils.preprocessing import prepare_slice
model, _ = load_slice_model("attention_unet")
fig, axes = plt.subplots(2, 3, figsize=(7.5, 5))
for row, p in zip(axes, (test[order[-1]], test[order[11]])):
    ids = np.where(Pt == p)[0]; i = ids[Yt[ids].sum((1, 2)).argmax()]
    with torch.no_grad():
        model(prepare_slice(Xt[i])[None])
    a = torch.nn.functional.interpolate(model.gates[0].last_alpha, size=(256, 256), mode="bilinear")[0, 0].numpy()
    g = to_gray8(Xt[i, 1])
    row[0].imshow(g, cmap="gray"); row[1].imshow(g, cmap="gray"); row[1].imshow(a, cmap="magma", alpha=.55)
    row[2].imshow(overlay(g, [(Yt[i], (230, 57, 70))]))
    for ax in row:
        ax.axis("off")
for ax, t in zip(axes[0], ("FLAIR input", "Attention coefficient (finest gate)", "Expert mask")):
    ax.set_title(t, fontsize=9)
fig.tight_layout(); save(fig, "attention_maps.png")

# sample multimodal result of the pretrained 3D model
import nibabel as nib
from models.architecture import load_volume_model
from utils.inference import predict_volume_3d, to_lps
from utils.visualization import label_layers
im = nib.load(os.path.join(ROOT, "sample_data", "volume_case", "image.nii.gz"))
data = np.asanyarray(im.dataobj)
vols = {k: nib.Nifti1Image(data[..., i], im.affine) for i, k in enumerate(("FLAIR", "T1", "T1ce", "T2"))}
_, regions, stack = predict_volume_3d(load_volume_model(), vols)
seg = to_lps(nib.load(os.path.join(ROOT, "sample_data", "volume_case", "label.nii.gz")))[0]
def lab(tc, wt, et):
    out = np.zeros(wt.shape, np.uint8); out[wt] = 2; out[tc] = 1; out[et] = 4; return out
pl, rl = lab(*regions), lab(seg >= 2, seg > 0, seg == 3)
z = int((seg > 0).sum((0, 1)).argmax())
g = to_gray8(stack[3][:, :, z].T); t1c = to_gray8(stack[0][:, :, z].T)
fig, axes = plt.subplots(1, 4, figsize=(10, 2.9))
for ax, img, t in zip(axes, (g, t1c, overlay(g, label_layers(rl[:, :, z].T)), overlay(g, label_layers(pl[:, :, z].T))),
                      ("FLAIR", "T1ce", "Expert annotation", "Pretrained 3D prediction")):
    ax.imshow(img, cmap="gray" if img.ndim == 2 else None); ax.axis("off"); ax.set_title(t, fontsize=10)
fig.tight_layout(); save(fig, "pretrained_3d_example.png")
print("figures written")
