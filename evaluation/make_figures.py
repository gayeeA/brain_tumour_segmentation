"""Statistics and figures of the improved 2D models for the report.

Usage: python evaluation/make_figures.py --data work/lgg.npz
Same rules as compare_before_after.py (threshold 0.5, flip averaging). Writes evaluation/figures/ and
evaluation/improved_results/{extra_statistics,between_models}.csv. Run compare_before_after.py first.
"""
import argparse, csv, json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from models.architecture import load_slice_model
from training.train_pretrained import npz_memmap
from utils.inference import predict_slices
from utils.metrics import overlap_metrics
from utils.preprocessing import prepare_slice
from utils.visualization import overlay, to_gray8

MODELS = {"unet": ("U-Net", "#2a78d6"), "attention_unet": ("Attention U-Net", "#eb6834"),
          "res_attention_unet": ("Residual Attention U-Net", "#1baf7a")}
FIG, RES = os.path.join(ROOT, "evaluation", "figures"), os.path.join(ROOT, "evaluation", "improved_results")
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); args = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
d = np.load(args.data); P, names = d["P"], d["names"].tolist(); X, Y = npz_memmap(args.data, "X"), npz_memmap(args.data, "Y")
test = [names.index(n) for n in json.load(open(os.path.join(ROOT, "training", "split.json")))["test"]]
idx = np.concatenate([np.where(P == p)[0] for p in test]); Pt, Yt = P[idx], np.asarray(Y[idx]).astype(bool)
pred, model, extra = {}, {}, []
for k, (label, _) in MODELS.items():
    m, _ = load_slice_model(k); model[k] = m.to(dev)
    pred[k] = np.concatenate([predict_slices(m, np.asarray(X[idx[Pt == p]]), tta=True) > .5 for p in test])
    has, hit = Yt.any((1, 2)), pred[k].any((1, 2))
    extra.append({"model": k, "parameters": sum(q.numel() for q in m.parameters()),
                  "dice_sd": round(float(np.std([overlap_metrics(pred[k][Pt == p], Yt[Pt == p])["dice"] for p in test], ddof=1)), 4),
                  "pooled_dice": round(overlap_metrics(pred[k], Yt)["dice"], 4),
                  "slice_sensitivity": round(float((hit & has).sum() / has.sum()), 4),
                  "slice_specificity": round(float((~hit & ~has).sum() / (~has).sum()), 4)}); print(extra[-1], flush=True)
rows = list(csv.DictReader(open(os.path.join(RES, "per_patient.csv"))))
get = lambda s, k, f="dice": np.array([float(r[f]) for r in rows if (r["stage"], r["model"]) == (s, k)])
draw = np.random.RandomState(0).randint(0, len(test), (20000, len(test))); between = []
for a, b in (("attention_unet", "unet"), ("res_attention_unet", "attention_unet"), ("res_attention_unet", "unet")):
    x = get("after", a) - get("after", b); lo, hi = np.percentile(x[draw].mean(1), (2.5, 97.5))
    between.append({"comparison": f"{MODELS[a][0]} minus {MODELS[b][0]}", "mean_dice_difference": round(float(x.mean()), 4),
                    "ci95_low": round(float(lo), 4), "ci95_high": round(float(hi), 4)}); print(between[-1])
for fn, data in (("extra_statistics.csv", extra), ("between_models.csv", between)):
    with open(os.path.join(RES, fn), "w", newline="") as f:
        w = csv.DictWriter(f, list(data[0])); w.writeheader(); w.writerows(data)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "axes.grid": True, "grid.color": "#e5e5e5", "axes.axisbelow": True})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=220, bbox_inches="tight", facecolor="white"); plt.close(fig)


hist = {k: json.load(open(os.path.join(ROOT, "training", f"history_pretrained_{k}.json"))) for k in MODELS}
for field, ylabel, name in (("train_loss", "Training loss (BCE + Dice)", "training_loss.png"),
                            ("val_dice", "Validation Dice (mean per patient)", "validation_dice.png")):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for k, (label, col) in MODELS.items():
        h = [e for e in hist[k] if field in e]
        ax.plot([e["epoch"] for e in h], [e[field] for e in h], color=col, lw=2, label=label, marker="o" if field == "val_dice" else None, ms=4)
    ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel); ax.legend(frameon=False); save(fig, name)

fig, ax = plt.subplots(figsize=(7.4, 3.8)); metrics = ("dice", "iou", "precision", "recall")
for j, (k, (label, col)) in enumerate(MODELS.items()):
    bars = ax.bar(np.arange(4) + (j - 1) * .27, [get("after", k, m).mean() for m in metrics], .25, color=col, label=label)
    ax.bar_label(bars, fmt="%.3f", fontsize=7.5, padding=2)
ax.set_xticks(range(4), ("Dice", "IoU", "Precision", "Recall")); ax.set_ylim(0, 1); ax.grid(axis="x", visible=False)
ax.legend(frameon=False, ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(.5, 1.13)); save(fig, "test_metrics.png")

fig, ax = plt.subplots(figsize=(6.4, 3.6))
for j, (k, (label, col)) in enumerate(MODELS.items()):
    for s, off, alpha in (("before", -.2, .25), ("after", .2, .75)):
        b = ax.boxplot([get(s, k)], positions=[j + off], widths=.32, patch_artist=True)
        b["boxes"][0].set_facecolor(col); b["boxes"][0].set_alpha(alpha); b["medians"][0].set_color("#111")
ax.set_xticks(range(3), [v[0] for v in MODELS.values()]); ax.set_ylim(0, 1); ax.set_xlim(-.5, 2.5)
ax.set_ylabel("Per-patient Dice (22 test patients)"); ax.set_title("Light: original models.  Dark: improved models.", fontsize=9)
save(fig, "dice_distribution.png")

order = np.argsort(get("after", "attention_unet"))                  # fixed rule, not hand-picked
chosen = [("Best", order[-1]), ("Upper quartile", order[int(.75 * 21)]), ("Median", order[11]), ("Worst", order[0])]
fig, axes = plt.subplots(4, 5, figsize=(10, 8.4))
for row, (tag, j) in zip(axes, chosen):
    s = np.where(Pt == test[j])[0]; i = s[Yt[s].sum((1, 2)).argmax()]; g = to_gray8(X[idx[i], 1])
    panels = [g, overlay(g, [(Yt[i], (230, 57, 70))])] + [overlay(g, [(pred[k][i], (0, 190, 170))]) for k in MODELS]
    for c, (ax, im) in enumerate(zip(row, panels)):
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        if c >= 2:
            ax.set_xlabel(f"slice Dice {overlap_metrics(pred[list(MODELS)[c - 2]][i], Yt[i])['dice']:.3f}", fontsize=8)
    row[0].set_ylabel(f"{tag} case", fontsize=10)
for ax, c in zip(axes[0], ["FLAIR", "Expert mask"] + [v[0] for v in MODELS.values()]):
    ax.set_title(c, fontsize=9.5)
fig.tight_layout(); save(fig, "qualitative_results.png")

fig, axes = plt.subplots(2, 3, figsize=(7.5, 5)); m = model["attention_unet"]
for row, j in zip(axes, (order[-1], order[11])):
    s = np.where(Pt == test[j])[0]; i = s[Yt[s].sum((1, 2)).argmax()]
    with torch.no_grad():
        m(prepare_slice(np.asarray(X[idx[i]]), m.input_size)[None].to(dev))
    a = torch.nn.functional.interpolate(m.gates[0].last_alpha, size=(256, 256), mode="bilinear")[0, 0].cpu().numpy()
    g = to_gray8(X[idx[i], 1])
    row[0].imshow(g, cmap="gray"); row[1].imshow(g, cmap="gray"); row[1].imshow(a, cmap="magma", alpha=.55)
    row[2].imshow(overlay(g, [(Yt[i], (230, 57, 70))])); [ax.axis("off") for ax in row]
for ax, t in zip(axes[0], ("FLAIR input", "Attention coefficient (finest gate)", "Expert mask")):
    ax.set_title(t, fontsize=9)
fig.tight_layout(); save(fig, "attention_maps.png"); print("figures written")
