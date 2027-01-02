"""Whole-tumour Dice of the 2D models on the BraTS 2020 validation patients (skull-stripped, a different dataset).

Usage: python evaluation/cross_dataset_2d.py --data work3d     (after training/prepare_brats.py)
Nothing was trained or tuned on these scans for the 2D models; this only checks whether they transfer.
"""
import argparse, csv, json, os, sys
import nibabel as nib
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from models.architecture import MODEL_DIR, SLICE_MODELS, load_slice_model
from utils.inference import predict_volume_2d, to_lps
from utils.metrics import overlap_metrics

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="work3d"); args = ap.parse_args()
split = json.load(open(os.path.join(args.data, "split.json"))); dev = "cuda" if torch.cuda.is_available() else "cpu"
folders = {"before": os.path.join(MODEL_DIR, "original"), "after": MODEL_DIR}
models = {(s, n): load_slice_model(n, os.path.join(f, n + ".pth"))[0].to(dev) for s, f in folders.items()
          if os.path.isdir(f) for n in SLICE_MODELS}
rows = []
for p in split["val"]:
    f = split["files"][p]; vols = [nib.load(f[m]) for m in ("T1", "FLAIR", "T1ce")]; ref = to_lps(nib.load(f["seg"]))[0] > 0
    for (s, n), m in models.items():
        mask = predict_volume_2d(m, *vols, tta=s == "after")[2]
        rows.append({"stage": s, "model": n, "patient": p, **overlap_metrics(mask, ref)})
    print(p, [round(r["dice"], 2) for r in rows[-len(models):]], flush=True)
for s, n in models:
    print(s, n, round(float(np.mean([r["dice"] for r in rows if (r["stage"], r["model"]) == (s, n)])), 4))
with open(os.path.join(ROOT, "evaluation", "improved_results", "brats2020_cross_dataset.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
