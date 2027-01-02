"""Before/after comparison of the 2D models on the same 22 test patients, with a paired bootstrap.

Usage: python evaluation/compare_before_after.py --data work/lgg.npz --before models/original --after models
Rules fixed before the new models were tested: threshold 0.5, no component filtering. "before" is run exactly as
originally published (no flip averaging); "after" uses flip averaging. Each ensemble averages its three models.
"""
import argparse, csv, json, os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from models.architecture import SLICE_MODELS, load_slice_model
from training.train_pretrained import npz_memmap
from utils.inference import predict_slices
from utils.metrics import hd95, overlap_metrics


def checkpoint(folder, name):
    paths = (os.path.join(folder, name + ".pth"), os.path.join(folder, name, "best.pth"))
    return next((p for p in paths if os.path.isfile(p)), None)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True)
    ap.add_argument("--before", default=os.path.join(ROOT, "models", "original")); ap.add_argument("--after", default=os.path.join(ROOT, "models"))
    ap.add_argument("--out", default=os.path.join(ROOT, "evaluation", "improved_results"))
    ap.add_argument("--part", default="test", choices=("val", "test"))
    ap.add_argument("--limit", type=int, help="first N patients only, to check that the script runs")
    args = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = np.load(args.data); P, names = d["P"], d["names"].tolist()
    X, Y = npz_memmap(args.data, "X"), npz_memmap(args.data, "Y")
    with open(os.path.join(ROOT, "training", "split.json")) as f:
        patients = json.load(f)[args.part][:args.limit]
    runs = {(stage, n): load_slice_model(n, checkpoint(folder, n))[0].to(dev)
            for stage, folder in (("before", args.before), ("after", args.after))
            for n in SLICE_MODELS if checkpoint(folder, n)}
    rows = []
    for p in patients:
        i = np.where(P == names.index(p))[0]; x, y = np.asarray(X[i]), np.asarray(Y[i]).astype(bool)
        probs = {k: predict_slices(m, x, tta=k[0] == "after") for k, m in runs.items()}
        for stage in ("before", "after"):
            members = [v for k, v in probs.items() if k[0] == stage]
            if len(members) == len(SLICE_MODELS):
                probs[stage, "ensemble"] = np.mean(members, 0)
        for (stage, n), q in probs.items():
            m = q > .5; h = [hd95(a, b) for a, b in zip(m, y) if a.any() and b.any()]
            rows.append({"stage": stage, "model": n, "patient": p, **overlap_metrics(m, y),
                         "hd95_px": float(np.mean(h)) if h else float("nan"), "pixel_accuracy": float((m == y).mean())})
        print(p, {f"{r['stage']} {r['model']}": round(r["dice"], 3) for r in rows if r["patient"] == p}, flush=True)
    get = lambda s, n, k="dice": np.array([r[k] for r in rows if (r["stage"], r["model"]) == (s, n)])
    draw = np.random.RandomState(0).randint(0, len(patients), (20000, len(patients))); summary = []
    for s, n in dict.fromkeys((r["stage"], r["model"]) for r in rows):
        out = {"stage": s, "model": n, **{k: round(float(np.nanmean(get(s, n, k))), 4) for k in
               ("dice", "iou", "precision", "recall", "hd95_px", "pixel_accuracy")}, "change": "", "ci95_low": "", "ci95_high": ""}
        if s == "after" and len(get("before", n)):
            diff = get(s, n) - get("before", n); lo, hi = np.percentile(diff[draw].mean(1), (2.5, 97.5))
            out.update(change=round(float(diff.mean()), 4), ci95_low=round(float(lo), 4), ci95_high=round(float(hi), 4))
        summary.append(out); print(out)
    os.makedirs(args.out, exist_ok=True)
    for fn, data in (("summary.csv", summary), ("per_patient.csv", rows)):
        with open(os.path.join(args.out, fn), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)


if __name__ == "__main__":
    main()
