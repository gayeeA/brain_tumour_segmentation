"""Final test on BraTS 2020 patients that neither the pretrained model nor the fine-tuning ever saw. Run it once.

Results are saved after every patient: if it is interrupted, run the same command again to finish the rest.

Usage: python evaluation/evaluate_3d.py --data work3d --weights runs3d/best.pt
"""
import argparse, csv, hashlib, json, os, sys, time
import nibabel as nib
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from models.architecture import MODEL_DIR, load_volume_model
from training.finetune_3d import region_masks
from utils.inference import REGIONS, VOLUME_ORDER, predict_volume_3d, to_lps
from utils.metrics import hd95, overlap_metrics, voxel_accuracy


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="work3d")
    ap.add_argument("--weights", default="runs3d/best.pt")
    ap.add_argument("--out", default=os.path.join(ROOT, "evaluation", "results_3d"))
    ap.add_argument("--limit", type=int, help="stop after N patients in this run"); args = ap.parse_args()
    with open(os.path.join(args.data, "split.json")) as f:
        split = json.load(f)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pretrained = load_volume_model(os.path.join(MODEL_DIR, "pretrained_segresnet_brats.pt"))
    models = {"pretrained": (pretrained, False), "pretrained+tta": (pretrained, True)}
    if os.path.isfile(args.weights):
        models["fine-tuned"] = (load_volume_model(args.weights), True)
    os.makedirs(args.out, exist_ok=True); partial = os.path.join(args.out, "partial.json")
    # the partial file is only reused for exactly the same weights
    key = "".join(hashlib.sha256(open(w, "rb").read()).hexdigest()[:16] for w in
                  (os.path.join(MODEL_DIR, "pretrained_segresnet_brats.pt"), args.weights) if os.path.isfile(w))
    rows = []
    if os.path.isfile(partial):
        with open(partial) as f:
            saved = json.load(f)
        rows = saved["rows"] if saved["key"] == key else []
    done = {x["patient"] for x in rows}
    for p in [q for q in split["test"] if q not in done][:args.limit]:
        torch.cuda.empty_cache(); t = time.time()
        files = split["files"][p]; vols = {m: nib.load(files[m]) for m in VOLUME_ORDER}
        ref = region_masks(np.rint(to_lps(nib.load(files["seg"]))[0]).astype(np.uint8))
        for name, (model, tta) in models.items():
            _, pred, stack = predict_volume_3d(model.to(device), vols, tta=tta)
            brain = np.any(stack != 0, axis=0)
            for r, a, b in zip(REGIONS, pred, ref):
                rows.append({"model": name, "patient": p, "region": r, **overlap_metrics(a, b),
                             "hd95_mm": hd95(a, b, (1, 1, 1)), **voxel_accuracy(a, b, brain)})
        print(p, {f"{r['model']} {r['region']}": round(r["dice"], 3) for r in rows[-3 * len(models):]},
              round(time.time() - t), "s", flush=True)
        with open(partial + ".tmp", "w") as f:
            json.dump({"key": key, "rows": rows}, f)
        os.replace(partial + ".tmp", partial)
    if {x["patient"] for x in rows} != set(split["test"]):
        raise SystemExit("Not all test patients are done yet: run the same command again.")
    summary = []
    for name in models:
        for r in ("WT", "TC", "ET"):
            g = [x for x in rows if x["model"] == name and x["region"] == r]
            h = [x["hd95_mm"] for x in g if np.isfinite(x["hd95_mm"])]
            summary.append({"model": name, "region": r, "patients": len(g),
                            **{k: round(float(np.mean([x[k] for x in g])), 4) for k in
                               ("dice", "iou", "precision", "recall", "voxel_accuracy", "empty_mask_accuracy")},
                            "hd95_mm": round(float(np.mean(h)), 2) if h else ""})
    for fn, data in (("per_patient.csv", rows), ("summary.csv", summary)):
        with open(os.path.join(args.out, fn), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    os.remove(partial)
    print("\nmodel        region  Dice    voxel accuracy (empty mask would score)")
    for s in summary:
        print(f"{s['model']:12s} {s['region']:6s} {s['dice']:.4f}  {s['voxel_accuracy']:.4f} ({s['empty_mask_accuracy']:.4f})")


if __name__ == "__main__":
    main()
