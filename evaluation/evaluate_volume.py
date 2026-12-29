"""Measure the PRETRAINED 3D model on publicly mirrored annotated BraTS-format cases.

Usage: python evaluation/evaluate_volume.py --cases cases.json
cases.json: [{"id":..., "scheme":"brats"|"msd", "seg":..., "t1ce":..., "t1":..., "t2":..., "flair":...}]
(MSD cases give a single 4D "image" with channel order FLAIR, T1, T1ce, T2 instead.)
"""
import argparse, csv, json, os, sys, time
import nibabel as nib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from models.architecture import load_volume_model, load_slice_model
from utils.inference import predict_volume_3d, predict_volume_2d, to_lps
from utils.metrics import overlap_metrics, hd95


def volumes_of(case):
    if "image" in case:
        im = nib.load(case["image"])
        data = np.asanyarray(im.dataobj)
        pick = lambda i: nib.Nifti1Image(data[..., i], im.affine)
        return {"FLAIR": pick(0), "T1": pick(1), "T1ce": pick(2), "T2": pick(3)}
    return {k: nib.load(case[k.lower()]) for k in ("FLAIR", "T1", "T1ce", "T2")}


def reference_regions(case):
    seg = to_lps(nib.load(case["seg"]))[0].astype(int)
    if case["scheme"] == "msd":       # 1 oedema, 2 non-enhancing, 3 enhancing
        return {"WT": seg > 0, "TC": seg >= 2, "ET": seg == 3}
    return {"WT": seg > 0, "TC": (seg == 1) | (seg >= 3), "ET": seg >= 3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--slice-models", nargs="*", default=[])
    ap.add_argument("--skip-3d", action="store_true")
    args = ap.parse_args()
    cases = json.load(open(args.cases))
    rows = []
    if not args.skip_3d:
        model = load_volume_model()
        for c in cases:
            t = time.time()
            vols = volumes_of(c)
            _, regions, _ = predict_volume_3d(model, vols)
            secs = time.time() - t
            ref = reference_regions(c)
            for name, p in zip(("TC", "WT", "ET"), regions):
                rows.append({"model": "pretrained_segresnet", "case": c["id"], "region": name,
                             **overlap_metrics(p, ref[name]), "hd95_mm": hd95(p, ref[name], (1, 1, 1)),
                             "seconds": secs})
            print(c["id"], {r["region"]: round(r["dice"], 4) for r in rows[-3:]}, f"{secs:.0f}s", flush=True)
    for name in args.slice_models:    # cross-dataset whole-tumour test of the 2D models
        model, _ = load_slice_model(name)
        for c in cases:
            v = volumes_of(c)
            _, _, mask = predict_volume_2d(model, v["T1"], v["FLAIR"], v["T1ce"])
            ref = reference_regions(c)["WT"]
            rows.append({"model": name, "case": c["id"], "region": "WT", **overlap_metrics(mask, ref),
                         "hd95_mm": hd95(mask, ref, (1, 1, 1)), "seconds": float("nan")})
            print(name, c["id"], round(rows[-1]["dice"], 4), flush=True)
    out = os.path.join(ROOT, "evaluation", "brats_cross_cases_2d.csv" if args.skip_3d else "brats_cases_pretrained.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
