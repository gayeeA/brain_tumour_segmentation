"""Split BraTS 2020 and cache it for training.

Usage: python training/prepare_brats.py --root path/to/brats20 --out work3d

The pretrained model was trained on BraTS 2018. name_mapping.csv (part of BraTS 2020) says which patients were
already in BraTS 2018. Test and validation use ONLY patients that were not, so the pretrained model never saw them.
"""
import argparse, csv, glob, json, os, sys
import nibabel as nib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.inference import VOLUME_ORDER, brain_box, to_lps
from utils.preprocessing import normalize_channels

SUFFIX = {"T1ce": "t1ce", "T1": "t1", "T2": "t2", "FLAIR": "flair"}


def find_cases(root):
    """{patient: {modality: path, "seg": path}} for every labelled case."""
    cases = {}
    for flair in sorted(glob.glob(os.path.join(root, "**", "*_flair.nii*"), recursive=True)):
        folder, name = os.path.dirname(flair), os.path.basename(flair).split("_flair")[0]
        files = {m: glob.glob(os.path.join(folder, f"{name}_{s}.nii*")) for m, s in SUFFIX.items()}
        # patient 355 is distributed with a differently named mask, hence the case-insensitive search
        files["seg"] = [f for f in glob.glob(os.path.join(folder, "*.nii*")) if "seg" in os.path.basename(f).lower()]
        if files["seg"] and all(files.values()):
            cases[name] = {k: v[0] for k, v in files.items()}
    return cases


def patients_in_2018(root):
    paths = glob.glob(os.path.join(root, "**", "name_mapping.csv"), recursive=True)
    if not paths:
        raise SystemExit("name_mapping.csv not found: without it, unseen patients cannot be identified.")
    seen, listed = set(), set()
    for path in paths:
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        c18 = [c for c in rows[0] if "2018" in c]; c20 = [c for c in rows[0] if "2020" in c]
        if not c18 or not c20:
            raise SystemExit(f"Unexpected columns in {path}: {list(rows[0])}")
        for r in rows:
            listed.add(r[c20[0]].strip())
            if (r[c18[0]] or "").strip().upper() not in ("", "NA", "NAN", "N/A"):
                seen.add(r[c20[0]].strip())
    return seen, listed


def make_split(cases, seen, listed, n_test, n_val):
    """Patients missing from the mapping are treated as seen. Fixed seed, so the split never changes."""
    unseen = sorted(c for c in cases if c in listed and c not in seen)
    if len(unseen) < n_test + n_val:
        raise SystemExit(f"Only {len(unseen)} unseen patients; lower --test / --val.")
    order = [unseen[i] for i in np.random.RandomState(42).permutation(len(unseen))]
    test, val = sorted(order[:n_test]), sorted(order[n_test:n_test + n_val])
    return {"test": test, "val": val, "train": sorted(set(cases) - set(test) - set(val)), "unseen_total": len(unseen)}


def cache(files, out, name):
    if os.path.isfile(f"{out}/{name}_seg.npy"):
        return
    stack = np.stack([to_lps(nib.load(files[m]))[0].astype(np.float32) for m in VOLUME_ORDER])
    seg = np.rint(to_lps(nib.load(files["seg"]))[0]).astype(np.uint8)
    brain = np.any(stack != 0, axis=0); box = brain_box(brain | (seg > 0))
    np.save(f"{out}/{name}_img.npy", normalize_channels(stack)[(slice(None),) + box].astype(np.float16))
    np.save(f"{out}/{name}_tmp.npy", seg[box]); os.replace(f"{out}/{name}_tmp.npy", f"{out}/{name}_seg.npy")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", default="work3d")
    ap.add_argument("--test", type=int, default=40); ap.add_argument("--val", type=int, default=20)
    args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
    cases = find_cases(args.root); seen, listed = patients_in_2018(args.root)
    split = make_split(cases, seen, listed, args.test, args.val)
    split["files"] = {p: {k: os.path.abspath(v) for k, v in f.items()} for p, f in cases.items()}
    print(f"{len(cases)} labelled patients, {split['unseen_total']} not in BraTS 2018 -> "
          f"train {len(split['train'])}, val {len(split['val'])}, test {len(split['test'])}")
    for i, p in enumerate(split["train"] + split["val"]):          # test patients are read only by the evaluation
        cache(cases[p], args.out, p)
        if (i + 1) % 25 == 0:
            print("cached", i + 1, flush=True)
    with open(os.path.join(args.out, "split.json"), "w") as f:
        json.dump(split, f, indent=1)


if __name__ == "__main__":
    main()
