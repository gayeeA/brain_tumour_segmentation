"""Fine-tune the pretrained 3D SegResNet on BraTS 2020. Resumable: run the same command again to continue.

Usage: python training/finetune_3d.py --data work3d --out runs3d
The pretrained weights are scored first as epoch 0, so a fine-tuned model is only kept if it is better on validation.
"""
import argparse, copy, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.architecture import MODEL_DIR, load_volume_model
from utils.inference import REGIONS, region_probabilities, regions_from_probabilities
from utils.metrics import overlap_metrics


@torch.no_grad()
def update_ema(ema, model, step, decay):
    """Exponential moving average of weights and BatchNorm statistics, with a short warm-up."""
    d = min(decay, (1 + step) / (10 + step))
    for a, b in zip(ema.state_dict().values(), model.state_dict().values()):
        if a.dtype.is_floating_point:
            a.lerp_(b.detach(), 1 - d)
        else:
            a.copy_(b)


def region_masks(seg):
    """BraTS labels -> (3, X, Y, Z) in REGIONS order: TC (1, 4), WT (all), ET (4)."""
    return np.stack([(seg == 1) | (seg == 4), seg > 0, seg == 4])


class Patches(torch.utils.data.Dataset):
    """One random patch per patient and epoch; two thirds are centred on tumour."""

    def __init__(self, folder, names, size, seed):
        self.folder, self.names, self.size, self.seed, self.epoch = folder, names, size, seed, 0

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        r = np.random.RandomState([self.seed, self.epoch, i])
        img = np.load(f"{self.folder}/{self.names[i]}_img.npy", mmap_mode="r")
        seg = np.load(f"{self.folder}/{self.names[i]}_seg.npy", mmap_mode="r")
        shape = np.array(seg.shape); start = np.array([r.randint(0, max(s - self.size, 0) + 1) for s in shape])
        if r.rand() < 2 / 3:
            t = np.argwhere(np.asarray(seg) > 0)
            if len(t):
                start = np.clip(t[r.randint(len(t))] - self.size // 2, 0, np.maximum(shape - self.size, 0))
        box = tuple(slice(a, a + self.size) for a in start)
        x = np.asarray(img[(slice(None),) + box], np.float32); y = region_masks(np.asarray(seg[box])).astype(np.float32)
        pad = [(0, 0)] + [(0, self.size - s) for s in x.shape[1:]]
        x, y = np.pad(x, pad), np.pad(y, pad)
        for ax in (1, 2, 3):
            if r.rand() < .5:
                x, y = np.flip(x, ax), np.flip(y, ax)
        gain, bias = r.uniform(.9, 1.1, (4, 1, 1, 1)), r.uniform(-.1, .1, (4, 1, 1, 1))
        x = np.where(x != 0, x * gain + bias, 0).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(y.copy())


def loss_fn(logit, y):
    p = torch.sigmoid(logit); dims = (2, 3, 4)
    dice = 1 - (2 * (p * y).sum(dims) + 1) / (p.sum(dims) + y.sum(dims) + 1)
    return F.binary_cross_entropy_with_logits(logit, y) + dice.mean()


def load_case(folder, name):
    img = np.load(f"{folder}/{name}_img.npy").astype(np.float32)
    return img, np.any(img != 0, axis=0), region_masks(np.load(f"{folder}/{name}_seg.npy"))


def validate(model, folder, names, tta=False, post=None):
    """Mean Dice per region over whole volumes, in REGIONS order."""
    model.eval(); rows = []
    for n in names:
        img, brain, ref = load_case(folder, n)
        pred = regions_from_probabilities(region_probabilities(model, img, tta), brain, post)
        rows.append([overlap_metrics(a, b)["dice"] for a, b in zip(pred, ref)])
    return np.mean(rows, 0)


def tune_post(model, folder, names):
    """Threshold per region and minimum ET size, chosen on the validation patients with flip averaging."""
    grid = [.3, .4, .5, .6, .7]; sizes = [0, 50, 100, 200, 500]
    dice = np.zeros((len(names), 3, len(grid))); et = np.zeros((len(names), len(grid), len(sizes)))
    model.eval()
    for k, n in enumerate(names):
        img, brain, ref = load_case(folder, n); prob = region_probabilities(model, img, True)
        for g, t in enumerate(grid):
            for c in range(3):
                m = (prob[c] > t) & brain; dice[k, c, g] = overlap_metrics(m, ref[c])["dice"]
            m_et = (prob[2] > t) & brain
            for s, size in enumerate(sizes):
                et[k, g, s] = overlap_metrics(m_et if m_et.sum() >= size else np.zeros_like(m_et), ref[2])["dice"]
    pick = lambda d: max(range(len(d)), key=lambda g: (round(d[g], 4), -abs(grid[g] - .5)))
    th = [grid[pick(dice[:, c].mean(0))] for c in (0, 1)]
    e = et.mean(0); g, s = max(np.ndindex(*e.shape), key=lambda k: (round(e[k], 4), -abs(grid[k[0]] - .5), -k[1]))
    return {"threshold": [*th, grid[g]], "min_et": sizes[s]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="work3d"); ap.add_argument("--out", default="runs3d")
    ap.add_argument("--weights", default=os.path.join(MODEL_DIR, "pretrained_segresnet_brats.pt"))
    ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--patch", type=int, default=128)
    ap.add_argument("--batch", type=int, default=1); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--ema", type=float, default=0.998); ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args(); assert args.patch % 8 == 0, "--patch must be a multiple of 8"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True); torch.manual_seed(42)
    with open(os.path.join(args.data, "split.json")) as f:
        split = json.load(f)
    train, val = split["train"], split["val"]
    assert not (set(train) | set(val)) & set(split["test"]) and not set(train) & set(val), "patient leakage"
    model = load_volume_model(args.weights).to(device); ema = copy.deepcopy(model)
    data = Patches(args.data, train, args.patch, 42)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    per_epoch = max(1, len(train) // args.batch)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * per_epoch)
    use_amp = device == "cuda" and "GTX 16" not in torch.cuda.get_device_name(0)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    config = {k: v for k, v in vars(args).items() if k in ("epochs", "patch", "batch", "lr", "ema")} | {"train": train}
    best_path, last = os.path.join(args.out, "best.pt"), os.path.join(args.out, "last.pt")

    def save_best(ep, d):
        torch.save({"model": {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}, "epoch": ep,
                    "val_dice": dict(zip(REGIONS, map(float, d))), "source": "MONAI brats_mri_segmentation 0.4.0"},
                   best_path)

    if os.path.isfile(last):
        c = torch.load(last, map_location="cpu", weights_only=True)
        if c["config"] != config:
            sys.exit(f"{last} was made with different settings. Use another --out or delete that folder.")
        model.load_state_dict(c["model"]); ema.load_state_dict(c["ema"]); opt.load_state_dict(c["opt"])
        sch.load_state_dict(c["sch"]); scaler.load_state_dict(c["scaler"])
        start, best, hist, step = c["epoch"], c["best"], c["hist"], c["step"]
    else:
        d = validate(ema, args.data, val); best, start, step = float(d.mean()), 0, 0
        hist = [{"epoch": 0, "loss": None, **dict(zip(REGIONS, map(float, d))), "mean": best}]
        save_best(0, d); print("pretrained", hist[0], flush=True)
    for ep in range(start, args.epochs):
        t = time.time(); model.train(); data.epoch = ep; losses = []
        loader = torch.utils.data.DataLoader(data, args.batch, shuffle=True, drop_last=len(train) >= args.batch,
                                             num_workers=args.workers, generator=torch.Generator().manual_seed(ep))
        for x, y in loader:
            x, y = x.to(device), y.to(device); opt.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.float16, enabled=use_amp):
                o = model(x)
            loss = loss_fn(o.float(), y); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); scaler.step(opt); scaler.update(); sch.step()
            step += 1; update_ema(ema, model, step + 50, args.ema); losses.append(loss.item())
        d = validate(ema, args.data, val); m = float(d.mean())
        hist.append({"epoch": ep + 1, "loss": float(np.mean(losses)), **dict(zip(REGIONS, map(float, d))), "mean": m,
                     "seconds": round(time.time() - t)})
        print(json.dumps(hist[-1]), flush=True)
        if m > best:
            best = m; save_best(ep + 1, d)
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": ep + 1, "best": best, "hist": hist, "step": step,
                    "config": config}, last + ".tmp"); os.replace(last + ".tmp", last)
        with open(os.path.join(args.out, "history.json"), "w") as f:
            json.dump(hist, f, indent=1)
    c = torch.load(best_path, map_location="cpu", weights_only=True); ema.load_state_dict(c["model"])
    c["post"] = tune_post(ema, args.data, val); torch.save(c, best_path)
    final = validate(ema, args.data, val, True, c["post"])
    print(f"DONE best epoch {c['epoch']}, {c['post']}, validation Dice {dict(zip(REGIONS, final.round(4).tolist()))}")
    if c["epoch"] == 0:
        print("Fine-tuning did not beat the pretrained model on validation, so best.pt holds the pretrained weights.")


if __name__ == "__main__":
    main()
