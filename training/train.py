"""Train one 2D model on the TCGA-LGG dataset (patient-level split). Resumable.

Usage: python training/train.py --model attention_unet --data work/lgg.npz --split training/split.json
"""
import argparse, json, os, random, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.architecture import build_slice_model
from utils.preprocessing import prepare_slice, INPUT_SIZE

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--data", required=True)
ap.add_argument("--split", required=True); ap.add_argument("--out", default="runs")
ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--width", type=int, default=24); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()
torch.set_num_threads(2)
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
out = os.path.join(args.out, args.model); os.makedirs(out, exist_ok=True)

d = np.load(args.data, allow_pickle=False)
split = json.load(open(args.split)); names = d["names"].tolist(); P = d["P"]
assert not (set(split["train"]) & set(split["val"])) and not (set(split["train"]) & set(split["test"])) \
    and not (set(split["val"]) & set(split["test"])), "patient leakage between splits"
X, Y = d["X"], d["Y"]

def load(part):
    idx = np.where(np.isin(P, [names.index(n) for n in split[part]]))[0]
    x = torch.stack([prepare_slice(X[i]) for i in idx])
    y = F.interpolate(torch.from_numpy(Y[idx]).float()[:, None], size=(INPUT_SIZE,) * 2, mode="nearest")
    return x, y, P[idx]

xtr, ytr, _ = load("train"); xva, yva, pva = load("val"); del d, X, Y
pos = torch.where(ytr.sum((1, 2, 3)) > 0)[0]; neg = torch.where(ytr.sum((1, 2, 3)) == 0)[0]

def augment(x, y):
    """Random flip, rotation (+-20 deg), scale (0.85-1.15), shift, and intensity jitter."""
    b = x.shape[0]
    ang = (torch.rand(b) * 40 - 20) * np.pi / 180; s = 1 + (torch.rand(b) * .3 - .15)
    flip = torch.where(torch.rand(b) < .5, -1.0, 1.0)
    th = torch.zeros(b, 2, 3)
    th[:, 0, 0] = torch.cos(ang) * s * flip; th[:, 0, 1] = -torch.sin(ang) * s
    th[:, 1, 0] = torch.sin(ang) * s * flip; th[:, 1, 1] = torch.cos(ang) * s
    th[:, :, 2] = torch.rand(b, 2) * .2 - .1
    g = F.affine_grid(th, x.shape, align_corners=False)
    fg = (x != 0).float()
    x = F.grid_sample(x, g, align_corners=False); y = F.grid_sample(y, g, mode="nearest", align_corners=False)
    fg = F.grid_sample(fg, g, mode="nearest", align_corners=False)
    x = x * (1 + (torch.rand(b, x.shape[1], 1, 1) * .3 - .15)) + (torch.rand(b, x.shape[1], 1, 1) * .3 - .15)
    return x * fg, y

def loss_one(logit, y):
    p = torch.sigmoid(logit)
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return F.binary_cross_entropy_with_logits(logit, y) + dice

def loss_fn(out_, y):
    if not isinstance(out_, list):
        return loss_one(out_.float(), y)
    total = 0
    for o, w in zip(out_, (1.0, 0.5, 0.25)):
        total = total + w * loss_one(o.float(), F.interpolate(y, size=o.shape[-2:], mode="nearest"))
    return total / 1.75

@torch.no_grad()
def validate(model):
    """Mean per-patient volumetric Dice at network resolution."""
    model.eval(); pred = []
    for i in range(0, len(xva), 32):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            pred.append((model(xva[i:i + 32].contiguous(memory_format=torch.channels_last)).float() > 0).float())
    pred = torch.cat(pred); scores = []
    for p in np.unique(pva):
        m = torch.from_numpy(pva == p)
        a, b = pred[m], yva[m]
        scores.append(float((2 * (a * b).sum() + 1e-6) / (a.sum() + b.sum() + 1e-6)))
    model.train(); return float(np.mean(scores))

model = build_slice_model(args.model, args.width).to(memory_format=torch.channels_last)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
per_epoch = 2 * len(pos) // args.batch
sch = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * per_epoch, pct_start=.1)
start, best, hist = 0, -1.0, []
if os.path.exists(f"{out}/last.pt"):
    c = torch.load(f"{out}/last.pt", weights_only=False)
    model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sch.load_state_dict(c["sch"])
    start, best, hist = c["epoch"], c["best"], c["hist"]; torch.set_rng_state(c["rng"])

for ep in range(start, args.epochs):
    t = time.time(); model.train()
    # balanced epoch: every tumour slice once + the same number of random tumour-free slices
    order = torch.cat([pos, neg[torch.randperm(len(neg))[:len(pos)]]])
    order = order[torch.randperm(len(order))]; losses = []
    for k in range(per_epoch):
        i = order[k * args.batch:(k + 1) * args.batch]
        x, y = augment(xtr[i], ytr[i])
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            o = model(x.contiguous(memory_format=torch.channels_last))
        loss = loss_fn(o, y); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); sch.step(); losses.append(loss.item())
    vd = validate(model)
    hist.append({"epoch": ep + 1, "train_loss": float(np.mean(losses)), "val_dice": vd, "seconds": time.time() - t})
    print(json.dumps(hist[-1]), flush=True)
    if vd > best:
        best = vd
        torch.save({"model_name": args.model, "width": args.width, "epoch": ep + 1, "val_dice": vd, "seed": args.seed,
                    "state_dict": {k: v.contiguous().clone() for k, v in model.state_dict().items()}}, f"{out}/best.pth")
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(), "epoch": ep + 1,
                "best": best, "hist": hist, "rng": torch.get_rng_state()}, f"{out}/last.pt.tmp")
    os.replace(f"{out}/last.pt.tmp", f"{out}/last.pt")
    json.dump(hist, open(f"{out}/history.json", "w"), indent=1)
print("DONE", args.model, best)
