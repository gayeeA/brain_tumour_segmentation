"""Train one 2D model with an ImageNet-pretrained encoder on TCGA-LGG (patient-level split). Resumable, needs a GPU.

Usage: python training/train_pretrained.py --model unet --data work/lgg.npz --split training/split.json --out runs_pre
The weights kept are the moving average after the last epoch. Validation is only monitored: with 11 patients its
best epoch is mostly noise. Test patients are never loaded here.
"""
import argparse, copy, json, os, struct, sys, time, zipfile
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.pretrained_encoder import PRETRAINED_MODELS, PretrainedUNet


def npz_memmap(path, name):
    """Map one array of an uncompressed .npz (np.savez) without reading it into memory."""
    with zipfile.ZipFile(path) as z:
        info = z.getinfo(name + ".npy")
        assert info.compress_type == zipfile.ZIP_STORED, "the .npz must be uncompressed"
    with open(path, "rb") as f:
        f.seek(info.header_offset + 26); a, b = struct.unpack("<HH", f.read(4))
        f.seek(info.header_offset + 30 + a + b)
        read = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}
        shape, fortran, dtype = read[np.lib.format.read_magic(f)](f)
        return np.memmap(path, dtype, "r", f.tell(), shape, "F" if fortran else "C")


def normalise(x):
    """Same as utils.preprocessing.normalize_channels, for a uint8 batch (B, 3, H, W)."""
    x = x.float(); fg = (x != 0).float(); n = fg.sum((2, 3), keepdim=True).clamp(min=1)
    mean = (x * fg).sum((2, 3), keepdim=True) / n
    std = (((x - mean) * fg) ** 2).sum((2, 3), keepdim=True).div(n).sqrt()
    return (x - mean) / (std + 1e-6) * fg, fg


def augment(x, fg, y):
    """Flip, rotation, scale, shift; gamma, gain/offset, blur, noise; a sequence replaced by FLAIR."""
    b, dev = len(x), x.device; r = lambda *s: torch.rand(*s, device=dev)
    # in TCGA-LGG a missing T1 or T1ce is stored as a copy of FLAIR, so the network must cope with that
    for c in (0, 2):
        m = r(b) < .1; x[m, c] = x[m, 1]; fg[m, c] = fg[m, 1]
    ang = (r(b) * 50 - 25) * np.pi / 180; s = torch.exp((r(b) * 2 - 1) * .22); flip = torch.where(r(b) < .5, -1., 1.)
    th = torch.zeros(b, 2, 3, device=dev)
    th[:, 0, 0] = torch.cos(ang) * s * flip; th[:, 0, 1] = -torch.sin(ang) * s
    th[:, 1, 0] = torch.sin(ang) * s * flip; th[:, 1, 1] = torch.cos(ang) * s
    th[:, :, 2] = r(b, 2) * .2 - .1
    g = F.affine_grid(th, x.shape, align_corners=False)
    # smooth elastic deformation on half of the images
    d = F.interpolate(torch.randn(b, 2, 6, 6, device=dev), x.shape[2:], mode="bicubic", align_corners=False)
    g = g + (d * .025 * (r(b, 1, 1, 1) < .5)).permute(0, 2, 3, 1)
    x = F.grid_sample(x, g, align_corners=False); fg = F.grid_sample(fg, g, mode="nearest", align_corners=False)
    y = (F.grid_sample(y, g, align_corners=False) > .5).float()
    lo, hi = x.amin((2, 3), keepdim=True), x.amax((2, 3), keepdim=True)
    u = ((x - lo) / (hi - lo + 1e-6)).clamp(0, 1)
    gamma = torch.exp((r(b, 3, 1, 1) * 2 - 1) * .35)
    x = torch.where(r(b, 1, 1, 1) < .5, u ** gamma * (hi - lo) + lo, x)
    x = x * (r(b, 3, 1, 1) * .5 + .75) + (r(b, 3, 1, 1) * .6 - .3)
    blur = F.avg_pool2d(x, 3, 1, 1); x = torch.where(r(b, 1, 1, 1) < .2, blur, x)
    x = x + torch.randn_like(x) * .1 * r(b, 1, 1, 1) * (r(b, 1, 1, 1) < .3)
    return x * fg, y


def loss_one(logit, y):
    p = torch.sigmoid(logit)
    return F.binary_cross_entropy_with_logits(logit, y) + 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)


def loss_fn(out, y):
    if not isinstance(out, list):
        return loss_one(out, y)
    return sum(w * loss_one(o, (F.interpolate(y, o.shape[-2:], mode="area") >= .5).float())
               for o, w in zip(out, (1., .5, .25))) / 1.75


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(PRETRAINED_MODELS)); ap.add_argument("--data", required=True)
    ap.add_argument("--split", required=True); ap.add_argument("--out", default="runs_pre")
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, help="stop early, to check speed and memory"); args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed); torch.backends.cudnn.benchmark = True
    out = os.path.join(args.out, args.model); os.makedirs(out, exist_ok=True)
    d = np.load(args.data); P, names = d["P"], d["names"].tolist(); X, Y = npz_memmap(args.data, "X"), npz_memmap(args.data, "Y")
    with open(args.split) as f:
        split = json.load(f)
    parts = {k: set(v) for k, v in split.items()}
    assert not (parts["train"] & parts["val"] or parts["train"] & parts["test"] or parts["val"] & parts["test"])

    def rows(part):
        return np.where(np.isin(P, [names.index(n) for n in split[part]]))[0]

    def batch(idx):                                   # read from disk: keeps RAM and GPU memory free
        return (torch.from_numpy(np.asarray(X[idx])).to(dev), torch.from_numpy(np.asarray(Y[idx]))[:, None].to(dev))

    tr, va = rows("train"), rows("val"); pva = P[va]
    has = np.concatenate([Y[tr[i:i + 64]].any((1, 2)) for i in range(0, len(tr), 64)])
    pos, neg = torch.from_numpy(tr[has]), torch.from_numpy(tr[~has])
    model = PretrainedUNet(**PRETRAINED_MODELS[args.model]); model.encoder.load_imagenet(); model.to(dev)
    ema = copy.deepcopy(model).eval()
    enc = list(model.encoder.parameters()); ids = {id(p) for p in enc}
    opt = torch.optim.AdamW([{"params": enc, "lr": args.lr * .4},
                             {"params": [p for p in model.parameters() if id(p) not in ids], "lr": args.lr}],
                            weight_decay=1e-2)
    per_epoch = 2 * len(pos) // args.batch
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [args.lr * .4, args.lr], total_steps=args.epochs * per_epoch,
                                              pct_start=.1)
    start, hist, step, last = 0, [], 0, f"{out}/last.pt"
    if os.path.exists(last):
        c = torch.load(last, map_location="cpu", weights_only=True)
        for k, o in (("model", model), ("ema", ema), ("opt", opt), ("sch", sch)):
            o.load_state_dict(c[k])
        start, hist, step = c["epoch"], c["hist"], c["step"]; torch.manual_seed(args.seed + start)

    @torch.no_grad()
    def validate():
        pred, ref, s = [], [], {}
        for i in range(0, len(va), 16):
            x, y = batch(va[i:i + 16]); pred.append((ema(normalise(x)[0]) > 0).cpu()); ref.append(y.bool().cpu())
        pred, ref = torch.cat(pred), torch.cat(ref)
        for p in np.unique(pva):
            m = torch.from_numpy(pva == p); a, b = pred[m], ref[m]
            s[names[p]] = float(2 * (a & b).sum() / (a.sum() + b.sum()).clamp(min=1))
        return s

    print(f"{args.model} on {dev}: {len(tr)} slices, {len(pos)} with tumour, {per_epoch} steps per epoch", flush=True)
    for ep in range(start, args.epochs):
        t = time.time(); model.train(); tot = torch.zeros((), device=dev)
        order = torch.cat([pos, neg[torch.randperm(len(neg))[:len(pos)]]]); order = order[torch.randperm(len(order))]
        for k in range(per_epoch):
            x, y = batch(np.sort(order[k * args.batch:(k + 1) * args.batch].numpy()))
            x, y = augment(*normalise(x), y.float())
            opt.zero_grad(set_to_none=True); loss = loss_fn(model(x), y); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.); opt.step(); sch.step(); step += 1
            dec = min(.998, (1 + step) / (10 + step))
            with torch.no_grad():
                for a, b in zip(ema.state_dict().values(), model.state_dict().values()):
                    a.lerp_(b, 1 - dec) if a.dtype.is_floating_point else a.copy_(b)
            tot += loss.detach()
            if args.max_steps and step >= args.max_steps:
                float(tot); sec = (time.time() - t) / step; s = validate(); mem = torch.cuda.max_memory_reserved() / 1e9 if dev == "cuda" else 0
                print(f"check: {sec:.3f} s/step, loss {float(tot) / step:.3f}, peak {mem:.2f} GB, "
                      f"val {np.mean(list(s.values())):.3f}"); return
        row = {"epoch": ep + 1, "train_loss": float(tot) / per_epoch}
        if (ep + 1) % 4 == 0 or ep + 1 == args.epochs:
            scores = validate(); row["val_dice"] = float(np.mean(list(scores.values())))
        row["seconds"] = round(time.time() - t, 1); hist.append(row); print(json.dumps(row), flush=True)
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "sch": sch.state_dict(), "epoch": ep + 1, "step": step, "hist": hist}, last + ".tmp")
        os.replace(last + ".tmp", last)
        with open(f"{out}/history.json", "w") as f:
            json.dump(hist, f, indent=1)
    scores = validate(); vd = float(np.mean(list(scores.values())))
    # convolution weights in half precision: half the file size
    state = {k: (v.half() if v.dtype.is_floating_point and v.ndim > 1 else v).cpu() for k, v in ema.state_dict().items()}
    torch.save({"model_name": args.model, "encoder": "resnet34", "size": 256, "epoch": args.epochs, "val_dice": vd,
                "seed": args.seed, "val_patients": scores, "state_dict": state}, f"{out}/best.pth")
    print("DONE", args.model, round(vd, 4), flush=True)


if __name__ == "__main__":
    main()
