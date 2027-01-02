"""Draws the system, method and architecture diagrams. Usage: python documentation/diagrams/make_diagrams.py"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = os.path.dirname(os.path.abspath(__file__))
TEAL, NAVY, ORANGE, PALE, WHITE = "#0f7c7c", "#1b2a4a", "#eb6834", "#edf1f7", "#ffffff"
plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]


def canvas(w, h):
    fig = plt.figure(figsize=(w / 200, h / 200), dpi=200, facecolor="white"); ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.axis("off"); return fig, ax


def box(ax, x, y, w, h, text, fill=WHITE, size=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=8", fc=fill, ec=NAVY, lw=1.1, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, zorder=3, linespacing=1.25,
            color=NAVY if fill in (WHITE, PALE) else "white")


def arrow(ax, a, b, col=NAVY, dash=False):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="->", color=col, lw=1.3, ls="--" if dash else "-", shrinkA=0, shrinkB=0), zorder=1)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=200); plt.close(fig)


fig, ax = canvas(1510, 823)
box(ax, 395, 25, 720, 80, "User → Streamlit interface: upload, preview", PALE)
box(ax, 395, 150, 720, 80, "Input validation (format, shape, alignment)", PALE)
arrow(ax, (755, 105), (755, 148))
for x, rows in ((40, ("TIFF/PNG slice, or\nT1 + FLAIR + T1ce NIfTI", "Per-slice z-score\n256×256 input",
                      "U-Net / Attention U-Net /\nResidual Attention U-Net\n(trained in this project)", TEAL)),
                (930, ("FLAIR + T1 + T1ce + T2\nNIfTI (1 mm, skull-stripped)", "Reorient, brain crop\nz-score per modality",
                       "3D SegResNet\n(pretrained by MONAI,\nfine-tuned in this project)", ORANGE))):
    c = x + 270
    arrow(ax, (560 if x < 500 else 950, 230), (c, 282))
    box(ax, x, 285, 540, 95, rows[0]); box(ax, x, 420, 540, 95, rows[1], PALE); box(ax, x, 555, 540, 125, rows[2], rows[3])
    arrow(ax, (c, 380), (c, 418)); arrow(ax, (c, 515), (c, 553)); arrow(ax, (c, 680), (470 if x < 500 else 1040, 723))
box(ax, 400, 725, 710, 78, "Mask, overlay, views, volume, download", NAVY)
save(fig, "system.png")

fig, ax = canvas(1408, 619)
top = ("TCGA-LGG\n110 patients\n3,929 slices", "Patient-level split\n77 train / 11 val\n22 test", "Z-score per slice\n256×256", "Augmentation\nflip, affine, elastic,\nintensity")
low = ("Streamlit\napplication", "Test on 22\nunseen patients", "Moving average of\nthe weights after\nthe last epoch", "Train 3 models\nImageNet encoder\n40 epochs")
for i in range(4):
    x = 30 + i * 345
    box(ax, x, 50, 290, 180, top[i], TEAL); box(ax, x, 380, 290, 180, low[i], NAVY)
    if i < 3:
        arrow(ax, (x + 290, 140), (x + 343, 140)); arrow(ax, (x + 345, 470), (x + 292, 470))
arrow(ax, (1210, 230), (1210, 378)); save(fig, "method.png")

ENC = ("Stem\n64 ch, 128×128", "Layer 1\n64 ch, 64×64", "Layer 2\n128 ch, 32×32", "Layer 3\n256 ch, 16×16")
DEC = ("Decoder 1\n64 ch, 128×128", "Decoder 2\n64 ch, 64×64", "Decoder 3\n128 ch, 32×32", "Decoder 4\n256 ch, 16×16")
for name, gate, note in (("unet", False, "Decoder block = 2 × (Conv-BN-ReLU)."), ("attention_unet", True, "Decoder block = 2 × (Conv-BN-ReLU)."),
                         ("res_attention_unet", True, "Decoder block = residual block. Deep supervision: auxiliary heads on decoders 1 and 2 (training only).")):
    fig, ax = canvas(1510, 958)
    box(ax, 40, 15, 300, 62, "Input 3 × 256 × 256"); arrow(ax, (190, 77), (190, 108))
    box(ax, 1085, 15, 385, 75, "Upsample, 32 ch, 256×256\n1×1 conv → mask logits", size=8.5); arrow(ax, (1300, 110), (1300, 92))
    for i in range(4):
        y, xe, xd = 110 + i * 158, 40 + i * 100, 1170 - i * 100
        box(ax, xe, y, 300, 96, ENC[i], TEAL); box(ax, xd, y, 300, 96, DEC[i], PALE)
        if gate:
            box(ax, 690, y + 14, 130, 68, "Attention\ngate", ORANGE, 8)
            arrow(ax, (xe + 300, y + 48), (688, y + 48)); arrow(ax, (820, y + 48), (xd - 2, y + 48))
            arrow(ax, (xd, y + 84), (790, y + 84), ORANGE, True)
        else:
            arrow(ax, (xe + 300, y + 48), (xd - 2, y + 48))
        if i < 3:
            arrow(ax, (xe + 130, y + 96), (xe + 200, y + 156)); arrow(ax, (xd + 100, y + 158), (xd + 170, y + 98))
    box(ax, 590, 742, 330, 96, "Layer 4 (bottleneck)\n512 ch, 8×8", NAVY)
    arrow(ax, (490, 680), (588, 775)); arrow(ax, (920, 775), (1020, 682))
    ax.text(755, 895, "Green and navy: ResNet-34 encoder with ImageNet weights. Solid skip = concatenation; transposed convolution up.\n" + note,
            ha="center", va="center", fontsize=7.5, color="#444", linespacing=1.4)
    save(fig, f"{name}_architecture.png")
