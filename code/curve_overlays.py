"""Overlay the originator curves used in the paper (reference_curves.py) on the Orange Book figures reprinted in the
NIHS bluebook PDFs, for the author's visual check. Calibration as used for reading the curves (Online Resource 1 of
the paper): 0 % at the x-axis row, 100 % at the top of the y-axis,
14 sampling times (0, 15, 30, 60, 90, 120 min, 3, 4, 5, 6, 8, 10, 12, 24 h) equally spaced from the y-axis (0) to the
right end of the x-axis (24 h). Usage: python3 -I curve_overlays.py <folder with img/<pdf>/i-00k.png>.
Writes <product>.png to the folder set in the savefig call (not committed: the figures belong to the source)."""
import sys, numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reference_curves import REFERENCE_CURVES as R

ROOT = sys.argv[1]
ITEMS = [("bezafibrate_sr_200mg", "o_Bezafibrate_Srt_01", 0, 11, "pH 7.2 (thin solid)"),
         ("diclofenac_sr_cap_37_5mg", "o_Diclofenac_Src_01", 0, 6, "pH 6.8 (thin solid, upper)"),
         ("nifedipine_l_20mg", "o_Nifedipine_Srt_L_01", 1, 9, "water (thick solid), lower panel 20 mg"),
         ("propranolol_sr_cap_60mg", "o_Propranolol_Src_01", 0, 4, "water (thick solid, lowest)"),
         ("disopyramide_sr_150mg", "o_Disopyramide_Srt_01", 0, 6, "water (thick solid)"),
         ("diltiazem_sr_cap_100mg", "o_Diltiazem_Src_01", 0, 5, "water (thin solid, lowest), upper panel 100 mg"),
         ("valproate_sr_a_200mg", "o_Valproate_Srt_01", 1, 4, "water (grey double line), lower panel 200 mg"),
         ("theophylline_sr3_unicon_200", "o_Theophylline_Srt_01", 1, 4, "water (thick black solid), lower panel 200 mg")]
CAL = {"bezafibrate_sr_200mg": (656, 257, 73, 1003), "diclofenac_sr_cap_37_5mg": (583, 195, 52, 876),
       "nifedipine_l_20mg": (563, 225, 61, 851), "propranolol_sr_cap_60mg": (575, 260, 48, 869),
       "disopyramide_sr_150mg": (678, 235, 46, 988), "diltiazem_sr_cap_100mg": (596, 218, 56, 862),
       "valproate_sr_a_200mg": (543, 189, 38, 789), "theophylline_sr3_unicon_200": (530, 177, 48, 791)}
TIMES = [0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 24]

def runs(v, gap=25):
    """runs of True, merging gaps shorter than `gap` pixels (scanned axes are broken in places)."""
    r = _runs(v); out = []
    for a, b in r:
        if out and a - out[-1][1] <= gap: out[-1] = (out[-1][0], b)
        else: out.append((a, b))
    return out

def _runs(v):
    out = []; start = None
    for i, x in enumerate(v):
        if x and start is None: start = i
        if not x and start is not None: out.append((start, i - 1)); start = None
    if start is not None: out.append((start, len(v) - 1))
    return out

for key, pdf, k, page, line in ITEMS:
    im = np.asarray(Image.open(f"{ROOT}/img/{pdf}/i-00{k}.png").convert("L")).astype(int)
    H, W = im.shape; dark = im < 140
    # axis positions (pixels of the embedded image), found from the axis lines and checked by eye on each overlay;
    # the scanned axes are broken in places, so they are fixed here rather than detected each time
    y0, y100, x0, x24 = CAL[key]
    xs = {t: x0 + i * (x24 - x0) / 13 for i, t in enumerate(TIMES)}
    pts = [(t, v) for t, v in R[key] if t in xs]
    fig, ax = plt.subplots(figsize=(W / 100, H / 100), dpi=150)
    ax.imshow(im, cmap="gray", vmin=0, vmax=255); ax.set_axis_off()
    for t, v in pts:
        x = xs[t]; y = y0 - v * (y0 - y100)
        ax.plot(x, y, "o", ms=5, mfc="none", mec="red", mew=1.0)
        ax.annotate(f"{100 * v:.1f}", (x, y), xytext=(4, -10), textcoords="offset points", color="red", fontsize=6)
    for g in range(0, 101, 10):
        ax.plot([x0 - 6, x0], [y0 - g / 100 * (y0 - y100)] * 2, color="blue", lw=0.6)
    ax.set_title(f"{key}: page {page}, curve = {line}; red circles = values used in the paper", fontsize=7)
    fig.savefig(f"../docs/submission/curve-overlays/{key}.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"{key}: image {W}x{H}, x-axis row {y0}, y-axis col {x0}, 100 % at row {y100}, 24 h at col {x24}")
