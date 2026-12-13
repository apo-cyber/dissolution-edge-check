"""Fig. 1 of the paper (DT version): the marketed products of two specifications (nihs_case.py; 10 products from version 1.0.1).
Top: predicted Cmax relative to the target (Orange Book curve) by product, with the range between the stretched-target
edges of the public limits (gray); filled markers: within 6 points of a stretched copy of the target at every sampling
time, open: not; crosses with bars: Cmax of the closest stretched copy +/- L*eps (Proposition 2).
Bottom: eps against |Cmax - Cmax of the closest stretched copy|, with the bound L*eps.
Writes ../figures/dt/Fig1.png (PAPERF_FIG_STYLE=dt) or ../figures/fig_marketed.png."""
import os, io, contextlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
DT = os.environ.get("PAPERF_FIG_STYLE") in ("dt", "aapsj")
AJ = os.environ.get("PAPERF_FIG_STYLE") == "aapsj"   # AAPS J (2026-12-13): the DT layout, saved as ../figures/aapsj/Fig4.png at 1200 dpi (line art, audit r28 S10)
if DT:
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10})
import nihs_case

with contextlib.redirect_stdout(io.StringIO()):
    rows = nihs_case.run()
short = {"disopyramide ER tab": "disopyramide", "valproate ER tab A": "valproate"}   # diltiazem products left out (1.0.1)
fig, ax = plt.subplots(2, 1, figsize=(5, 6.6)) if DT else plt.subplots(1, 2, figsize=(11, 4.2))
x = 0; ticks, labs = [], []
mk = {"disopyramide ER tab": "o", "valproate ER tab A": "s"}
for name in short:
    rs = [r for r in rows if r[0] == name]
    lo, hi = rs[0][11][0], rs[0][11][1]
    ax[0].fill_between([x + 0.5, x + len(rs) + 0.5], lo, hi, color="0.85", lw=0)
    for r in rs:
        x += 1
        close = r[3] <= 0.06
        ax[0].errorbar(x + 0.18, r[9], yerr=r[10] * r[3], fmt="x", color="0.45", ms=5, lw=0.8, capsize=2)
        ax[0].plot(x, r[2], mk[name], ms=7, mfc="k" if close else "white", mec="k")
        ticks.append(x); labs.append(r[1].replace("No.", ""))
    ax[0].text(x - len(rs) / 2 + 0.5, 1.47, short[name], ha="center", fontsize=9 if DT else 8)
    x += 1
for v in (0.8, 1.25):
    ax[0].axhline(v, ls=":", color="k", lw=0.8)
ax[0].set_xticks(ticks); ax[0].set_xticklabels(labs); ax[0].set_xlim(0.3, x - 0.3); ax[0].set_ylim(0.5, 1.55)
ax[0].set_xlabel("product (1: originator)"); ax[0].set_ylabel("Cmax relative to target")
for name in short:
    rs = [r for r in rows if r[0] == name]
    e = np.array([100 * r[3] for r in rs]); d = np.array([abs(r[7]) for r in rs])
    close = e <= 6
    ax[1].plot(e[close], d[close], mk[name], ms=7, mfc="k", mec="k", ls="none", label=short[name])
    ax[1].plot(e[~close], d[~close], mk[name], ms=7, mfc="white", mec="k", ls="none")
Ls = [r[10] for r in rows]; ee = np.linspace(0, 11, 50)
ax[1].fill_between(ee, min(Ls) * ee / 100, max(Ls) * ee / 100, color="0.6", lw=0)
ax[1].plot(ee, min(Ls) * ee / 100, color="0.4", lw=0.8, label=f"bound L·ε (L = {min(Ls):.1f}–{max(Ls):.1f})")
ax[1].set_xlim(0, 11); ax[1].set_ylim(0, 0.38)
ax[1].set_xlabel("ε, distance from the closest stretched copy (points)")
ax[1].set_ylabel("|Cmax − Cmax of the copy|")
ax[1].legend(loc="upper left", fontsize=9 if DT else 8, frameon=False)
fig.tight_layout()
if DT:
    d = "../figures/aapsj" if AJ else "../figures/dt"
    os.makedirs(d, exist_ok=True); fig.savefig(d + ("/Fig4.png" if AJ else "/Fig1.png"), dpi=1200 if AJ else 300)
else:
    fig.savefig("../figures/fig_marketed.png", dpi=300)
