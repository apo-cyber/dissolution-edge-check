"""Graphical abstract of the AAPS J version (schematic; no results, as the journal asks).
Left: a three-point specification (gray bars), its two edges (dashed), a lot that is a time-stretched copy of the target
(between the edges) and a lot that meets the same limits but releases in steps inside the gaps.
Right: their predicted plasma profiles: the stepwise lot exceeds both edges.
Bottom row of the figure: the three steps (state the premise, check it against profile data, compute the worst lot).
Illustrative curves only (first-order target, ka 1.5 /h, ke 0.12 /h). Writes ../figures/aapsj/GraphicalAbstract.png."""
import os, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from spec_range import g
plt.rcParams.update({"font.size": 11})
t = np.linspace(0, 30, 3001)
F = lambda th: 1 - np.exp(-t / (6 * th))
edges = (F(0.75), F(1.35)); lot = F(1.0)
ts = np.array([3, 8, 18]); lim = [(F(1.35)[300], F(0.75)[300]), (F(1.35)[800], F(0.75)[800]), (F(1.35)[1800], F(0.75)[1800])]
step = np.select([t < 2.95, t < 7.95, t < 17.95, t < 25], [0, lim[0][1], lim[1][1], lim[2][0]], 1.0)   # held back, then released just before each time point
ka, ke = 1.5, 0.12
conc = lambda Fp: np.convolve(np.diff(np.r_[0, Fp]), g(t, ka, ke))[:len(t)]
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for (tj, (lo, hi)) in zip(ts, lim):
    ax[0].plot([tj, tj], [100 * lo, 100 * hi], color="k", lw=8, alpha=0.2, solid_capstyle="butt")
ax[0].plot(t, 100 * edges[0], "k--", lw=1.2, label="edges")
ax[0].plot(t, 100 * edges[1], "k--", lw=1.2)
ax[0].plot(t, 100 * lot, color="C0", lw=2, label="stretched copy of the target")
ax[0].plot(t, 100 * step, color="C3", lw=2, label="same limits, release in steps")
ax[0].set_xlabel("time"); ax[0].set_ylabel("dissolved (%)"); ax[0].set_xticks([]); ax[0].set_ylim(0, 105)
ax[0].set_title("which lots does the specification admit?")
ax[0].legend(loc="lower right", fontsize=9, frameon=False)
cr = conc(lot).max()
ax[1].plot(t, conc(edges[0]) / cr, "k--", lw=1.2); ax[1].plot(t, conc(edges[1]) / cr, "k--", lw=1.2)
ax[1].plot(t, conc(lot) / cr, color="C0", lw=2); ax[1].plot(t, conc(step) / cr, color="C3", lw=2)
ax[1].set_xlabel("time"); ax[1].set_ylabel("predicted concentration"); ax[1].set_xticks([]); ax[1].set_yticks([])
ax[1].set_title("do the edges speak for them?")
fig.text(0.5, 0.01, "1  state the shape premise     2  check it against profile data     3  compute the worst admitted lot",
         ha="center", fontsize=11, fontweight="bold")
fig.tight_layout(rect=(0, 0.07, 1, 1))
os.makedirs("../figures/aapsj", exist_ok=True); fig.savefig("../figures/aapsj/GraphicalAbstract.png", dpi=1200)
print("step lot inside limits:", [lo - 1e-9 <= np.interp(tj, t, step) <= hi + 1e-9 for tj, (lo, hi) in zip(ts, lim)],
      "Cmax ratios (illustrative) edges %.2f %.2f step %.2f" % (conc(edges[0]).max() / cr, conc(edges[1]).max() / cr, conc(step).max() / cr))
