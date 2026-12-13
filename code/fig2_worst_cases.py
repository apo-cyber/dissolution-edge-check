"""Earlier draft figure (not in the paper): for two public specifications whose two edge profiles both fall
within the BE limits for Cmax
(theophylline ER tablets (3) and disopyramide ER tablets), the reference (originator) curve, the edge profiles and the
in-spec profiles that give the lowest and the highest Cmax (LP solutions with the release rate capped at 2 x the
steepest slope of the edge profiles), with the predicted plasma profiles of the
typical subject. Time scale 1:1, PK as in public_specs.py. Writes ../figures/fig2_worst_cases.png. All assumed.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from spec_range import analyse, ka_from_tmax, edges, g
from public_specs import P
from public_specs_ref import REF, ref_cdf
from reference_curves import REFERENCE_CURVES as R

PICK = ("theophylline ER tab (3)", "disopyramide ER tab")
LABEL = {"theophylline ER tab (3)": "Theophylline ER tablets (3), 200 mg", "disopyramide ER tab": "Disopyramide ER tablets, 150 mg"}

fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for row, name in enumerate(PICK):
    spec, th, tmax = next((sp, t, tm) for n, sp, t, tm, _ in P if n == name)
    ke = np.log(2) / th; ka = ka_from_tmax(tmax, ke)
    smax = 1.5 * spec[-1][0]
    o = analyse(spec, smax, ka, ke, n_s=(600,), cap=2.0)
    s = o[600]["s"]
    Fu, Fl = edges(spec, smax, s)
    prof = {"reference (originator)": ref_cdf(R[REF[name]], smax, s), "fast edge": Fu, "slow edge": Fl,
            "in-spec, lowest Cmax": np.cumsum(o[600]["pmin"]), "in-spec, highest Cmax": np.cumsum(o[600]["pmax"])}
    sty = {"reference (originator)": ("k", "-", 2.5), "fast edge": ("C0", "-", 1.5), "slow edge": ("C0", "--", 1.5),
           "in-spec, lowest Cmax": ("C2", "-", 1.8), "in-spec, highest Cmax": ("C3", "-", 1.8)}
    t = np.linspace(0, smax + 6 / ke, 3000)
    cref = None
    curves = {}
    for k, F in prof.items():
        p = np.diff(np.r_[0.0, F])
        C = g(t[:, None] - s[None, :], ka, ke) @ p
        curves[k] = C
    cref = curves["reference (originator)"].max()
    for k, F in prof.items():
        c, ls, lw = sty[k]
        axes[row, 0].plot(s, 100 * F, color=c, ls=ls, lw=lw, label=k)
        axes[row, 1].plot(t, curves[k] / cref, color=c, ls=ls, lw=lw, label=f"{k} ({curves[k].max() / cref:.2f})")
    for tj, lo, hi in spec:
        axes[row, 0].plot([tj, tj], [100 * lo, 100 * hi], color="k", lw=6, alpha=0.2, solid_capstyle="butt")
    axes[row, 0].set_xlim(0, smax); axes[row, 0].set_ylim(0, 105)
    axes[row, 0].set_xlabel("time (h)"); axes[row, 0].set_ylabel("dissolved (%)")
    axes[row, 0].set_title(f"{LABEL[name]}: dissolution (grey bars: specification)", fontsize=10)
    axes[row, 0].legend(loc="lower right", fontsize=8)
    axes[row, 1].axhline(0.8, color="grey", lw=1, ls=":"); axes[row, 1].axhline(1.25, color="grey", lw=1, ls=":")
    axes[row, 1].set_xlim(0, smax + 4 / ke); axes[row, 1].set_xlabel("time (h)")
    axes[row, 1].set_ylabel("concentration / Cmax of reference")
    axes[row, 1].set_title("predicted plasma profile (typical subject; Cmax ratio in brackets)", fontsize=10)
    axes[row, 1].legend(loc="upper right", fontsize=8)
fig.tight_layout()
fig.savefig("../figures/fig2_worst_cases.png", dpi=300)
print("saved ../figures/fig2_worst_cases.png")
