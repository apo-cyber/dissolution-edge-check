"""Earlier version of the paper (not in the present one).
Box 1 applied to the IVIVC-based specification of lamotrigine ER 300 mg tablets (Zidan et al.
2025): limits (2 h <= 10 %, 6 h <= 45 %, 18 h >= 80 %), the medium lot (centre of their check), the faster profile of
their Fig. 7, and the worst admitted lots under three premises (parameters from zidan_case.txt / zidan_case_fit.txt /
zidan_case_extra.txt). Right: predicted plasma profiles relative to the medium lot (their IVIVC and two-compartment PK).
Writes ../figures/fig4_lamotrigine.png."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from zidan_case import u, h, SMAX, T7, MED, EDGE7, curve
from weibull_edges import weib

s = np.linspace(0, SMAX, 5401); t = np.linspace(0, 72, 4001)
conc = lambda F: u(t[:, None] - s[None, :]) @ np.diff(np.r_[0.0, h(F)])
prof = [("medium lot (centre)", curve(T7, MED), "k", "-", 2.5),
        ("faster profile of their check", curve(T7, EDGE7), "0.5", "--", 1.6),
        ("Weibull family of the observed lots (+25 %)", weib(s, 0.0, 8.65, 2.14, SMAX), "C2", "-", 1.6),
        ("Weibull without lag, β ≤ 6", weib(s, 0.0, 6.54, 6.0, SMAX), "C1", "-", 1.6),
        ("any shape", np.where(s >= 6.005, 1.0, 0.0), "C3", "-", 1.6)]
cref = conc(prof[0][1]).max()
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for lab, F, c, ls, lw in prof:
    ax[0].plot(s, 100 * F, color=c, ls=ls, lw=lw, label=lab)
    C = conc(F); r = C.max() / cref
    if lab == "any shape": r = float(u(0.0)) / cref     # whole dose just after 6 h: peak u(0), the supremum
    ax[1].plot(t, C / cref, color=c, ls=ls, lw=lw, label=f"{lab} ({r:.2f})")
    print(lab, f"{r:.3f}")
for tj, l, hi in ((2, 0, 10), (6, 0, 45), (18, 80, 100)):
    ax[0].plot([tj, tj], [l, hi], color="k", lw=6, alpha=0.25, solid_capstyle="butt")
ax[0].set_xlim(0, SMAX); ax[0].set_ylim(0, 105); ax[0].set_xlabel("time (h)"); ax[0].set_ylabel("dissolved (%)")
ax[0].set_title("dissolution (grey bars: limits at 2, 6 and 18 h)", fontsize=9); ax[0].legend(loc="lower right", fontsize=7.5)
ax[1].axhline(0.8, color="grey", lw=1, ls=":"); ax[1].axhline(1.25, color="grey", lw=1, ls=":")
ax[1].set_xlim(0, 72); ax[1].set_xlabel("time (h)"); ax[1].set_ylabel("concentration / Cmax of medium lot")
ax[1].set_title("predicted plasma profile (Cmax ratio in brackets)", fontsize=9); ax[1].legend(loc="upper right", fontsize=7.5)
fig.tight_layout(); fig.savefig("../figures/fig4_lamotrigine.png", dpi=300)
print("saved ../figures/fig4_lamotrigine.png")
