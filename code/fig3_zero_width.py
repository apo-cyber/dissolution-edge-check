"""Fig. 2 of the paper: theophylline ER tablets (3). Profiles that EQUAL the originator's curve at the
three specification times, or at all 13 Orange Book sampling times, with the highest Cmax (LP, release rate capped at
1.5 x the steepest slope of the reference curve, as in logic_zero_width_cap.py), and the predicted plasma profiles of
the typical subject. Drawn WITHOUT the rate cap (CAP = False), so
that the figure shows the any-shape values quoted in the text; CAP = True draws the capped variant. Time scale 1:1, PK as in public_specs.py. Writes ../figures/fig3_zero_width.png. All assumed."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
DT = os.environ.get("PAPERF_FIG_STYLE") in ("dt", "aapsj")
AJ = os.environ.get("PAPERF_FIG_STYLE") == "aapsj"   # AAPS J (2026-12-13): the DT layout, saved as ../figures/aapsj/Fig3.png at 1200 dpi (line art, audit r28 S10)   # Dissolution Technologies (2026-12-11): 5 in wide, panels stacked, larger lettering
if DT:
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10})
from spec_range import ka_from_tmax, sup_cmax, g, cmax_of_cdf
from public_specs import P
from public_specs_ref import REF, ref_cdf
from reference_curves import REFERENCE_CURVES as R
from design_rules import SAMPLING

name = "theophylline ER tab (3)"
spec0, th, tmax = next((sp, t, tm) for n, sp, t, tm, _ in P if n == name)
ke = np.log(2) / th; ka = ka_from_tmax(tmax, ke)
last = spec0[-1][0]; smax = 1.5 * last
s = np.linspace(0, smax, 601)
tgrid = np.linspace(0.05, smax + 8 / ke, 400); tfine = np.linspace(0.01, smax + 8 / ke, 4000)
Fref = ref_cdf(R[REF[name]], smax, s)
CAP = False
slope = np.max(np.diff(Fref)) / (s[1] - s[0]); ub = 1.5 * slope * (s[1] - s[0]) if CAP else None
designs = {"equal at the 3 specification times": [t for t, _, _ in spec0],
           "equal at all 13 sampling times": [t for t in SAMPLING if t <= last + 1e-9]}
t = np.linspace(0, smax + 6 / ke, 3000)
conc = lambda F: g(t[:, None] - s[None, :], ka, ke) @ np.diff(np.r_[0.0, F])
cref = conc(Fref).max()
fig, ax = plt.subplots(2, 1, figsize=(5, 6.0)) if DT else plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(s, 100 * Fref, "k-", lw=2.5, label="originator")
ax[1].plot(t, conc(Fref) / cref, "k-", lw=2.5, label="originator (1.00)")
for (lab, ts), col in zip(designs.items(), ("C3", "C1")):
    spec = [(tj, float(np.interp(tj, s, Fref)), float(np.interp(tj, s, Fref))) for tj in ts]
    _, vf, p = sup_cmax(s, spec, ka, ke, tgrid, tfine, ub)
    F = np.cumsum(p)
    ax[0].plot(s, 100 * F, color=col, lw=1.8, label=f"highest Cmax, {lab}".replace("equal at the ", "equal at ").replace("specification times", "spec. times"))
    ax[0].plot(ts, [100 * np.interp(tj, s, Fref) for tj in ts], "o", color=col, ms=5, mfc="none")
    C = conc(F)
    ax[1].plot(t, C / cref, color=col, lw=1.8, label=f"{lab} ({C.max() / cref:.2f})")
    print(lab, f"LP {vf / cref:.3f}, plotted {C.max() / cref:.3f}")
ax[0].set_xlim(0, smax); ax[0].set_ylim(0, 105); ax[0].set_xlabel("time (h)"); ax[0].set_ylabel("dissolved (%)")
ax[0].set_title("dissolution; circles: profile equals the originator" if DT else "dissolution (circles: times at which the profile equals the originator)", fontsize=None if DT else 9)
ax[0].legend(loc="lower right", fontsize=8.5 if DT else 8, framealpha=1)
ax[1].axhline(0.8, color="grey", lw=1, ls=":"); ax[1].axhline(1.25, color="grey", lw=1, ls=":")
ax[1].set_xlim(0, smax + 4 / ke); ax[1].set_xlabel("time (h)"); ax[1].set_ylabel("concentration / Cmax of originator")
ax[1].set_title("predicted plasma profile, typical subject" if DT else "predicted plasma profile (typical subject; Cmax ratio in brackets)", fontsize=None if DT else 9)
ax[1].legend(loc="upper right", fontsize=9 if DT else 8)
fig.tight_layout()
if DT:
    d = "../figures/aapsj" if AJ else "../figures/dt"
    os.makedirs(d, exist_ok=True); fig.savefig(d + ("/Fig3.png" if AJ else "/ZeroWidth.png"), dpi=1200 if AJ else 300)
else:
    fig.savefig("../figures/fig3_zero_width.png", dpi=300)
print("saved ../figures/fig3_zero_width.png")
