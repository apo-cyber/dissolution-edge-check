"""Fig. 1 of the paper: theophylline ER tablets (3), limits of the originator +/- 5 points at
4, 10 and 24 h. Worst in-spec lot (highest Cmax) under each premise: any shape (LP), concave without a burst (LP),
Weibull with lag (parameters of the maximiser from band_grades.txt), and the stretched target (its fast edge).
Left: dissolution; right: predicted plasma profiles of the typical subject relative to the originator's Cmax.
Time scale 1:1, S_MAX = 1.5 x 24 h, PK as in public_specs.py (all assumed). Writes ../figures/fig2_premises.png."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
DT = os.environ.get("PAPERF_FIG_STYLE") in ("dt", "aapsj")
AJ = os.environ.get("PAPERF_FIG_STYLE") == "aapsj"   # AAPS J (2026-12-13): the DT layout, saved as ../figures/aapsj/Fig2.png at 1200 dpi (line art, audit r28 S10)   # Dissolution Technologies (2026-12-11): 5 in wide, panels stacked, larger lettering
if DT:
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10})
from spec_range import ka_from_tmax, sup_cmax, g, cmax_of_cdf
from public_specs import P
from public_specs_ref import REF, ref_cdf
from reference_curves import REFERENCE_CURVES as R
import shape_grades as sg
from concave_band_check import sup_noburst
from weibull_edges import weib

name = "theophylline ER tab (3)"
spec0, th, tmax = next((sp, t, tm) for n_, sp, t, tm, _ in P if n_ == name)
ke = np.log(2) / th; ka = ka_from_tmax(tmax, ke)
smax = 1.5 * spec0[-1][0]
s = np.linspace(0, smax, 601)
tg = np.linspace(0.05, smax + 6 / ke, 400); tf = np.linspace(0.01, smax + 8 / ke, 4000)
Fr = ref_cdf(R[REF[name]], smax, s)
rv = [float(np.interp(t, s, Fr)) for t, _, _ in spec0]
spec = [(t, max(0, v - 0.05), min(1, v + 0.05)) for (t, _, _), v in zip(spec0, rv)]
_, _, p0 = sup_cmax(s, spec, ka, ke, tg, tf)
s3 = sg.aligned_grid(smax, [t for t, _, _ in spec]); tg3 = np.linspace(0.05, smax + 6 / ke, sg.N_T)
_, pc = sup_noburst(s3, spec, ka, ke, tg3, tf)
Fc = np.interp(s, s3, np.cumsum(pc))
# Weibull maximiser: band_grades.txt gives (t0 1.33, tau 10.75, beta 0.98) rounded; refine from there so that the optimum
# itself is drawn (referee r27 minor 32), with the bounds of Table II and the limits at the specification times
from scipy.optimize import minimize
_sf = np.linspace(0, smax, 6001); _t = np.linspace(0.01, smax + 8 / ke, 4000); _G = g(_t[:, None] - _sf[None, :], ka, ke)
_tsp = np.array([t for t, _, _ in spec]); _lo = np.array([l for _, l, _ in spec]); _hi = np.array([h for _, _, h in spec])
_wv = lambda p, x: 1 - np.exp(-(np.clip(x - p[0], 0, None) / p[1]) ** p[2])
_neg = lambda p: -(_G @ np.diff(np.r_[0.0, weib(_sf, *p, smax)])).max()
_cons = [{"type": "ineq", "fun": lambda p: _wv(p, _tsp) - _lo}, {"type": "ineq", "fun": lambda p: _hi - _wv(p, _tsp)}]
_tm = spec[-1][0]
_r = minimize(_neg, [1.33, 10.75, 0.98], method="SLSQP", constraints=_cons,
              bounds=[(0, 0.6 * _tm), (0.03 * _tm, 4 * _tm), (0.25, 6)], options={"ftol": 1e-12, "maxiter": 500})
W_OPT = _r.x if (-_r.fun >= -_neg([1.33, 10.75, 0.98])) else np.array([1.33, 10.75, 0.98])
print("Weibull maximiser t0 %.4f tau %.4f beta %.4f" % tuple(W_OPT))
Fw = weib(s, *W_OPT, smax)
ts = np.array([t for t, _, _ in spec])
lo = np.array([l for _, l, _ in spec]); hi = np.array([h for _, _, h in spec])
sl = np.linspace(0, 8 * smax, 16001); Frl = ref_cdf(R[REF[name]], smax, sl)
thetas = np.exp(np.linspace(np.log(0.2), np.log(5), 2001))
ok = [x for x in thetas if np.all(np.interp(ts / x, sl, Frl) >= lo - 1e-9) and np.all(np.interp(ts / x, sl, Frl) <= hi + 1e-9)]
Fs = np.interp(s / min(ok), sl, Frl)                # fastest stretched copy (stretched-target fast edge)
prof = {"originator": Fr, "stretched target (fast edge)": Fs, "Weibull with lag": Fw,
        "concave, no burst": Fc, "any shape": np.cumsum(p0)}
sty = {"originator": ("k", 2.5), "stretched target (fast edge)": ("C0", 1.6), "Weibull with lag": ("C2", 1.6),
       "concave, no burst": ("C1", 1.6), "any shape": ("C3", 1.6)}
t = np.linspace(0.01, smax + 8 / ke, 4000)          # as tf in band_grades.py
sf = np.linspace(0, smax, 6001)                     # fine grid for the smooth profiles (originator, stretched, Weibull)
smooth = {"originator": ref_cdf(R[REF[name]], smax, sf), "stretched target (fast edge)": np.interp(sf / min(ok), sl, Frl),
          "Weibull with lag": weib(sf, *W_OPT, smax), "concave, no burst": np.interp(sf, s3, np.cumsum(pc))}
def conc(F, k=None):
    if k in smooth:
        return g(t[:, None] - sf[None, :], ka, ke) @ np.diff(np.r_[0.0, smooth[k]])
    return g(t[:, None] - s[None, :], ka, ke) @ np.diff(np.r_[0.0, F])
cref = conc(Fr, "originator").max()
fig, ax = plt.subplots(2, 1, figsize=(5, 6.0)) if DT else plt.subplots(1, 2, figsize=(11, 4.2))
for k, F in prof.items():
    c, lw = sty[k]
    ax[0].plot(s, 100 * F, color=c, lw=lw, label=k)
    C = conc(F, k)
    ax[1].plot(t, C / cref, color=c, lw=lw, label=f"{k} ({C.max() / cref:.2f})")
    print(k, f"{C.max() / cref:.4f}")
for tj, l, h in spec:
    ax[0].plot([tj, tj], [100 * l, 100 * h], color="k", lw=6, alpha=0.25, solid_capstyle="butt")
ax[0].set_xlim(0, smax); ax[0].set_ylim(0, 105); ax[0].set_xlabel("time (h)"); ax[0].set_ylabel("dissolved (%)")
ax[0].set_title("dissolution; gray bars: originator ± 5 points" if DT else "dissolution (gray bars: originator ± 5 points)", fontsize=None if DT else 9); ax[0].legend(loc="lower right", fontsize=9 if DT else 8)
ax[1].axhline(0.8, color="grey", lw=1, ls=":"); ax[1].axhline(1.25, color="grey", lw=1, ls=":")
ax[1].set_xlim(0, smax + 4 / ke); ax[1].set_xlabel("time (h)"); ax[1].set_ylabel("concentration / Cmax of originator")
ax[1].set_title("predicted plasma profile, typical subject" if DT else "predicted plasma profile (typical subject; Cmax ratio in brackets)", fontsize=None if DT else 9)
ax[1].legend(loc="upper right", fontsize=9 if DT else 8)
fig.tight_layout()
if DT:
    d = "../figures/aapsj" if AJ else "../figures/dt"
    os.makedirs(d, exist_ok=True); fig.savefig(d + ("/Fig2.png" if AJ else "/Fig2.png"), dpi=1200 if AJ else 300)
else:
    fig.savefig("../figures/fig2_premises.png", dpi=300)
print("saved ../figures/fig2_premises.png")
