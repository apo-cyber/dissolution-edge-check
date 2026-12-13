"""Graphical abstract of the paper (no specific results shown): one dissolution
specification (grey bars), its two edges, and admitted profiles under different shape premises, with their predicted
plasma profiles. Drawn from the theophylline +/-5 example of Figure 2 (same computations), without numbers or tick labels.
Writes ../figures/graphical_abstract.png."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from spec_range import ka_from_tmax, sup_cmax, g
from public_specs import P
from public_specs_ref import REF, ref_cdf
from reference_curves import REFERENCE_CURVES as R
import shape_grades as sg
from concave_band_check import sup_noburst
from weibull_edges import weib

name = "theophylline ER tab (3)"
spec0, th, tmax = next((sp, t, tm) for n_, sp, t, tm, _ in P if n_ == name)
ke = np.log(2) / th; ka = ka_from_tmax(tmax, ke); smax = 1.5 * spec0[-1][0]
s = np.linspace(0, smax, 601); tg = np.linspace(0.05, smax + 6 / ke, 400); tf = np.linspace(0.01, smax + 8 / ke, 4000)
Fr = ref_cdf(R[REF[name]], smax, s); rv = [float(np.interp(t, s, Fr)) for t, _, _ in spec0]
spec = [(t, max(0, v - 0.05), min(1, v + 0.05)) for (t, _, _), v in zip(spec0, rv)]
_, _, p0 = sup_cmax(s, spec, ka, ke, tg, tf)
s3 = sg.aligned_grid(smax, [t for t, _, _ in spec]); _, pc = sup_noburst(s3, spec, ka, ke, np.linspace(0.05, smax + 6 / ke, sg.N_T), tf)
ts = np.array([t for t, _, _ in spec]); lo = np.array([l for _, l, _ in spec]); hi = np.array([h for _, _, h in spec])
sl = np.linspace(0, 8 * smax, 16001); Frl = ref_cdf(R[REF[name]], smax, sl)
thetas = np.exp(np.linspace(np.log(0.2), np.log(5), 2001))
ok = [x for x in thetas if np.all(np.interp(ts / x, sl, Frl) >= lo - 1e-9) and np.all(np.interp(ts / x, sl, Frl) <= hi + 1e-9)]
prof = [("fast and slow edges", np.interp(s / min(ok), sl, Frl), "C0", "-"),
        (None, np.where(s >= smax, 1.0, np.interp(s / max(ok), sl, Frl)), "C0", "--"),  # complete by S_MAX
        ("Weibull premise", weib(s, 1.33, 10.75, 0.98, smax), "C2", "-"),
        ("concave premise", np.interp(s, s3, np.cumsum(pc)), "C1", "-"),
        ("any-shape premise", np.cumsum(p0), "C3", "-")]
t = np.linspace(0.01, smax + 5 / ke, 3000)
conc = lambda F: g(t[:, None] - s[None, :], ka, ke) @ np.diff(np.r_[0.0, F])
fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
for lab, F, c, ls in prof:
    ax[0].plot(s, F, color=c, ls=ls, lw=1.8, label=lab)
    ax[1].plot(t, conc(F), color=c, ls=ls, lw=1.8)
for tj, l, h in spec:
    ax[0].plot([tj, tj], [l, h], color="k", lw=7, alpha=0.3, solid_capstyle="butt")
ax[0].set_title("same limits, same edges", fontsize=10); ax[1].set_title("worst admitted lot depends on the premise", fontsize=10)
ax[0].set_xlabel("time"); ax[0].set_ylabel("dissolved"); ax[1].set_xlabel("time"); ax[1].set_ylabel("plasma concentration")
for a in ax:
    a.set_xticks([]); a.set_yticks([]); a.spines[["top", "right"]].set_visible(False)
ax[0].set_xlim(0, smax); ax[1].set_xlim(0, smax + 3 / ke)
ax[0].legend(loc="lower right", fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig("../figures/graphical_abstract.png", dpi=300)
print("saved ../figures/graphical_abstract.png")
