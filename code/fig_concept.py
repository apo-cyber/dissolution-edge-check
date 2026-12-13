"""Fig. 1 of the AAPS J version: what the shape check measures, and why faster release is not enough.
(a) Disopyramide ER tablets: the target (Orange Book curve of the NIHS review figure), product No.4 of the review and the
stretched copy of the target closest to it at the sampling times (theta, eps from nihs_case.py), with the public limits
(gray bars) and the slowest and fastest stretched copies that meet them (the stretched-target edges).
(b, c) Half the dose released at time 0 and half at tau = 4 h dissolves faster than the whole dose at tau, yet has the
lower Cmax (ka 3 /h, ke 0.2 /h; ratio to the whole dose 0.74).
Writes ../figures/aapsj/Fig1.png (PAPERF_FIG_STYLE=aapsj) or ../figures/fig_concept.png."""
import os, io, json, contextlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
J = os.environ.get("PAPERF_FIG_STYLE") == "aapsj"
plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10})
from spec_range import ka_from_tmax, g
from public_specs import P
from public_specs_ref import ref_cdf
import nihs_case

HERE = os.path.dirname(os.path.abspath(__file__))
with contextlib.redirect_stdout(io.StringIO()):
    rows = nihs_case.run()
r4 = next(r for r in rows if r[0] == "disopyramide ER tab" and r[1] == "No.4")
theta, eps = r4[12], r4[3]
name = "disopyramide ER tab"
spec, th, tmax = next((sp, t, tm) for n_, sp, t, tm, _ in P if n_ == name)
smax = 1.5 * spec[-1][0]
ser = json.load(open(os.path.join(HERE, "data", "nihs", "diso_water.json")))
curves = [list(zip(np.array(x["t"]) / 60.0, np.array(x["y"]) / 100)) for x in ser]
ob, p4 = curves[-1], curves[3]
sl = np.linspace(0, 8 * smax, 16001); Frl = ref_cdf(ob, smax, sl)
Ff = lambda x: np.interp(x, sl, Frl, right=1.0)
stretch = lambda x: np.where(sl >= smax, 1.0, Ff(sl / x))
ts = np.array([t for t, _, _ in spec]); lo = np.array([a for _, a, _ in spec]); hi = np.array([b for _, _, b in spec])
thetas = np.exp(np.linspace(np.log(.2), np.log(5), 2001))
ok = [x for x in thetas if np.all(Ff(ts / x) >= lo - 1e-9) and np.all(Ff(ts / x) <= hi + 1e-9)]
tp = np.array([t for t, _ in ob])[1:]; tp = tp[tp <= smax]
fig, ax = plt.subplots(3, 1, figsize=(5, 9.4))
a = ax[0]; m = sl <= smax
for t, l, h in spec:
    a.add_patch(plt.Rectangle((t - 0.18, 100 * l), 0.36, 100 * (h - l), color="0.82", lw=0))
a.plot(sl[m], 100 * stretch(ok[0])[m], color="0.55", lw=1, ls="--", label="stretched-target edges")
a.plot(sl[m], 100 * stretch(ok[-1])[m], color="0.55", lw=1, ls="--")
a.plot(sl[m], 100 * Frl[m], "k-", lw=2, label="target")
a.plot(sl[m], 100 * stretch(theta)[m], color="C0", lw=1.6, label=f"closest stretched copy (θ = {theta:.2f})")
t4 = np.array([t for t, _ in p4]); f4 = np.array([f for _, f in p4])
a.plot(t4[t4 <= smax], 100 * f4[t4 <= smax], "o", color="C3", ms=5, label="product 4, as measured")
yk = np.interp(tp, t4, f4); yc = np.interp(tp, sl, stretch(theta)); k = int(np.argmax(np.abs(yk - yc)))
a.annotate(f"largest distance at the sampling times:\nε = {100 * eps:.1f} points (at {tp[k]:g} h)", xy=(tp[k], 100 * (yk[k] + yc[k]) / 2),
           xytext=(1.6, 4), fontsize=9, va="bottom", arrowprops=dict(arrowstyle="->", lw=1))
a.set_xlim(0, smax); a.set_ylim(0, 105); a.set_xlabel("time (h)"); a.set_ylabel("dissolved (%)")
a.set_title("(a) shape check: disopyramide ER tablets")
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8.5, frameon=False)
ka, ke, tau = 3.0, 0.2, 4.0
t = np.linspace(0, 24, 2401)
b = ax[1]
b.step([0, 0, tau, 24], [0, 50, 100, 100], where="post", color="C0", lw=1.8, label="half at 0, half at 4 h")
b.step([0, tau, 24], [0, 100, 100], where="post", color="k", lw=1.8, ls="--", label="whole dose at 4 h")
b.set_xlim(-0.5, 12); b.set_ylim(0, 105); b.set_xlabel("time (h)"); b.set_ylabel("dissolved (%)")
b.set_title("(b) faster dissolution ..."); b.legend(loc="lower right", fontsize=9, frameon=False)
c = ax[2]
whole = g(t - tau, ka, ke); half = 0.5 * g(t, ka, ke) + 0.5 * g(t - tau, ka, ke)
c.plot(t, half / whole.max(), color="C0", lw=1.8, label=f"half and half ({half.max() / whole.max():.2f})")
c.plot(t, whole / whole.max(), color="k", lw=1.8, ls="--", label="whole dose (1.00)")
c.set_xlim(-0.5, 24); c.set_ylim(0, 1.1); c.set_xlabel("time (h)"); c.set_ylabel("concentration / Cmax of whole dose")
c.set_title("(c) ... and the lower Cmax"); c.legend(loc="upper right", fontsize=9, frameon=False)
fig.tight_layout()
if J:
    os.makedirs("../figures/aapsj", exist_ok=True); fig.savefig("../figures/aapsj/Fig1.png", dpi=1200)
else:
    fig.savefig("../figures/fig_concept.png", dpi=300)
print(f"theta {theta:.3f}, eps {100 * eps:.1f} at {tp[k]:g} h; stretched-target edges theta {ok[0]:.3f}-{ok[-1]:.3f}; half-and-half {half.max() / whole.max():.3f}")
