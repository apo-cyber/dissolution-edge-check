"""An intermediate, smooth shape family between P2 and the one-parameter chain P3.
Weibull profiles with a lag: F(t) = 1 - exp(-((t - t0)/tau)^beta) for t > t0, truncated so that release is complete by
S_MAX (the remaining mass is released at S_MAX, as for the other in-spec profiles). Parameters on a grid:
t0 in [0, 0.5 x last spec time], tau in [0.05, 3] x last spec time (log grid), beta in [0.3, 4] (log grid).
Reported per product: over the profiles meeting (a) the public limits, (b) +/- 5 points around the originator at the
three specification times, the range of Cmax / originator; and the Weibull fit to the originator at the read points
(for orientation). Time scale 1:1, PK as in public_specs.py, S_MAX = 1.5 x last spec time (all assumed).
Also: Cmax / originator of the two piecewise-linear edge profiles, and whether the originator's own Cmax lies between them.
"""
import numpy as np
from multiprocessing import Pool
from spec_range import ka_from_tmax, g, cmax_of_cdf, edges
from public_specs import P
from public_specs_ref import REF, ref_cdf
from reference_curves import REFERENCE_CURVES as R


def weib(s, t0, tau, beta, smax):
    x = np.clip(s - t0, 0, None) / tau
    F = 1 - np.exp(-x ** beta)
    F[s >= smax] = 1.0
    return F


def run(name):
    spec0, th, tmax = next((sp, t, tm) for n_, sp, t, tm, _ in P if n_ == name)
    ke = np.log(2) / th; ka = ka_from_tmax(tmax, ke)
    last = spec0[-1][0]; smax = 1.5 * last
    s = np.linspace(0, smax, 1501)
    tf = np.linspace(0.01, smax + 8 / ke, 1500)
    G = g(tf[:, None] - s[None, :], ka, ke)
    cm = lambda F: (G @ np.diff(np.r_[0.0, F])).max()
    Fref = ref_cdf(R[REF[name]], smax, s); cref = cm(Fref)
    Fu, Fl = edges(spec0, smax, s)
    band = [(t, max(0.0, float(np.interp(t, s, Fref)) - 0.05), min(1.0, float(np.interp(t, s, Fref)) + 0.05)) for t, _, _ in spec0]
    res = {"public": [], "band5": []}
    best_fit = (np.inf, None)
    pts = np.array(R[REF[name]]); pts = pts[pts[:, 0] <= smax]
    for t0 in np.linspace(0, 0.5 * last, 21):
        for tau in np.exp(np.linspace(np.log(0.05 * last), np.log(3 * last), 45)):
            for beta in np.exp(np.linspace(np.log(0.3), np.log(4), 35)):
                F = weib(s, t0, tau, beta, smax)
                vals = {t: float(np.interp(t, s, F)) for t, _, _ in spec0}
                inpub = all(lo - 1e-9 <= vals[t] <= hi + 1e-9 for t, lo, hi in spec0)
                inband = all(lo - 1e-9 <= vals[t] <= hi + 1e-9 for t, lo, hi in band)
                if inpub or inband:
                    c = cm(F) / cref
                    if inpub: res["public"].append((c, t0, tau, beta))
                    if inband: res["band5"].append((c, t0, tau, beta))
                sse = float(np.sum((np.interp(pts[:, 0], s, F) - np.minimum(pts[:, 1], 1)) ** 2))
                if sse < best_fit[0]:
                    best_fit = (sse, (t0, tau, beta))
    out = [f"{name:24s} | edges slow {cm(Fl) / cref:.3f}, fast {cm(Fu) / cref:.3f} | originator between edges: {min(cm(Fl), cm(Fu)) <= cref <= max(cm(Fl), cm(Fu))}"
           f" | Weibull fit to originator t0 {best_fit[1][0]:.2f} tau {best_fit[1][1]:.2f} beta {best_fit[1][2]:.2f} rmse {np.sqrt(best_fit[0] / len(pts)) * 100:.1f} %"]
    for k in ("public", "band5"):
        r = res[k]
        if not r:
            out.append(f"{'':24s} | {k:6s} | none"); continue
        lo = min(r); hi = max(r)
        out.append(f"{'':24s} | {k:6s} | n {len(r):5d} | Cmax {lo[0]:.3f} - {hi[0]:.3f} | max at t0 {hi[1]:.2f} tau {hi[2]:.2f} beta {hi[3]:.2f} | min at t0 {lo[1]:.2f} tau {lo[2]:.2f} beta {lo[3]:.2f}")
    return "\n".join(out)


if __name__ == "__main__":
    print("Weibull-with-lag profiles meeting the specification: Cmax / originator (grid 21 t0 x 45 tau x 35 beta).")
    print("public = public limits; band5 = +/- 5 points around the originator at the 3 specification times.")
    with Pool(8) as pool:
        for b in pool.map(run, [p[0] for p in P]):
            print(b, flush=True)
