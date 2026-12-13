"""The edge check within a smooth,
single-mechanism family, with edges generated from the same family, as in IVIVC practice.

Family W: Weibull with lag, F(t) = 1 - exp(-((t - t0)/tau)^beta) for t > t0; any mass not released by S_MAX is
released at S_MAX (as for every in-spec profile). Grid: t0 in [0, 0.5 L] (21), tau in [0.05 L, 3 L] (61, log),
beta in [0.3, 4] (51, log), L = last specification time; the best points are then refined on a local grid 4x finer.
Per product:
  PL edges   : the piecewise-linear profiles through the upper and the lower limits (Table 1)
  W edges    : the Weibull members fitted (least squares over t0, tau, beta) to the upper limits (b1, b2, 1 at the last
               time) and to the lower limits (a1, a2, a3) -- the limit profiles a Weibull-based IVIVC would produce
  W in spec  : range of Cmax over Weibull members meeting the public limits
  W band     : the same with limits originator +/- 5 points at the three specification times
Cmax relative to the originator's curve. Time scale 1:1, S_MAX = 1.5 L, PK as in public_specs.py (all assumed).
"""
import numpy as np
from multiprocessing import Pool
from scipy.optimize import least_squares
from spec_range import ka_from_tmax, g, edges
from public_specs import P
from public_specs_ref import REF, ref_cdf
from reference_curves import REFERENCE_CURVES as R


def weib(s, t0, tau, beta, smax):
    F = 1 - np.exp(-(np.clip(s - t0, 0, None) / tau) ** beta)
    F[s >= smax - 1e-12] = 1.0
    return F


def run(name):
    spec, th, tmax = next((sp, t, tm) for n_, sp, t, tm, _ in P if n_ == name)
    ke = np.log(2) / th; ka = ka_from_tmax(tmax, ke)
    L = spec[-1][0]; smax = 1.5 * L
    s = np.linspace(0, smax, 2401)
    tf = np.linspace(0.01, smax + 8 / ke, 2000)
    G = g(tf[:, None] - s[None, :], ka, ke)
    cm = lambda F: (G @ np.diff(np.r_[0.0, F])).max()
    cref = cm(ref_cdf(R[REF[name]], smax, s))
    Fref_fun = lambda x: np.interp(x, s, ref_cdf(R[REF[name]], smax, s))
    Fu, Fl = edges(spec, smax, s)
    ts = np.array([t for t, _, _ in spec])
    band = [(t, max(0.0, float(Fref_fun(t)) - 0.05), min(1.0, float(Fref_fun(t)) + 0.05)) for t in ts]

    def at_t(F):
        return np.interp(ts, s, F)

    def fit(target):
        best = None
        for t0 in (0.0, 0.1 * L, 0.3 * L):
            for tau in (0.3 * L, L, 3 * L):
                for beta in (0.6, 1.2, 2.5):
                    r = least_squares(lambda p: at_t(weib(s, p[0], np.exp(p[1]), np.exp(p[2]), smax)) - target,
                                      [t0, np.log(tau), np.log(beta)], bounds=([0, np.log(0.02 * L), np.log(0.2)], [0.6 * L, np.log(5 * L), np.log(6)]))
                    if best is None or r.cost < best.cost:
                        best = r
        p = best.x
        return weib(s, p[0], np.exp(p[1]), np.exp(p[2]), smax), np.sqrt(2 * best.cost / len(target)), (p[0], np.exp(p[1]), np.exp(p[2]))

    Wu, ru, pu = fit(np.array([b for _, _, b in spec[:-1]] + [1.0]))
    Wl, rl, pl = fit(np.array([a for _, a, _ in spec]))

    def scan(lims, t0s, taus, betas):
        res = []
        for t0 in t0s:
            for tau in taus:
                for beta in betas:
                    F = weib(s, t0, tau, beta, smax)
                    v = at_t(F)
                    if all(lo - 1e-9 <= x <= hi + 1e-9 for x, (_, lo, hi) in zip(v, lims)):
                        res.append((cm(F) / cref, t0, tau, beta))
        return res

    out = [f"{name:24s} | PL edges slow {cm(Fl) / cref:.3f} fast {cm(Fu) / cref:.3f} | "
           f"W edges slow {cm(Wl) / cref:.3f} (fit rmse {rl * 100:.1f} pts, t0 {pl[0]:.2f} tau {pl[1]:.2f} beta {pl[2]:.2f}) "
           f"fast {cm(Wu) / cref:.3f} (rmse {ru * 100:.1f} pts, t0 {pu[0]:.2f} tau {pu[1]:.2f} beta {pu[2]:.2f})"]
    for lab, lims in (("public", spec), ("band5", band)):
        T0 = np.linspace(0, 0.5 * L, 21); TAU = np.exp(np.linspace(np.log(0.05 * L), np.log(3 * L), 61)); BE = np.exp(np.linspace(np.log(0.3), np.log(4), 51))
        r = scan(lims, T0, TAU, BE)
        if not r:
            out.append(f"{'':24s} | {lab:6s} | none"); continue
        lo, hi = min(r), max(r)
        # local refinement around the extremes
        refined = []
        for c, t0, tau, beta in (lo, hi):
            dT0 = T0[1] - T0[0]; f = np.exp(np.log(TAU[1] / TAU[0])); fb = np.exp(np.log(BE[1] / BE[0]))
            refined += scan(lims, np.clip(np.linspace(t0 - dT0, t0 + dT0, 9), 0, None),
                            tau * f ** np.linspace(-1, 1, 9), beta * fb ** np.linspace(-1, 1, 9))
        allr = r + refined
        lo, hi = min(allr), max(allr)
        out.append(f"{'':24s} | {lab:6s} | n {len(r):5d} | Cmax {lo[0]:.3f} - {hi[0]:.3f} (coarse {min(r)[0]:.3f} - {max(r)[0]:.3f}) | "
                   f"max at t0 {hi[1]:.2f} tau {hi[2]:.2f} beta {hi[3]:.2f}")
    return "\n".join(out)


if __name__ == "__main__":
    print("Weibull family: edges generated from the family vs the range over its in-spec members. Cmax / originator.")
    with Pool(8) as pool:
        for b in pool.map(run, [p[0] for p in P]):
            print(b, flush=True)
