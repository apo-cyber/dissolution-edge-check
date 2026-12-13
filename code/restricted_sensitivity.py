"""Sensitivity of the restricted premises, limits of the originator +/-5 and
+/-10 points at the three specification times:
  concave_301, concave_601 : concave (no burst) LP with at least 300 / 600 release-time cells (concave_band_check.py)
  W_wide      : Weibull with wider bounds (t0 <= 1.0 L, 0.02 L <= tau <= 6 L, 0.2 <= beta <= 10)
  c=0.75, c=2 : in vivo release time = c x in vitro time (specification times, S_MAX and the originator curve scaled
                together), for any shape (LP, 600 points), concave (at least 300 cells) and Weibull (default bounds)
Cmax / originator (originator also scaled). Same model and conventions as band_grades.py / concave_band_check.py."""
import numpy as np
from multiprocessing import Pool
from scipy.optimize import minimize
from spec_range import ka_from_tmax, g, cmax_of_cdf, sup_cmax
from public_specs import P
from public_specs_ref import REF, ref_cdf
from reference_curves import REFERENCE_CURVES as R
import shape_grades as sg
from concave_band_check import sup_noburst, cmax_cells
from weibull_edges import weib


def w_max(spec, smax, L, ka, ke, cref_fun, bounds):
    s = np.linspace(0, smax, 6001); tf = np.linspace(0.01, smax + 8 / ke, 4000)
    G = g(tf[:, None] - s[None, :], ka, ke)
    cm = lambda F: (G @ np.diff(np.r_[0.0, F])).max()
    cref = cref_fun(s, tf)
    ts = np.array([t for t, _, _ in spec]); lo = np.array([l for _, l, _ in spec]); hi = np.array([h for _, _, h in spec])
    F_of = lambda p: weib(s, p[0], np.exp(p[1]), np.exp(p[2]), smax)
    cons = [{"type": "ineq", "fun": lambda p: np.interp(ts, s, F_of(p)) - lo}, {"type": "ineq", "fun": lambda p: hi - np.interp(ts, s, F_of(p))}]
    pts = []
    for t0 in np.linspace(bounds[0][0], bounds[0][1], 13):
        for lt in np.linspace(*bounds[1], 33):
            for lb in np.linspace(*bounds[2], 27):
                p = (t0, lt, lb); F = F_of(p); v = np.interp(ts, s, F)
                if np.all(v >= lo - 1e-9) and np.all(v <= hi + 1e-9):
                    pts.append((cm(F), p))
    if not pts:
        return np.nan
    pts.sort(key=lambda x: x[0]); best = pts[-1][0]
    for _, p0 in pts[-25:]:
        r = minimize(lambda p: -cm(F_of(p)), p0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 200, "ftol": 1e-10})
        v = np.interp(ts, s, F_of(r.x))
        if np.all(v >= lo - 1e-6) and np.all(v <= hi + 1e-6):
            best = max(best, cm(F_of(r.x)))
    return best / cref


def run(name):
    spec0, th, tmax = next((sp, t, tm) for n_, sp, t, tm, _ in P if n_ == name)
    ke = np.log(2) / th; ka = ka_from_tmax(tmax, ke)
    out = [name]
    for c in (1.0, 0.75, 2.0):
        L = c * spec0[-1][0]; smax = 1.5 * L
        refpts = [(c * t, v) for t, v in R[REF[name]]]
        cref_fun = lambda s, tf: cmax_of_cdf(ref_cdf(refpts, smax, s), s, ka, ke, tf)
        s6 = np.linspace(0, smax, 4001); rv = [float(np.interp(c * t, s6, ref_cdf(refpts, smax, s6))) for t, _, _ in spec0]
        for w in (0.05, 0.10):
            spec = [(c * t, max(0, v - w), min(1, v + w)) for (t, _, _), v in zip(spec0, rv)]
            tf = np.linspace(0.01, smax + 8 / ke, 4000)
            # concave
            res = {}
            for n_s in ((301, 601) if c == 1.0 else (301,)):
                s = sg.aligned_grid(smax, [t for t, _, _ in spec], n_min=n_s - 1); tg = np.linspace(0.05, smax + 6 / ke, sg.N_T)
                v, _ = sup_noburst(s, spec, ka, ke, tg, tf)
                res[f"concave_{n_s}"] = v / cmax_cells(ref_cdf(refpts, smax, s), s, ka, ke, tf)
            Lb = [(0, 0.6 * L), (np.log(0.03 * L), np.log(4 * L)), (np.log(0.25), np.log(6))]
            res["W"] = w_max(spec, smax, L, ka, ke, cref_fun, Lb)
            if c == 1.0:
                res["W_wide"] = w_max(spec, smax, L, ka, ke, cref_fun, [(0, 1.0 * L), (np.log(0.02 * L), np.log(6 * L)), (np.log(0.2), np.log(10))])
            else:
                s = np.linspace(0, smax, 601); tg = np.linspace(0.05, smax + 8 / ke, 400)
                _, vf, _ = sup_cmax(s, spec, ka, ke, tg, tf)
                res["any"] = vf / cref_fun(s, tf)
            out.append(f"  c={c:4.2f} +/-{int(w * 100):2d}: " + " | ".join(f"{k} {v:.6f}" for k, v in res.items()))
    return "\n".join(out)


if __name__ == "__main__":
    print("Restricted premises in the narrow bands: sensitivity to grid, Weibull bounds and in vivo time scale. Cmax / originator.")
    with Pool(8) as pool:
        for b in pool.map(run, [p[0] for p in P]):
            print(b, flush=True)
