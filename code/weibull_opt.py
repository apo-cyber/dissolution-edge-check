"""Converged extremes of Cmax over the Weibull family W meeting a specification (follow-up of weibull_edges.py, whose
grid maxima still rose on refinement). Continuous optimization over (t0, log tau, log beta) with the specification as
inequality constraints (SLSQP), started from the 25 best and 25 worst grid points of a coarse scan; the best feasible
result is kept. Cmax on a fine time grid (4000 points) with release on 6001 points. Same model as weibull_edges.py.
Specifications: public limits; originator +/- 5 points at the three specification times."""
import numpy as np
from multiprocessing import Pool
from scipy.optimize import minimize
from spec_range import ka_from_tmax, g
from public_specs import P
from public_specs_ref import REF, ref_cdf
from reference_curves import REFERENCE_CURVES as R
from weibull_edges import weib


def run(name):
    spec, th, tmax = next((sp, t, tm) for n_, sp, t, tm, _ in P if n_ == name)
    ke = np.log(2) / th; ka = ka_from_tmax(tmax, ke)
    L = spec[-1][0]; smax = 1.5 * L
    s = np.linspace(0, smax, 6001)
    tf = np.linspace(0.01, smax + 8 / ke, 4000)
    G = g(tf[:, None] - s[None, :], ka, ke)
    cm = lambda F: (G @ np.diff(np.r_[0.0, F])).max()
    Fr = ref_cdf(R[REF[name]], smax, s); cref = cm(Fr)
    ts = np.array([t for t, _, _ in spec])
    lims = {"public": spec, "band5": [(t, max(0.0, float(np.interp(t, s, Fr)) - 0.05), min(1.0, float(np.interp(t, s, Fr)) + 0.05)) for t in ts]}
    F_of = lambda p: weib(s, p[0], np.exp(p[1]), np.exp(p[2]), smax)
    out = [name]
    for lab, lim in lims.items():
        lo_v = np.array([l for _, l, _ in lim]); hi_v = np.array([h for _, _, h in lim])
        cons = [{"type": "ineq", "fun": lambda p: np.interp(ts, s, F_of(p)) - lo_v},
                {"type": "ineq", "fun": lambda p: hi_v - np.interp(ts, s, F_of(p))}]
        bounds = [(0, 0.6 * L), (np.log(0.03 * L), np.log(4 * L)), (np.log(0.25), np.log(6))]
        # coarse scan for starts
        pts = []
        for t0 in np.linspace(0, 0.5 * L, 11):
            for lt in np.linspace(*bounds[1], 31):
                for lb in np.linspace(np.log(0.3), np.log(4.5), 25):
                    p = (t0, lt, lb); F = F_of(p); v = np.interp(ts, s, F)
                    if np.all(v >= lo_v - 1e-9) and np.all(v <= hi_v + 1e-9):
                        pts.append((cm(F), p))
        pts.sort(key=lambda x: x[0])
        res = {}
        for sense, starts in (("max", pts[-25:]), ("min", pts[:25])):
            sign = -1 if sense == "max" else 1
            best = starts[-1][0] if sense == "max" else starts[0][0]
            for _, p0 in starts:
                r = minimize(lambda p: sign * cm(F_of(p)), p0, method="SLSQP", bounds=bounds, constraints=cons,
                             options={"maxiter": 200, "ftol": 1e-10})
                v = np.interp(ts, s, F_of(r.x))
                if np.all(v >= lo_v - 1e-6) and np.all(v <= hi_v + 1e-6):
                    c = cm(F_of(r.x))
                    best = max(best, c) if sense == "max" else min(best, c)
            res[sense] = best / cref
        out.append(f"  {lab:6s}: Cmax {res["min"]:.4f} - {res["max"]:.4f}  (grid {pts[0][0] / cref:.3f} - {pts[-1][0] / cref:.3f}, n {len(pts)})")
    return "\n".join(out)


if __name__ == "__main__":
    print("Weibull family W: optimized range of Cmax / originator over members meeting the limits.")
    with Pool(8) as pool:
        for b in pool.map(run, [p[0] for p in P]):
            print(b, flush=True)
