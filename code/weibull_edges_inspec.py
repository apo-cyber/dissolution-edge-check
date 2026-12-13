"""Weibull edges that themselves meet the specification (follow-up of weibull_edges.py, whose least-squares fits to the
limits can leave the specification by a few points). Fast W edge: the in-spec Weibull member closest (least squares at
the three times) to the upper limits (b1, b2, 1); slow W edge: closest to the lower limits (a1, a2, a3). SLSQP with
the specification as constraints, multi-start. Cmax / originator. Same model as weibull_opt.py."""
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
    cref = cm(ref_cdf(R[REF[name]], smax, s))
    ts = np.array([t for t, _, _ in spec])
    lo_v = np.array([l for _, l, _ in spec]); hi_v = np.array([h for _, _, h in spec])
    F_of = lambda p: weib(s, p[0], np.exp(p[1]), np.exp(p[2]), smax)
    at = lambda p: np.interp(ts, s, F_of(p))
    cons = [{"type": "ineq", "fun": lambda p: at(p) - lo_v}, {"type": "ineq", "fun": lambda p: hi_v - at(p)}]
    bounds = [(0, 0.6 * L), (np.log(0.03 * L), np.log(4 * L)), (np.log(0.25), np.log(6))]
    out = []
    for lab, target in (("slow", lo_v), ("fast", np.r_[hi_v[:-1], 1.0])):
        best = None
        for t0 in (0.0, 0.1 * L, 0.3 * L):
            for tau in (0.3 * L, L, 2.5 * L):
                for beta in (0.5, 1.0, 2.0):
                    r = minimize(lambda p: np.sum((at(p) - target) ** 2), [t0, np.log(tau), np.log(beta)], method="SLSQP",
                                 bounds=bounds, constraints=cons, options={"maxiter": 300, "ftol": 1e-12})
                    v = at(r.x)
                    if np.all(v >= lo_v - 1e-6) and np.all(v <= hi_v + 1e-6) and (best is None or r.fun < best.fun):
                        best = r
        p = best.x
        out.append(f"{lab} {cm(F_of(p)) / cref:.4f} (dist {np.sqrt(best.fun / 3) * 100:.1f} pts; values at times {np.round(at(p) * 100, 1)})")
    return f"{name:24s} | W edges in spec: " + " | ".join(out)


if __name__ == "__main__":
    print("In-spec Weibull edges (closest in-spec members to the upper and the lower limits). Cmax / originator.")
    with Pool(8) as pool:
        for b in pool.map(run, [p[0] for p in P]):
            print(b, flush=True)
