"""Narrow, IVIVC-like limits around the originator, compared with the public limits.
For each product and each specification
  public : the public three-point limits
  band10 : originator +/- 10 percentage points at the three specification times
  band5  : originator +/- 5 points
report
  P3     : range of Cmax over the originator stretched in time, F_ref(t/theta), meeting the limits (a chain; its ends are
           the "stretched-target edges"), and the edge-to-edge ratio
  W      : range of Cmax over Weibull-with-lag members meeting the limits, beta in [0.25, 6], with the parameters of the
           maximiser; and the maximum with beta <= 1 (no S-shape)
Weibull tail: any mass not released by S_MAX is released at S_MAX. Extremes by SLSQP from the 25 best grid points.
Cmax / originator. Time scale 1:1, S_MAX = 1.5 x last spec time, PK as in public_specs.py (all assumed).
P0 (any shape) for the same specifications is in public_specs_ref.txt (public) and design_rules.txt (bands).
"""
import numpy as np
from multiprocessing import Pool
from scipy.optimize import minimize
from spec_range import ka_from_tmax, g, cmax_of_cdf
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
    rv = np.interp(ts, s, Fr)
    specs = {"public": spec,
             "band10": [(t, max(0.0, v - 0.10), min(1.0, v + 0.10)) for t, v in zip(ts, rv)],
             "band5": [(t, max(0.0, v - 0.05), min(1.0, v + 0.05)) for t, v in zip(ts, rv)]}
    # P3 on a long grid; as for every profile, release is complete by S_MAX: a slow stretched copy releases what
    # remains at S_MAX (the same convention as the Weibull tail), so the edges belong to the admitted set
    sl = np.linspace(0, 8 * smax, 16001); Frl = ref_cdf(R[REF[name]], smax, sl)
    tfl = np.linspace(0.01, 8 * smax + 8 / ke, 4000); Gl = g(tfl[:, None] - sl[None, :], ka, ke)
    cml = lambda F: (Gl @ np.diff(np.r_[0.0, F])).max()
    Ffun = lambda x: np.interp(x, sl, Frl, right=1.0)
    F_of = lambda p: weib(s, p[0], np.exp(p[1]), np.exp(p[2]), smax)
    out = [name]
    for lab, lim in specs.items():
        lo_v = np.array([l for _, l, _ in lim]); hi_v = np.array([h for _, _, h in lim])
        thetas = np.exp(np.linspace(np.log(0.2), np.log(5), 2001))
        ok = [th_ for th_ in thetas if np.all(Ffun(ts / th_) >= lo_v - 1e-9) and np.all(Ffun(ts / th_) <= hi_v + 1e-9)]
        c3 = [cml(np.where(sl >= smax, 1.0, Ffun(sl / th_))) / cref for th_ in (min(ok), max(ok))]
        p3 = (min(c3), max(c3))
        cons = [{"type": "ineq", "fun": lambda p: np.interp(ts, s, F_of(p)) - lo_v},
                {"type": "ineq", "fun": lambda p: hi_v - np.interp(ts, s, F_of(p))}]
        res = {}
        for bmax, tag in ((6.0, "all"), (1.0, "b<=1")):
            bounds = [(0, 0.6 * L), (np.log(0.03 * L), np.log(4 * L)), (np.log(0.25), np.log(bmax))]
            pts = []
            for t0 in np.linspace(0, 0.5 * L, 11):
                for lt in np.linspace(*bounds[1], 31):
                    for lb in np.linspace(np.log(0.3), np.log(min(4.5, bmax)), 25):
                        p = (t0, lt, lb); F = F_of(p); v = np.interp(ts, s, F)
                        if np.all(v >= lo_v - 1e-9) and np.all(v <= hi_v + 1e-9):
                            pts.append((cm(F), p))
            if not pts:
                res[tag] = None; continue
            pts.sort(key=lambda x: x[0])
            out_t = {}
            for sense, starts in (("max", pts[-25:]), ("min", pts[:25])):
                sign = -1 if sense == "max" else 1
                best_c, best_p = (starts[-1] if sense == "max" else starts[0])
                for _, p0 in starts:
                    r = minimize(lambda p: sign * cm(F_of(p)), p0, method="SLSQP", bounds=bounds, constraints=cons,
                                 options={"maxiter": 200, "ftol": 1e-10})
                    v = np.interp(ts, s, F_of(r.x))
                    if np.all(v >= lo_v - 1e-6) and np.all(v <= hi_v + 1e-6):
                        c = cm(F_of(r.x))
                        if (sense == "max" and c > best_c) or (sense == "min" and c < best_c):
                            best_c, best_p = c, r.x
                out_t[sense] = (best_c / cref, best_p)
            res[tag] = out_t
        a = res["all"]; b = res["b<=1"]
        mxp = a["max"][1]
        out.append(f"  {lab:6s} | P3 {p3[0]:.4f} - {p3[1]:.4f} (edge ratio {p3[1] / p3[0]:.3f}) | W {a['min'][0]:.4f} - {a['max'][0]:.4f} "
                   f"(max at t0 {mxp[0]:.2f} tau {np.exp(mxp[1]):.2f} beta {np.exp(mxp[2]):.2f}) | W beta<=1 "
                   + ("none" if b is None else f"{b['min'][0]:.4f} - {b['max'][0]:.4f}"))
    return "\n".join(out)


if __name__ == "__main__":
    print("Public limits and narrow bands around the originator: P3 (stretched originator) and Weibull ranges, Cmax / originator.")
    with Pool(8) as pool:
        for blk in pool.map(run, [p[0] for p in P]):
            print(blk, flush=True)
