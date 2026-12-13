"""Lower side: the LOWEST predicted Cmax among admitted lots, against the slow edges,
and its dependence on the completion convention S_MAX = 1.25, 1.5 (paper) and 2 x the last specification time.
Seven products: any shape (epigraph LP, spec_range.min_cmax; the reported value is the Cmax of the LP solution on a
fine time grid, i.e. an admitted lot with at most this Cmax), PL slow edge, stretched-target slow edge. Weibull minima
at S_MAX = 1.5 x L are in band_grades.txt. Lamotrigine: any shape in Fa (epigraph LP), PL slow edge, Weibull family of
the observed lots (no lag, fitted ranges widened 0 / 25 / 50 %) and Weibull without lag (beta <= 6), minimum over the
members meeting the PCQS; S_MAX does not matter there because F(18 h) >= 0.80 already gives Fa(18 h) = 1.
Ratios to the originator / medium lot computed with the same S_MAX."""
import numpy as np
from multiprocessing import Pool
from scipy.optimize import linprog, minimize
from spec_range import ka_from_tmax, g, edges, min_cmax
from public_specs import P
from public_specs_ref import REF, ref_cdf
from reference_curves import REFERENCE_CURVES as R

PRODUCTS = [p[0] for p in P if not p[0].startswith("propranolol")]
FACTORS = (1.25, 1.5, 2.0)


def run(args):
    name, f = args
    spec0, th, tmax = next((sp, t, tm) for n_, sp, t, tm, _ in P if n_ == name)
    ke = np.log(2) / th; ka = ka_from_tmax(tmax, ke)
    L = spec0[-1][0]; smax = f * L
    sF = np.linspace(0, smax, 4001); tf = np.linspace(0.01, smax + 8 / ke, 4000)
    GF = g(tf[:, None] - sF[None, :], ka, ke); cm = lambda F: (GF @ np.diff(np.r_[0.0, F])).max()
    Fr = ref_cdf(R[REF[name]], smax, sF); cref = cm(Fr)
    ts = np.array([t for t, _, _ in spec0]); rv = np.interp(ts, sF, Fr)
    specs = {"public": spec0, "+/-10": [(t, max(0.0, v - 0.10), min(1.0, v + 0.10)) for t, v in zip(ts, rv)],
             "+/-5": [(t, max(0.0, v - 0.05), min(1.0, v + 0.05)) for t, v in zip(ts, rv)]}
    sl = np.linspace(0, 8 * smax, 16001); Frl = ref_cdf(R[REF[name]], smax, sl)
    tfl = np.linspace(0.01, 8 * smax + 8 / ke, 4000); Gl = g(tfl[:, None] - sl[None, :], ka, ke)
    cml = lambda F: (Gl @ np.diff(np.r_[0.0, F])).max(); crefl = cml(Frl)
    Ffun = lambda x: np.interp(x, sl, Frl, right=1.0)
    s6 = np.linspace(0, smax, 601); tg = np.linspace(0.05, smax + 8 / ke, 300)
    cref6 = (g(tf[:, None] - s6[None, :], ka, ke) @ np.diff(np.r_[0.0, ref_cdf(R[REF[name]], smax, s6)])).max()
    out = {}
    for lab, lim in specs.items():
        _, Fl = edges(lim, smax, sF); pl = cm(Fl) / cref
        lo = np.array([l for _, l, _ in lim]); hi = np.array([h for _, _, h in lim])
        thv = np.exp(np.linspace(np.log(0.2), np.log(5), 2001))
        ok = [x for x in thv if np.all(Ffun(ts / x) >= lo - 1e-9) and np.all(Ffun(ts / x) <= hi + 1e-9)]
        st = min(cml(np.where(sl >= smax, 1.0, Ffun(sl / x))) for x in (min(ok), max(ok))) / crefl if ok else np.nan  # complete by S_MAX
        lp, fine, _ = min_cmax(s6, lim, ka, ke, tg, tf)
        out[lab] = (fine / cref6, lp / cref6, pl, st)
    return name, f, out


def lamotrigine():
    from zidan_case import u, h, SPEC, SMAX, T7, MED, curve, T2, FAST, SLOW
    from weibull_edges import weib
    s2 = np.linspace(0, SMAX, 2701); tf2 = np.linspace(0, SMAX + 150, 6001); G2 = u(tf2[:, None] - s2[None, :])
    cmw = lambda F: (G2 @ np.diff(np.r_[0.0, h(F)])).max()
    cref = cmw(curve(T7, MED, s2))
    lines = []
    # any shape, epigraph LP in Fa
    sg_ = np.linspace(0, 18.0, 721); tg = np.linspace(0, 60, 1201)
    U = u(tg[:, None] - sg_[None, :])
    lim = [(2.0, float(h(0.10))), (6.0, float(h(0.45)))]
    n = sg_.size
    A = [np.r_[(sg_ <= t + 1e-9).astype(float), 0.0] for t, _ in lim]; b = [v for _, v in lim]
    A_ub = np.vstack([np.hstack([U, -np.ones((tg.size, 1))]), np.array(A)])
    r = linprog(np.r_[np.zeros(n), 1.0], A_ub=A_ub, b_ub=np.r_[np.zeros(tg.size), b], A_eq=np.r_[np.ones(n), 0.0][None], b_eq=[1.0],
                bounds=[(0, None)] * n + [(None, None)], method="highs")
    q = r.x[:n]; tfine = np.linspace(0, 60, 12001); fine = (u(tfine[:, None] - sg_[None, :]) @ q).max()
    lines.append(f"  any shape (Fa absorbed by 18 h): min Cmax / medium {fine / cref:.3f} (LP {r.fun / cref:.3f})")
    ts = [0, 2, 6, 18]
    slow = np.interp(s2, ts + [SMAX], [0, 0, 0, .80, 1.0]); lines.append(f"  PL slow edge {cmw(slow) / cref:.3f}")
    tsj = np.array([2., 6., 18.]); lo = np.array([0, 0, .8]); hi = np.array([.1, .45, 1.])
    taus = (10.81, 14.31, 19.61); bets = (1.34, 1.61, 1.71)
    F_of = lambda p: weib(s2, 0.0, np.exp(p[0]), np.exp(p[1]), SMAX)
    for w, lab in ((0.0, "fitted ranges"), (0.25, "widened 25 %"), (0.5, "widened 50 %"), (None, "beta <= 6, no lag")):
        bnd = [(np.log(0.03 * 18), np.log(4 * 18)), (np.log(0.25), np.log(6))] if w is None else \
              [(np.log(min(taus) / (1 + w)), np.log(max(taus) * (1 + w))), (np.log(min(bets) / (1 + w)), np.log(max(bets) * (1 + w)))]
        pts = []
        for a in np.linspace(*bnd[0], 81):
            for bb in np.linspace(*bnd[1], 81):
                F = F_of((a, bb)); v = np.interp(tsj, s2, F)
                if np.all(v >= lo - 1e-9) and np.all(v <= hi + 1e-9): pts.append((cmw(F), (a, bb)))
        pts.sort(key=lambda x: x[0]); best = pts[0]
        cons = [{"type": "ineq", "fun": lambda p: np.interp(tsj, s2, F_of(p)) - lo}, {"type": "ineq", "fun": lambda p: hi - np.interp(tsj, s2, F_of(p))}]
        for _, p0 in pts[:10]:
            rr = minimize(lambda p: cmw(F_of(p)), p0, method="SLSQP", bounds=bnd, constraints=cons)
            v = np.interp(tsj, s2, F_of(rr.x))
            if np.all(v >= lo - 1e-6) and np.all(v <= hi + 1e-6) and cmw(F_of(rr.x)) < best[0]: best = (cmw(F_of(rr.x)), tuple(rr.x))
        Fb = F_of(best[1])
        lines.append(f"  Weibull ({lab}): min Cmax / medium {best[0] / cref:.3f} (tau {np.exp(best[1][0]):.2f}, beta {np.exp(best[1][1]):.2f};"
                     f" F at 2, 6, 18 h = {[round(100 * float(np.interp(t, s2, Fb)), 1) for t in (2, 6, 18)]})")
    for lab, tt, vv in (("slow lot (outside the PCQS at 18 h)", T2, SLOW),):
        lines.append(f"  {lab}: {cmw(curve(tt, vv, s2)) / cref:.3f}")
    return lines


if __name__ == "__main__":
    with Pool(8) as pool:
        res = pool.map(run, [(n, f) for n in PRODUCTS for f in FACTORS])
    D = {(n, f): o for n, f, o in res}
    print("Lower side: lowest admitted Cmax / originator (any shape: Cmax of the LP solution on a fine grid [LP bound]),")
    print("PL slow edge and stretched-target slow edge, by S_MAX = factor x last specification time.")
    for n in PRODUCTS:
        print(n)
        for f in FACTORS:
            print(f"  S_MAX {f:4.2f} L | " + " | ".join(f"{lab}: any {v[0]:.5f} [{v[1]:.5f}], PL slow {v[2]:.4f}, ST slow {v[3]:.4f}" for lab, v in D[(n, f)].items()))
    print("\nSummary over seven products: range of the any-shape minimum (number below 0.80)")
    for lab in ("public", "+/-10", "+/-5"):
        print(f"  {lab:6s} | " + " | ".join(f"S_MAX {f:4.2f} L: {min(D[(n, f)][lab][0] for n in PRODUCTS):.2f}-{max(D[(n, f)][lab][0] for n in PRODUCTS):.2f}"
                                          f" ({sum(D[(n, f)][lab][0] < 0.80 for n in PRODUCTS)})" for f in FACTORS))
    print("  slow edges below 0.80 (PL / ST): " + " | ".join(
        f"{lab} S_MAX {f:4.2f} L: {sum(D[(n, f)][lab][2] < 0.8 for n in PRODUCTS)} / {sum(D[(n, f)][lab][3] < 0.8 for n in PRODUCTS)}"
        for lab in ("public", "+/-5") for f in FACTORS))
    print("\nLamotrigine (Zidan 2025), lowest admitted Cmax / medium lot:")
    for l in lamotrigine():
        print(l)
