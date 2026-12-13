"""Lamotrigine case, sensitivity to an absorption step: the absorbed fraction of the correlation
is taken as entering a gut compartment from which it is absorbed first order with rate ka (0.5, 1, 2 /h), instead of
entering the circulation directly. Unit response = first-order input convolved with the two-compartment response.
Reports: fast / slow lots relative to medium (Zidan: predicted 1.15 / 0.96, observed 1.23 / 0.93), the any-shape
supremum (LP in Fa), and the worst Weibull lots (family of the observed lots widened 0 / 25 / 50 %, and beta <= 6
without lag). Everything else as zidan_case.py / zidan_case_fit.py."""
import numpy as np
from scipy.optimize import linprog, minimize
from zidan_case import u, h, SMAX, T7, MED, T2, FAST, SLOW, curve
from weibull_edges import weib

dt = 0.01; tt = np.arange(0, 200, dt)
for ka in (None, 2.0, 1.0, 0.5):
    if ka is None:
        k = u(tt)
    else:
        k = np.convolve(ka * np.exp(-ka * tt), u(tt))[: tt.size] * dt      # first-order input * two-compartment
    kern = lambda x: np.interp(x, tt, k, left=0.0, right=0.0)
    s2 = np.linspace(0, SMAX, 1351); tf2 = np.linspace(0, SMAX + 120, 3001); G2 = kern(tf2[:, None] - s2[None, :])
    cm = lambda F: (G2 @ np.diff(np.r_[0.0, h(F)])).max()
    cref = cm(curve(T7, MED, s2))
    fast, slow = cm(curve(T2, FAST, s2)) / cref, cm(curve(T2, SLOW, s2)) / cref
    # any shape LP in Fa
    sg_ = np.linspace(0, 18.0, 361); best = -1
    A = [(sg_ <= 2 + 1e-9).astype(float), (sg_ <= 6 + 1e-9).astype(float)]; b = [float(h(0.10)), float(h(0.45))]
    for t in np.linspace(0, 40, 401):
        r = linprog(-kern(t - sg_), A_ub=np.array(A), b_ub=b, A_eq=np.ones((1, sg_.size)), b_eq=[1.0], bounds=(0, None), method="highs")
        if r.status == 0: best = max(best, -r.fun)
    anys = best / cref
    tsj = np.array([2., 6., 18.]); lo = np.array([0, 0, .8]); hi = np.array([.1, .45, 1.])
    taus = (10.81, 14.31, 19.61); bets = (1.34, 1.61, 1.71)
    F_of = lambda p: weib(s2, 0.0, np.exp(p[0]), np.exp(p[1]), SMAX)
    res = []
    for w in (0.0, 0.25, 0.5, None):
        bnd = [(np.log(0.03 * 18), np.log(4 * 18)), (np.log(0.25), np.log(6))] if w is None else \
              [(np.log(min(taus) / (1 + w)), np.log(max(taus) * (1 + w))), (np.log(min(bets) / (1 + w)), np.log(max(bets) * (1 + w)))]
        pts = []
        for a in np.linspace(*bnd[0], 61):
            for bb in np.linspace(*bnd[1], 61):
                F = F_of((a, bb)); v = np.interp(tsj, s2, F)
                if np.all(v >= lo - 1e-9) and np.all(v <= hi + 1e-9): pts.append((cm(F), (a, bb)))
        pts.sort(key=lambda x: x[0]); bestw = pts[-1]
        cons = [{"type": "ineq", "fun": lambda p: np.interp(tsj, s2, F_of(p)) - lo}, {"type": "ineq", "fun": lambda p: hi - np.interp(tsj, s2, F_of(p))}]
        for _, p0 in pts[-8:]:
            r = minimize(lambda p: -cm(F_of(p)), p0, method="SLSQP", bounds=bnd, constraints=cons)
            v = np.interp(tsj, s2, F_of(r.x))
            if np.all(v >= lo - 1e-6) and np.all(v <= hi + 1e-6) and cm(F_of(r.x)) > bestw[0]: bestw = (cm(F_of(r.x)), tuple(r.x))
        res.append(bestw[0] / cref)
    lab = "no absorption step (paper)" if ka is None else f"ka = {ka:g} /h"
    print(f"{lab:28s}: fast {fast:.3f}, slow {slow:.3f} | any shape {anys:.3f} | Weibull family 0/25/50 % {res[0]:.3f} / {res[1]:.3f} / {res[2]:.3f} | Weibull beta<=6 no lag {res[3]:.3f}")
