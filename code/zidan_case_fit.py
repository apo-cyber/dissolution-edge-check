"""Lamotrigine case, premise chosen from the profile data (Section 'Choosing and defending a premise'): fit a Weibull
with and without lag to the three observed lots (fast, medium, slow, Fig. 2A / Fig. 7), take the range of the fitted
parameters (widened by 25 %) as the premise family, and compute the highest Cmax over its members that meet the PCQS.
The result depends on the widening, so it is scanned
(0, 10, 25, 40, 50, 100 %, no lag), and the absolute Cmax of the medium lot under the convolution is printed
(dose 300 mg) for comparison with Zidan's predicted 3,120 and observed 2,940 ng/mL."""
import numpy as np
from scipy.optimize import least_squares, minimize
from zidan_case import u, h, SPEC, SMAX, T7, MED, T2, FAST, SLOW, curve
from weibull_edges import weib

s2 = np.linspace(0, SMAX, 2701); tf2 = np.linspace(0, SMAX + 150, 6001); G2 = u(tf2[:, None] - s2[None, :])
cmw = lambda F: (G2 @ np.diff(np.r_[0.0, h(F)])).max()
cref = cmw(curve(T7, MED, s2))
tsj = np.array([t for t, _, _ in SPEC]); lo = np.array([l for _, l, _ in SPEC]); hi = np.array([x for _, _, x in SPEC])
fits = {}
for lab, tt, vv in (("fast", T2, FAST), ("medium", T7, MED), ("slow", T2, SLOW)):
    tt = np.array(tt[1:], float); vv = np.array(vv[1:]) / 100
    for lag in (False, True):
        f = lambda p: weib(tt, p[2] if lag else 0.0, np.exp(p[0]), np.exp(p[1]), 1e9) - vv
        r = least_squares(f, [np.log(15), np.log(1.5)] + ([0.5] if lag else []), bounds=([-5, np.log(0.2)] + ([0] if lag else []), [6, np.log(8)] + ([10] if lag else [])))
        rmse = 100 * np.sqrt(np.mean(r.fun ** 2))
        fits[(lab, lag)] = (np.exp(r.x[0]), np.exp(r.x[1]), r.x[2] if lag else 0.0, rmse)
        print(f"{lab:6s} lag {str(lag):5s}: tau {np.exp(r.x[0]):6.2f} h, beta {np.exp(r.x[1]):.2f}, t0 {r.x[2] if lag else 0:.2f} h, rmse {rmse:.1f} points")
for lag in (False, True):
    taus = [fits[(l, lag)][0] for l in ("fast", "medium", "slow")]; bets = [fits[(l, lag)][1] for l in ("fast", "medium", "slow")]
    t0s = [fits[(l, lag)][2] for l in ("fast", "medium", "slow")]
    bnd = [(np.log(min(taus) / 1.25), np.log(max(taus) * 1.25)), (np.log(min(bets) / 1.25), np.log(max(bets) * 1.25)), (0.0, max(t0s) * 1.25 + 1e-6)]
    F_of = lambda p: weib(s2, p[2], np.exp(p[0]), np.exp(p[1]), SMAX)
    pts = []
    for a in np.linspace(*bnd[0], 41):
        for b in np.linspace(*bnd[1], 41):
            for c in np.linspace(*bnd[2], 9 if lag else 1):
                F = F_of((a, b, c)); v = np.interp(tsj, s2, F)
                if np.all(v >= lo - 1e-9) and np.all(v <= hi + 1e-9):
                    pts.append((cmw(F), (a, b, c)))
    lab = "with lag" if lag else "without lag"
    if not pts:
        print(f"family from the fits ({lab}): no member meets the PCQS"); continue
    pts.sort(key=lambda x: x[0]); best = pts[-1]
    cons = [{"type": "ineq", "fun": lambda p: np.interp(tsj, s2, F_of(p)) - lo}, {"type": "ineq", "fun": lambda p: hi - np.interp(tsj, s2, F_of(p))}]
    for _, p0 in pts[-15:]:
        r = minimize(lambda p: -cmw(F_of(p)), p0, method="SLSQP", bounds=bnd, constraints=cons, options={"maxiter": 200, "ftol": 1e-10})
        v = np.interp(tsj, s2, F_of(r.x))
        if np.all(v >= lo - 1e-6) and np.all(v <= hi + 1e-6) and cmw(F_of(r.x)) > best[0]:
            best = (cmw(F_of(r.x)), tuple(r.x))
    p = best[1]
    print(f"family from the fits ({lab}; tau {np.exp(bnd[0][0]):.1f}-{np.exp(bnd[0][1]):.1f} h, beta {np.exp(bnd[1][0]):.2f}-{np.exp(bnd[1][1]):.2f}, t0 <= {bnd[2][1]:.2f} h):"
          f" {len(pts)} grid members in spec, Cmax / medium {pts[0][0] / cref:.3f} to {best[0] / cref:.3f}"
          f" (tau {np.exp(p[0]):.2f}, beta {np.exp(p[1]):.2f}, t0 {p[2]:.2f})")

print("widening scan (no lag): Cmax / medium of the worst member meeting the PCQS")
taus = [fits[(l, False)][0] for l in ("fast", "medium", "slow")]; bets = [fits[(l, False)][1] for l in ("fast", "medium", "slow")]
F2 = lambda p: weib(s2, 0.0, np.exp(p[0]), np.exp(p[1]), SMAX)
for w in (0.0, 0.10, 0.25, 0.40, 0.50, 1.00):
    bnd = [(np.log(min(taus) / (1 + w)), np.log(max(taus) * (1 + w))), (np.log(min(bets) / (1 + w)), np.log(max(bets) * (1 + w)))]
    pts = []
    for a in np.linspace(*bnd[0], 61):
        for b in np.linspace(*bnd[1], 61):
            F = F2((a, b)); v = np.interp(tsj, s2, F)
            if np.all(v >= lo - 1e-9) and np.all(v <= hi + 1e-9):
                pts.append((cmw(F), (a, b)))
    pts.sort(key=lambda x: x[0]); best = pts[-1]
    cons = [{"type": "ineq", "fun": lambda p: np.interp(tsj, s2, F2(p)) - lo}, {"type": "ineq", "fun": lambda p: hi - np.interp(tsj, s2, F2(p))}]
    for _, p0 in pts[-10:]:
        r = minimize(lambda p: -cmw(F2(p)), p0, method="SLSQP", bounds=bnd, constraints=cons)
        v = np.interp(tsj, s2, F2(r.x))
        if np.all(v >= lo - 1e-6) and np.all(v <= hi + 1e-6) and cmw(F2(r.x)) > best[0]:
            best = (cmw(F2(r.x)), tuple(r.x))
    Fb = F2(best[1])
    print(f"  widened {100 * w:3.0f} %: tau {np.exp(bnd[0][0]):.1f}-{np.exp(bnd[0][1]):.1f} h, beta {np.exp(bnd[1][0]):.2f}-{np.exp(bnd[1][1]):.2f}: max {best[0] / cref:.3f}"
          f" (tau {np.exp(best[1][0]):.2f}, beta {np.exp(best[1][1]):.2f}; F at 2, 6, 18 h = {[round(100 * float(np.interp(t, s2, Fb)), 1) for t in (2, 6, 18)]})")
print(f"medium lot under the convolution: Cmax {300 * cref * 1000:.0f} ng/mL for 300 mg (Zidan: predicted 3120, observed 2940)")
