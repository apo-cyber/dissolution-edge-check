"""Additional premises for the lamotrigine case (zidan_case.py): Weibull WITHOUT lag (t0 = 0), with beta <= 6 and <= 1,
and stretched copies of the medium curve when the limits are relaxed by the reading tolerance (1 and 2 points),
because the medium curve as read (10.8 % at 2 h, 78.3 % at 18 h) is itself slightly outside the PCQS."""
import numpy as np
from scipy.optimize import minimize
from zidan_case import u, h, SPEC, SMAX, TM, T7, MED, curve
from weibull_edges import weib

s2 = np.linspace(0, SMAX, 2701); tf2 = np.linspace(0, SMAX + 150, 6001); G2 = u(tf2[:, None] - s2[None, :])
cmw = lambda F: (G2 @ np.diff(np.r_[0.0, h(F)])).max()
cref = cmw(curve(T7, MED, s2))
tsj = np.array([t for t, _, _ in SPEC]); lo = np.array([l for _, l, _ in SPEC]); hi = np.array([x for _, _, x in SPEC])
F_of = lambda p: weib(s2, 0.0, np.exp(p[0]), np.exp(p[1]), SMAX)
for bmax in (6.0, 1.0):
    bnd = [(np.log(0.03 * TM), np.log(4 * TM)), (np.log(0.25), np.log(bmax))]
    pts = []
    for lt in np.linspace(*bnd[0], 121):
        for lb in np.linspace(*bnd[1], 81):
            F = F_of((lt, lb)); v = np.interp(tsj, s2, F)
            if np.all(v >= lo - 1e-9) and np.all(v <= hi + 1e-9):
                pts.append((cmw(F), (lt, lb)))
    if not pts:
        print(f"Weibull without lag, beta <= {bmax:g}: no member meets the limits"); continue
    pts.sort(key=lambda x: x[0]); best = pts[-1]; worst = pts[0]
    cons = [{"type": "ineq", "fun": lambda p: np.interp(tsj, s2, F_of(p)) - lo}, {"type": "ineq", "fun": lambda p: hi - np.interp(tsj, s2, F_of(p))}]
    for _, p0 in pts[-25:]:
        r = minimize(lambda p: -cmw(F_of(p)), p0, method="SLSQP", bounds=bnd, constraints=cons, options={"maxiter": 200, "ftol": 1e-10})
        v = np.interp(tsj, s2, F_of(r.x))
        if np.all(v >= lo - 1e-6) and np.all(v <= hi + 1e-6) and cmw(F_of(r.x)) > best[0]:
            best = (cmw(F_of(r.x)), tuple(r.x))
    p = best[1]; Fw = F_of(p)
    print(f"Weibull without lag, beta <= {bmax:g}: Cmax / medium from {worst[0] / cref:.3f} (grid) to {best[0] / cref:.3f}"
          f" (tau {np.exp(p[0]):.2f} h, beta {np.exp(p[1]):.2f}; F at 2, 6, 18 h = {[round(100 * float(np.interp(t, s2, Fw)), 1) for t in (2, 6, 18)]})")
sl = np.linspace(0, 8 * SMAX, 8641); Fl = curve(T7, MED, sl)
tfl = np.linspace(0, 8 * SMAX + 150, 12001)
cml = lambda F: (u(tfl[:, None] - sl[None, :]) @ np.diff(np.r_[0.0, h(F)])).max()
crl = cml(Fl)
th = np.exp(np.linspace(np.log(0.2), np.log(5), 4001))
for tol in (0.01, 0.02):
    ok = [x for x in th if all(lo_ - tol - 1e-9 <= np.interp(t / x, sl, Fl) <= hi_ + tol + 1e-9 for t, lo_, hi_ in SPEC)]
    if not ok:
        print(f"stretched medium, limits relaxed by {100 * tol:.0f} points: no theta"); continue
    c3 = [cml(np.where(sl >= SMAX, 1.0, np.interp(sl / x, sl, Fl))) / crl for x in (min(ok), max(ok))]  # complete by S_MAX
    print(f"stretched medium, limits relaxed by {100 * tol:.0f} points: theta {min(ok):.3f}-{max(ok):.3f}, edges {min(c3):.3f}, {max(c3):.3f}")
