"""Case study: Box 1 applied to the IVIVC-based specification of Zidan et al. 2025 (lamotrigine ER 300 mg tablets,
Eur J Pharm Biopharm 216:114874; author manuscript PMC12961606). All model inputs are taken from that paper:
  specification (PCQS): F(2 h) <= 10 %, F(6 h) <= 45 %, F(18 h) >= 80 %  (USP II, compendial medium)
  level A IVIVC (Table 6, USP II compendial): Fa = 6.8e-4 + 2.3 x - 1.3 x^2, x = fraction dissolved at the same time
      (point-to-point, time scale 1:1); here capped at 1 (reached at x = 0.767) and set to 0 at x = 0
  disposition (Table 4): two-compartment, Vc 40.33 L, k12 0.134 /h, k21 0.200 /h, CL 1.487 L/h; Fa is the fraction
      absorbed into the central compartment (deconvolution), so C(t) = Dose * sum dFa(s) * u(t - s) with the
      two-compartment unit impulse response u. Dose cancels in the ratios.
  dissolution curves read from Fig. 2A and Fig. 7 (zidan_digitize.txt).
This is a stand-in for their GastroPlus PBPK model; check: Cmax ratios of fast / slow to medium vs their Table 7.
Premises: any shape (LP in Fa, since the capped IVIVC maps the limits on F to limits on Fa one to one), Weibull with
lag on F (bounds as in the paper, t_m = 18 h), stretched medium curve F_ref(t / theta). Release complete by
S_MAX = 1.5 x 18 h = 27 h (medium curve extended linearly from 93.3 % at 24 h to 100 % at 27 h)."""
import numpy as np
from scipy.optimize import linprog, minimize
from weibull_edges import weib

VC, K12, K21, CL = 40.33, 0.134, 0.200, 1.487
K10 = CL / VC
_s, _p = K12 + K21 + K10, K21 * K10
AL = (_s + np.sqrt(_s ** 2 - 4 * _p)) / 2; BE = (_s - np.sqrt(_s ** 2 - 4 * _p)) / 2
def u(x):
    x = np.asarray(x, float); xc = np.clip(x, 0, None)
    return np.where(x >= 0, ((AL - K21) * np.exp(-AL * xc) + (K21 - BE) * np.exp(-BE * xc)) / ((AL - BE) * VC), 0.0)
def h(x):
    x = np.asarray(x, float)
    return np.where(x <= 0, 0.0, np.minimum(1.0, 6.8e-4 + 2.3 * x - 1.3 * x ** 2))

SPEC = [(2.0, 0.0, 0.10), (6.0, 0.0, 0.45), (18.0, 0.80, 1.0)]
SMAX, TM = 27.0, 18.0
T7 = [0, 1, 2, 3, 4, 6, 9, 12, 18, 24]
MED = [0, 4.0, 10.8, 13.9, 15.9, 19.0, 31.9, 52.0, 78.3, 93.3]          # Fig. 7 orange = Fig. 2A medium
EDGE7 = [0, 6.7, 21.0, 28.8, 30.9, 37.0, 59.2, 84.0, 98.4, 98.4]        # Fig. 7 green ("PCQS-edge", faster early-mid)
T2 = [0, 0.5, 1, 2, 3, 4, 6, 9, 12, 18, 24]
FAST = [0, 3.7, 4.8, 14.1, 21.1, 23.7, 31.7, 48.3, 72.1, 88.5, 96.0]
SLOW = [0, 2.3, 2.3, 5.5, 7.7, 9.2, 12.9, 20.9, 33.7, 55.5, 79.1]       # 1 h read as 2.0, set to 2.3 (monotone)

s = np.linspace(0, SMAX, 5401)                                          # 0.005 h
tf = np.linspace(0, SMAX + 150, 12001)
U = None
def curve(tt, vv, grid=s):
    t = list(tt) + [SMAX]; v = list(np.array(vv) / 100) + [1.0]
    return np.interp(grid, t, np.maximum.accumulate(v))
def cmax(F, grid=s):
    Fa = h(F); dq = np.diff(np.r_[0.0, Fa])
    return (u(tf[:, None] - grid[None, :]) @ dq).max()
def inspec(F, grid=s, tol=1e-9):
    return all(lo - tol <= np.interp(t, grid, F) <= hi + tol for t, lo, hi in SPEC)

if __name__ == "__main__":
    Fm = curve(T7, MED); cm_ref = cmax(Fm)
    print(f"two-compartment: alpha {AL:.4f} /h, beta {BE:.5f} /h (t1/2 {np.log(2) / BE:.1f} h); IVIVC Fa reaches 1 at x = 0.767")
    print("1. Check of the stand-in against Table 7 (Cmax relative to medium):")
    for lab, tt, vv, pred, obs in (("fast", T2, FAST, 3591 / 3120, 3630 / 2940), ("slow", T2, SLOW, 2993 / 3120, 2721 / 2940)):
        print(f"   {lab}: here {cmax(curve(tt, vv)) / cm_ref:.3f} | Zidan predicted {pred:.3f} | observed {obs:.3f}")
    print("2. Profiles against the specification (2 h <= 10, 6 h <= 45, 18 h >= 80):")
    for lab, tt, vv in (("medium (Fig 2A / Fig 7 orange)", T7, MED), ("Fig 7 green, 'PCQS-edge'", T7, EDGE7),
                        ("fast (Fig 2A)", T2, FAST), ("slow (Fig 2A)", T2, SLOW)):
        F = curve(tt, vv); v = [round(100 * float(np.interp(t, s, F)), 1) for t, _, _ in SPEC]
        print(f"   {lab:32s} {v} in spec: {inspec(F)} | Cmax / medium {cmax(F) / cm_ref:.3f}")
    # Zidan's edge check: centre and one edge
    ce = cmax(curve(T7, EDGE7)) / cm_ref
    print(f"3. Zidan's two tested inputs: ratio edge / centre {ce:.3f}")
    # PL edges
    ts = [0, 2, 6, 18]; fast = np.interp(s, ts + [SMAX], [0, .10, .45, 1.0, 1.0]); slow = np.interp(s, ts + [SMAX], [0, 0, 0, .80, 1.0])
    cf, cs = cmax(fast) / cm_ref, cmax(slow) / cm_ref
    print(f"4. PL edges: slow {cs:.3f}, fast {cf:.3f}, R {max(cf, cs) / min(cf, cs):.3f}")
    # stretched medium
    sl = np.linspace(0, 8 * SMAX, 8641); Fl = curve(T7, MED, sl)
    th = np.exp(np.linspace(np.log(0.2), np.log(5), 2001))
    ok = [x for x in th if all(lo - 1e-9 <= np.interp(t / x, sl, Fl) <= hi + 1e-9 for t, lo, hi in SPEC)]
    if ok:
        tfl = np.linspace(0, 8 * SMAX + 150, 12001)
        cml = lambda F: (u(tfl[:, None] - sl[None, :]) @ np.diff(np.r_[0.0, h(F)])).max()
        crl = cml(Fl); c3 = [cml(np.where(sl >= SMAX, 1.0, np.interp(sl / x, sl, Fl))) / crl for x in (min(ok), max(ok))]  # complete by S_MAX
        print(f"5. Stretched medium curve: theta {min(ok):.3f} to {max(ok):.3f}; edges {min(c3):.3f}, {max(c3):.3f}, R {max(c3) / min(c3):.3f}")
    else:
        print("5. Stretched medium curve: no theta meets all three limits (the medium curve itself does not)")
    # any shape: LP in Fa on a grid
    lim = [(2.0, float(h(0.10))), (6.0, float(h(0.45)))]
    sg_ = np.linspace(0, SMAX, 1081)
    A = [(sg_ <= t + 1e-9).astype(float) for t, _ in lim] + [-(sg_ <= 18 + 1e-9).astype(float)]
    b = [v for _, v in lim] + [-1.0]
    best = (-1, None, None)
    for t in np.linspace(0, SMAX + 10, 741):
        r = linprog(-u(t - sg_), A_ub=np.array(A), b_ub=b, A_eq=np.ones((1, sg_.size)), b_eq=[1.0], bounds=(0, None), method="highs")
        if r.status == 0 and -r.fun > best[0]:
            best = (-r.fun, r.x, t)
    q = best[1]; big = q > 0.01
    print(f"6. Any shape (LP in Fa): sup Cmax / medium {best[0] / cm_ref:.3f} = absorption of the whole dose at once"
          f" (masses {', '.join(f'{m:.2f} at {x:.2f} h' for x, m in zip(sg_[big], q[big]))}); IV-bolus bound u(0)/medium {float(u(0)) / cm_ref:.3f}")
    print(f"   limits in Fa: Fa(2) <= {lim[0][1]:.3f}, Fa(6) <= {lim[1][1]:.3f}, Fa(18) = 1")
    # Weibull with lag on F
    s2 = np.linspace(0, SMAX, 2701); tf2 = np.linspace(0, SMAX + 150, 6001); G2 = u(tf2[:, None] - s2[None, :])
    cmw = lambda F: (G2 @ np.diff(np.r_[0.0, h(F)])).max()
    cref2 = cmw(curve(T7, MED, s2))
    F_of = lambda p: weib(s2, p[0], np.exp(p[1]), np.exp(p[2]), SMAX)
    tsj = np.array([t for t, _, _ in SPEC]); lo = np.array([l for _, l, _ in SPEC]); hi = np.array([x for _, _, x in SPEC])
    for bmax in (6.0, 1.0):
        bnd = [(0, 0.6 * TM), (np.log(0.03 * TM), np.log(4 * TM)), (np.log(0.25), np.log(bmax))]
        pts = []
        for t0 in np.linspace(0, 0.6 * TM, 13):
            for lt in np.linspace(*bnd[1], 33):
                for lb in np.linspace(*bnd[2], 27):
                    F = F_of((t0, lt, lb)); v = np.interp(tsj, s2, F)
                    if np.all(v >= lo - 1e-9) and np.all(v <= hi + 1e-9):
                        pts.append((cmw(F), (t0, lt, lb)))
        pts.sort(key=lambda x: x[0]); bestw = pts[-1]
        cons = [{"type": "ineq", "fun": lambda p: np.interp(tsj, s2, F_of(p)) - lo}, {"type": "ineq", "fun": lambda p: hi - np.interp(tsj, s2, F_of(p))}]
        for _, p0 in pts[-25:]:
            r = minimize(lambda p: -cmw(F_of(p)), p0, method="SLSQP", bounds=bnd, constraints=cons, options={"maxiter": 200, "ftol": 1e-10})
            v = np.interp(tsj, s2, F_of(r.x))
            if np.all(v >= lo - 1e-6) and np.all(v <= hi + 1e-6) and cmw(F_of(r.x)) > bestw[0]:
                bestw = (cmw(F_of(r.x)), tuple(r.x))
        p = bestw[1]; Fw = F_of(p)
        print(f"7. Weibull with lag, beta <= {bmax:g}: max Cmax / medium {bestw[0] / cref2:.3f} (t0 {p[0]:.2f} h, tau {np.exp(p[1]):.2f} h, beta {np.exp(p[2]):.2f};"
              f" F at 2, 6, 18 h = {[round(100 * float(np.interp(t, s2, Fw)), 1) for t in (2, 6, 18)]})")
