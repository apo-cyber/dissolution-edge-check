"""Upper side of the f2 premise in continuous time (supremum), by an exact reduction with no release-time grid; checks
f2_premise.txt.
For a fixed t*, C_F(t*) = int g(t* - s) dF(s) and all constraints (limits, f2) involve F only at the constraint times
tau_1 < ... < tau_K (sampling times up to the last specification time, plus the specification times). Given the values
y_k = F(tau_k), the best placement of each increment is at the point of its interval closest to t* - u0 (u0 = mode of
the Bateman function), so
   sup Cmax = sup_t* max_y  sum_k (y_k - y_{k-1}) w_k(t*),  w_k = max_{s in [tau_{k-1}, tau_k]} g(t* - s),
a linear objective in <= 15 variables with linear constraints and ONE convex quadratic constraint (f2). Solved for each
t* (grid of 800 + 81 refinement) by SLSQP (convex problem, analytic gradients); at the best t* a Kelley
cutting-plane LP gives an upper bound for that t* as a certificate (column 'cert'). This is the supremum in continuous time.
Variant PL: release uniform inside every interval (w_k = average of g over the interval; after the last time linear to
100 % at S_max) -> what the f2 tolerance alone allows when nothing happens between sampling times.
Inputs (specs, PK, read curves) are imported from this folder; Bateman, reference curve and solver are independent of f2_premise.py."""
import sys, numpy as np
from scipy.optimize import linprog, brentq, minimize
from public_specs import P
from public_specs_ref import REF
from reference_curves import REFERENCE_CURVES as R
SAMPLING = (0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 24)

def run(name, verbose=False):
    spec0, th, tmax = next((sp, t, tm) for n_, sp, t, tm, _ in P if n_ == name)
    ke = np.log(2) / th; ka = brentq(lambda k: np.log(k / ke) / (k - ke) - tmax, ke * 1.0001, 200)
    g = lambda x: np.where(np.asarray(x) > 0, ka * (np.exp(-ke * np.clip(x, 0, None)) - np.exp(-ka * np.clip(x, 0, None))) / (ka - ke), 0.0)
    Gi = lambda x: np.where(np.asarray(x) > 0, ka / (ka - ke) * ((1 - np.exp(-ke * np.clip(x, 0, None))) / ke - (1 - np.exp(-ka * np.clip(x, 0, None))) / ka), 0.0)
    u0 = np.log(ka / ke) / (ka - ke)
    last = spec0[-1][0]; smax = 1.5 * last
    pts = R[REF[name]]; tt = np.array([a for a, _ in pts], float); ff = np.minimum(np.maximum.accumulate([b for _, b in pts]), 1.0)
    k = tt <= smax; tt, ff = tt[k], ff[k]
    if tt[-1] < smax: tt, ff = np.r_[tt, smax], np.r_[ff, 1.0]
    else: ff[-1] = 1.0                                        # as code/ref_cdf: complete at S_max
    ref = lambda t: np.interp(t, tt, ff)
    # reference Cmax: exact for a piecewise-linear F: C(t) = sum slope_i [Gi(t - a_i) - Gi(t - b_i)]
    sl = np.diff(ff) / np.diff(tt)
    tfine = np.linspace(0.01, smax + 8 / ke, 40001)
    cref = max(np.sum(sl * (Gi(t - tt[:-1]) - Gi(t - tt[1:]))) for t in tfine)
    tk = np.array([t for t in SAMPLING if t <= last + 1e-9]); rk = ref(tk)
    ts = np.array([t for t, _, _ in spec0]); rv = ref(ts)
    tau = np.unique(np.r_[tk, ts]); K = tau.size
    isamp = [int(np.argmin(abs(tau - t))) for t in tk]; ispec = [int(np.argmin(abs(tau - t))) for t in ts]
    specs = {"public": spec0, "+/-10": [(t, max(0.0, v - .10), min(1.0, v + .10)) for t, v in zip(ts, rv)],
             "+/-5": [(t, max(0.0, v - .05), min(1.0, v + .05)) for t, v in zip(ts, rv)]}
    lo_e = np.r_[0.0, tau]; hi_e = np.r_[tau, smax]           # K + 1 intervals
    # objective in y (K values): sum_{k=0..K} (y_k - y_{k-1}) w_k with y_{-1} = 0, y_K = 1  ->  const + c'y
    def cvec(w): return w[:-1] - w[1:], w[-1]                 # c (len K), const
    A_mono = np.zeros((K - 1, K));
    for i in range(K - 1): A_mono[i, i] = 1; A_mono[i, i + 1] = -1
    S = np.zeros((tk.size, K));
    for i, j in enumerate(isamp): S[i, j] = 1
    out = {}
    for f2 in (50, 65, None):
        D = None if f2 is None else ((100 / 10 ** (f2 / 50)) ** 2 - 1) * tk.size / 1e4
        for var in ("pt", "PL"):
            if f2 is None and var == "PL": continue
            for lab, lim in specs.items():
                bnds = [(0, 1)] * K
                for j, (_, lo, hi) in zip(ispec, lim): bnds[j] = (lo, hi)
                cons = [{"type": "ineq", "fun": lambda y: -(A_mono @ y), "jac": lambda y: -A_mono}]
                if D is not None:
                    cons.append({"type": "ineq", "fun": lambda y: D - np.sum((S @ y - rk) ** 2), "jac": lambda y: -2 * (S @ y - rk) @ S})
                y_start = np.clip(ref(tau), [b[0] for b in bnds], [b[1] for b in bnds])
                def wt(t):
                    if var == "pt": return g(t - np.clip(t - u0, lo_e, hi_e))
                    return (Gi(t - lo_e) - Gi(t - hi_e)) / (hi_e - lo_e)
                def at(t, y0=None):
                    c, c0 = cvec(wt(t))
                    r = minimize(lambda y: -(c @ y) * 10, y_start if y0 is None else y0, jac=lambda y: -c * 10, method="SLSQP", bounds=bnds, constraints=cons, options={"maxiter": 300, "ftol": 1e-12})
                    y = r.x
                    feas = np.all(A_mono @ y <= 1e-8) and (D is None or np.sum((S @ y - rk) ** 2) <= D * (1 + 1e-7))
                    if not feas:                                   # retry from the centre
                        r = minimize(lambda y: -(c @ y) * 10, y_start, jac=lambda y: -c * 10, method="SLSQP", bounds=bnds, constraints=cons, options={"maxiter": 500, "ftol": 1e-12}); y = r.x
                        feas = np.all(A_mono @ y <= 1e-8) and (D is None or np.sum((S @ y - rk) ** 2) <= D * (1 + 1e-7))
                    return (c0 + c @ y if feas else -np.inf), y
                def certify(t):                                    # Kelley LP at t: rigorous upper bound for this t
                    c, c0 = cvec(wt(t)); cA, cb = [], []
                    for _ in range(3000):
                        A = np.vstack([A_mono] + ([np.array(cA)] if cA else [])); b = np.r_[np.zeros(K - 1), cb]
                        r = linprog(-c, A_ub=A, b_ub=b, bounds=bnds, method="highs"); y = r.x
                        if D is None: break
                        d = S @ y - rk; q = d @ d
                        if q <= D * (1 + 1e-5): break
                        ys = d * np.sqrt(D / q); cA.append(ys @ S); cb.append(D + ys @ rk)
                        cA.append(2 * d @ S); cb.append(D - q + 2 * d @ (S @ y))
                    return c0 + c @ y
                tg = np.linspace(0.02, smax + 6 / ke, 800)
                vals = []; yprev = None
                for t in tg:
                    v, y = at(t, yprev); vals.append(v); yprev = y if np.isfinite(v) else None
                i = int(np.argmax(vals)); tb = tg[i]; vb, yb = at(tb)
                for t in np.linspace(tg[max(i - 1, 0)], tg[min(i + 1, tg.size - 1)], 81):
                    v, y = at(t, yb)
                    if v > vb: tb, vb, yb = t, v, y
                ubk = certify(tb)
                dev = 100 * (S @ yb - rk)
                out[(f2, var, lab)] = (vb / cref, tb, yb, dev, ubk / cref)
    return name, tk, tau, out

if __name__ == "__main__":
    names = [p[0] for p in P if not p[0].startswith("propranolol")]
    from multiprocessing import Pool
    with Pool(7) as pool: res = pool.map(run, names)
    code = {}  # values printed in code/f2_premise.txt, highest: (f2, lab) per product, for comparison
    import re
    txt = open("f2_premise.txt").read().split("\n")
    cur = None
    for ln in txt:
        if "sampling times)" in ln and not ln.startswith(" "): cur = ln.rsplit(" (", 1)[0]
        m = re.match(r"\s+f2>=(\d+) \| public: ([\d.]+) / .*\+/-10: ([\d.]+) / .*\+/-5: ([\d.]+) /", ln)
        if m and cur: code[(cur, int(m.group(1)))] = [float(m.group(i)) for i in (2, 3, 4)]
    print("Highest Cmax / originator. 'sup' = exact reduction (continuous time); 'code' = code/f2_premise.txt; 'PL' = release uniform between sampling times")
    for name, tk, tau, out in res:
        print(f"{name} ({tk.size} sampling times)")
        for f2 in (50, 65):
            for j, lab in enumerate(("public", "+/-10", "+/-5")):
                v = out[(f2, "pt", lab)]; pl = out[(f2, "PL", lab)]; c = code[(name, f2)][j]
                print(f"  f2>={f2} {lab:6s}: sup {v[0]:.3f} (cert {v[4]:.3f}, t* {v[1]:.2f})  code {c:.3f}  diff {v[0] - c:+.3f} | PL {pl[0]:.3f} | no f2 {out[(None, 'pt', lab)][0]:.3f} | dev (points) of the sup lot at sampling times {np.round(v[3], 1).tolist()}")
    for f2 in (50, 65):
        for var in ("pt", "PL"):
            for lab in ("public", "+/-10", "+/-5"):
                x = [o[(f2, var, lab)][0] for *_, o in res]
                print(f"SUMMARY f2>={f2} {var} {lab:6s}: {min(x):.2f}-{max(x):.2f} ({sum(a > 1.25 for a in x)} above 1.25)   [{min(x):.3f}, {max(x):.3f}]")
    for lab in ("public", "+/-10", "+/-5"):
        x = [o[(None, "pt", lab)][0] for *_, o in res]
        print(f"SUMMARY no f2 (any shape; Table 4: 1.49-2.42 / 1.50-2.21 / 1.44-2.04) {lab:6s}: {min(x):.2f}-{max(x):.2f}")
