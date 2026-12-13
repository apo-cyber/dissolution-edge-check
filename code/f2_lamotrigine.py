"""f2 premise for the lamotrigine case: admitted lots (PCQS) with f2 >= 50 (and >= 65) against the medium lot at its
sampling times up to 18 h (1, 2, 3, 4, 6, 9, 12, 18 h). Because the correlation Fa = h(F) is nonlinear, the problem is
not convex. The highest Cmax is computed in continuous time by sup_reduced (reduction to the values at the sampling
times) and checked by direct simulation of the lot found; the lowest is searched by SLSQP over release
increments on a 0.25 h grid from several starting profiles (an upper bound on the true minimum). Model as zidan_case.py."""
import numpy as np
from scipy.optimize import minimize
from zidan_case import u, h, SMAX, T7, MED, T2, FAST, SLOW, curve
from weibull_edges import weib

ds = 0.25; s = np.arange(0, SMAX + 1e-9, ds); n = s.size
tk = np.array([1, 2, 3, 4, 6, 9, 12, 18.0]); rk = np.interp(tk, T7, np.array(MED) / 100)
tf = np.linspace(0, SMAX + 150, 3001); G = u(tf[:, None] - s[None, :])
Fm = curve(T7, MED, s); cref = (G @ np.diff(np.r_[0.0, h(Fm)])).max()
idx = lambda t: int(round(t / ds))
def F_of(d): return np.cumsum(d)
def cm(F): return (G @ np.diff(np.r_[0.0, h(F)])).max()
def msd(F): return np.mean((100 * (F[[idx(t) for t in tk]] - rk)) ** 2)
def run(f2, sense):
    lim = (100.0 / 10 ** (f2 / 50.0)) ** 2 - 1.0
    cons = [{"type": "ineq", "fun": lambda d: 0.10 - F_of(d)[idx(2)]},
            {"type": "ineq", "fun": lambda d: 0.45 - F_of(d)[idx(6)]},
            {"type": "ineq", "fun": lambda d: F_of(d)[idx(18)] - 0.80},
            {"type": "ineq", "fun": lambda d: 1.0 - np.sum(d)},
            {"type": "ineq", "fun": lambda d: lim - msd(F_of(d))}]
    starts = []
    for F0 in (curve(T7, MED, s), curve(T2, FAST, s), curve(T2, SLOW, s), weib(s, 0, 8.65, 2.14, SMAX), weib(s, 0, 6.54, 6.0, SMAX),
               weib(s, 0, 12.3, 1.25, SMAX), np.clip((s - 4) / 12, 0, 1),
               np.interp(s, [0, 6, 9, 9.25, 18, SMAX], [0, 0, 0.319, 0.70, 0.80, 1.0]),
               np.interp(s, [0, 6, 9, 9.25, 18, SMAX], [0, 0, 0.319, 0.62, 0.80, 1.0]),
               np.interp(s, [0, 4, 6, 6.25, 18, SMAX], [0, 0.1, 0.19, 0.6, 0.80, 1.0])):
        F0 = np.clip(np.minimum(F0, np.interp(s, [0, 2, 6, SMAX], [0, 0.099, 0.449, 1.0]) if sense == "max" else F0), 0, 1)
        starts.append(np.diff(np.r_[0.0, np.maximum.accumulate(F0)]))
    best = None
    for d0 in starts:
        obj = (lambda d: -cm(F_of(d))) if sense == "max" else (lambda d: cm(F_of(d)))
        r = minimize(obj, d0, method="SLSQP", bounds=[(0, None)] * n, constraints=cons, options={"maxiter": 400, "ftol": 1e-10})
        F = F_of(r.x)
        ok = F[idx(2)] <= 0.1 + 1e-4 and F[idx(6)] <= 0.45 + 1e-4 and F[idx(18)] >= 0.8 - 1e-4 and msd(F) <= lim + 1e-2 and F[-1] <= 1 + 1e-6
        if ok:
            v = cm(F)
            if best is None or (v > best[0] if sense == "max" else v < best[0]): best = (v, F)
    v, F = best
    return v / cref, 50 * np.log10(100 / np.sqrt(1 + msd(F))), [round(100 * float(F[idx(t)]), 1) for t in (2, 4, 6, 9, 12, 18)]

def sup_reduced(f2, starts=150, seed=1):
    """Highest Cmax in continuous time. u is decreasing and h increasing, so for given values y at the
    sampling times the Fa-increment of each interval is fixed, and Cmax just after t_{k-1} is largest when every earlier
    increment is released at the right end of its interval and the increment of (t_{k-1}, t_k] just after t_{k-1}.
    The supremum is then max over k of an 8-variable problem in y, solved by SLSQP from many random starts (so a
    lower bound on the supremum, but one that does not move with the starts). The value is a supremum: the lot that
    attains it releases a step just after a sampling time."""
    D = ((100.0 / 10 ** (f2 / 50.0)) ** 2 - 1.0) * tk.size / 1e4
    rng = np.random.default_rng(seed); out = []
    for k in range(tk.size + 1):
        ts = 0.0 if k == 0 else tk[k - 1]
        w = np.array([u(ts - tk[j]) if j < k else (u(0.0) if j == k else 0.0) for j in range(tk.size + 1)], float)
        val = lambda y: float(np.diff(np.r_[0.0, h(y), 1.0]) @ w)
        cons = [{"type": "ineq", "fun": lambda y: np.diff(y)}, {"type": "ineq", "fun": lambda y: 0.10 - y[1]},
                {"type": "ineq", "fun": lambda y: 0.45 - y[4]}, {"type": "ineq", "fun": lambda y: y[7] - 0.80},
                {"type": "ineq", "fun": lambda y: D - np.sum((y - rk) ** 2)}]
        best = (-1.0, None)
        for i in range(starts):
            y0 = rk.copy() if i == 0 else np.sort(np.clip(rk + rng.normal(0, 0.12, tk.size), 0, 1))
            y0[1] = min(y0[1], 0.1); y0[0] = min(y0[0], y0[1]); y0[7] = max(y0[7], 0.8)
            y = minimize(lambda y: -val(y), y0, method="SLSQP", bounds=[(0, 1)] * tk.size, constraints=cons,
                         options={"maxiter": 500, "ftol": 1e-12}).x
            ok = (np.all(np.diff(y) >= -1e-7) and y[1] <= 0.1 + 1e-7 and y[4] <= 0.45 + 1e-7 and y[7] >= 0.8 - 1e-7
                  and np.sum((y - rk) ** 2) <= D * (1 + 1e-6))
            if ok and val(y) > best[0]: best = (val(y), y)
        out.append((best[0], ts, best[1]))
    return out

def check_lot(y, step_at):
    """Direct check on a 0.0025 h grid: hold the sampling-time values, release the next increment at step_at."""
    g = np.arange(0, SMAX + 1e-9, 0.0025); F = np.zeros_like(g)
    for t, v in zip(tk, y): F[g >= t - 1e-9] = v
    nxt = np.searchsorted(tk, step_at + 1e-9)
    if nxt < tk.size: F[(g >= step_at + 0.0025 - 1e-9) & (g < tk[nxt] - 1e-9)] = y[nxt]
    F[-1] = 1.0

    dq = np.diff(np.r_[0.0, h(F)]); nz = np.nonzero(dq)[0]
    c = max(float(u(t - g[nz]) @ dq[nz]) for t in np.arange(0, SMAX + 60, 0.0025))
    yk = np.array([F[int(round(t / 0.0025))] for t in tk])
    return c, 50 * np.log10(100 / np.sqrt(1 + np.mean((100 * (yk - rk)) ** 2)))

if __name__ == "__main__":
    gf = np.arange(0, SMAX + 1e-9, 0.0025); dqm = np.diff(np.r_[0.0, h(curve(T7, MED, gf))]); nzm = np.nonzero(dqm)[0]
    cref_f = max(float(u(t - gf[nzm]) @ dqm[nzm]) for t in np.arange(0, SMAX + 60, 0.0025))
    print(f"Lamotrigine, f2 premise against the medium lot at 1, 2, 3, 4, 6, 9, 12, 18 h; medium-lot Cmax {cref_f * 3e5:.0f} ng/mL (300 mg)")
    print("Highest Cmax (continuous time, reduction to the values at the sampling times, 150 starts per interval):")
    for f2 in (50, 65):
        res = sup_reduced(f2); v, ts, y = max(res, key=lambda r: r[0])
        c, f = check_lot(y, ts)
        print(f"  f2>={f2} max: {v / cref_f:.3f} (peak just after {ts:g} h; F at 1, 2, 3, 4, 6, 9, 12, 18 h = {np.round(100 * y, 1).tolist()})")
        print(f"     by interval of the peak: {[round(r[0] / cref_f, 3) for r in res]}")
        print(f"     direct check of that lot (step 0.0025 h after {ts:g} h): Cmax / medium {c / cref_f:.3f}, f2 {f:.2f}")
    print("Lowest Cmax (SLSQP over release increments on a 0.25 h grid, 10 starts; an upper bound on the minimum):")
    for f2 in (50, 65):
        v, f, Fp = run(f2, "min")
        print(f"  f2>={f2} min: {v:.3f} (f2 of the lot {f:.1f}; F at 2, 4, 6, 9, 12, 18 h = {Fp})")
