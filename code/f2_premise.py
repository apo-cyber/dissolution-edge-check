"""f2 premise (the premise used in practice): admitted lots whose profile is similar
to the target by the similarity factor, f2 >= 50, at all sampling times of the originator's curve up to the last
specification time (0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 24 h as available). f2 >= 50 is equivalent to a mean
squared difference of at most 99 (in %^2), a convex quadratic constraint on the cumulative release y_k = F(t_k).
The highest admitted Cmax is found, for each t, by a linear program over release-time masses with Kelley cutting planes
for the quadratic constraint, each cut tangent to the constraint's boundary where the segment from the target to the
LP solution meets it (cuts are valid for every t and limit, and are pooled per product and f2 level); the lowest by the
epigraph LP with the same cuts. Converged when the f2 of the LP solution is within 0.05 of the bound.
Also f2 >= 65 (mean squared difference <= 24.1, about 5 points on average). Upper and lower side, public / +/-10 / +/-5
limits, S_MAX = 1.5 x last time, Cmax / originator. Model and conventions as public_specs_ref.py / design_rules.py."""
import numpy as np
from multiprocessing import Pool
from scipy.optimize import linprog
from spec_range import ka_from_tmax, g, _cons
from public_specs import P
from public_specs_ref import REF, ref_cdf
from reference_curves import REFERENCE_CURVES as R
from design_rules import SAMPLING

PRODUCTS = [p[0] for p in P if not p[0].startswith("propranolol")]
LEVELS = {50: 99.0, 65: None}


def msd_limit(f2):
    return (100.0 / 10 ** (f2 / 50.0)) ** 2 - 1.0                 # f2 = 50 log10(100 / sqrt(1 + msd))


class Pool2:
    def __init__(self): self.A, self.b = [], []


def solve(s, spec, ka, ke, tk, rk, msd, tgrid, tfine, sense, pool):
    A0, b0 = _cons(s, spec)
    Y = np.array([(s <= t + 1e-9).astype(float) for t in tk])      # y = Y p
    D = msd * len(tk) / 1e4                                        # sum of squared differences in fraction units
    tol = D * 0.001
    def add_cut(p):
        d = Y @ p - rk; q = d @ d
        if q <= D + tol: return False
        ys = d * np.sqrt(D / q)                                    # boundary point (relative to r) on the segment
        pool.A.append(ys @ Y); pool.b.append(D + ys @ rk)          # (ys)'(y - r) <= D  ->  ys' Y p <= D + ys' r
        return True
    n = s.size
    def mats():
        return (np.vstack([A0] + ([np.array(pool.A)] if pool.A else [])), np.r_[b0, pool.b])
    if sense == "max":
        def at(t):
            c = -g(t - s, ka, ke)
            for _ in range(200):
                A, b = mats()
                r = linprog(c, A_ub=A, b_ub=b, A_eq=np.ones((1, n)), b_eq=[1.0], bounds=(0, None), method="highs")
                if r.status != 0: return -np.inf, None
                if not add_cut(r.x): return -r.fun, r.x
            return -r.fun, r.x
        vals = [(t,) + at(t) for t in tgrid]
        k = int(np.argmax([v[1] for v in vals])); step = tgrid[1] - tgrid[0]
        best = (vals[k][1], vals[k][2])
        for t in np.linspace(tgrid[k] - step, tgrid[k] + step, 11):
            v, p = at(max(t, 1e-3))
            if v > best[0]: best = (v, p)
        p = best[1]
    else:
        G = g(tgrid[:, None] - s[None, :], ka, ke)
        for _ in range(200):
            A, b = mats()
            A = np.vstack([np.hstack([G, -np.ones((tgrid.size, 1))]), np.hstack([A, np.zeros((A.shape[0], 1))])])
            b = np.r_[np.zeros(tgrid.size), b]
            r = linprog(np.r_[np.zeros(n), 1.0], A_ub=A, b_ub=b, A_eq=np.r_[np.ones(n), 0.0][None], b_eq=[1.0],
                        bounds=[(0, None)] * n + [(None, None)], method="highs")
            p = r.x[:n]
            if not add_cut(p): break
    y = Y @ p; f2 = 50 * np.log10(100 / np.sqrt(1 + np.mean((100 * (y - rk)) ** 2)))
    return (g(tfine[:, None] - s[None, :], ka, ke) @ p).max(), f2, p


def run(name):
    spec0, th, tmax = next((sp, t, tm) for n_, sp, t, tm, _ in P if n_ == name)
    ke = np.log(2) / th; ka = ka_from_tmax(tmax, ke)
    last = spec0[-1][0]; smax = 1.5 * last
    s = np.linspace(0, smax, 601); tf = np.linspace(0.01, smax + 8 / ke, 4000)
    Fr = ref_cdf(R[REF[name]], smax, s); cref = (g(tf[:, None] - s[None, :], ka, ke) @ np.diff(np.r_[0.0, Fr])).max()
    tk = np.array([t for t in SAMPLING if t <= last + 1e-9]); rk = np.interp(tk, s, Fr)
    ts = np.array([t for t, _, _ in spec0]); rv = np.interp(ts, s, Fr)
    specs = {"public": spec0, "+/-10": [(t, max(0.0, v - 0.10), min(1.0, v + 0.10)) for t, v in zip(ts, rv)],
             "+/-5": [(t, max(0.0, v - 0.05), min(1.0, v + 0.05)) for t, v in zip(ts, rv)]}
    out = {}
    for f2 in (50, 65):
        msd = msd_limit(f2); pool = Pool2()
        for lab, lim in specs.items():
            hi_, f2h, _ = solve(s, lim, ka, ke, tk, rk, msd, np.linspace(0.05, smax + 6 / ke, 120), tf, "max", pool)
            lo_, f2l, _ = solve(s, lim, ka, ke, tk, rk, msd, np.linspace(0.05, smax + 8 / ke, 250), tf, "min", pool)
            out[(f2, lab)] = (hi_ / cref, lo_ / cref, f2h, f2l)
    return name, len(tk), out


if __name__ == "__main__":
    with Pool(7) as pool:
        res = pool.map(run, PRODUCTS)
    print("f2 premise: admitted lots with f2 >= 50 (or 65) against the originator at its sampling times up to the last")
    print("specification time. Highest / lowest Cmax relative to the originator (f2 of the extreme lot in brackets).")
    for name, nk, out in res:
        print(f"{name} ({nk} sampling times)", flush=True)
        for f2 in (50, 65):
            print(f"  f2>={f2} | " + " | ".join(f"{lab}: {v[0]:.3f} / {v[1]:.3f} [{v[2]:.0f}, {v[3]:.0f}]" for (ff, lab), v in out.items() if ff == f2))
    print("\nSummary over seven products: highest range (number above 1.25) | lowest range (number below 0.80)")
    for f2 in (50, 65):
        for lab in ("public", "+/-10", "+/-5"):
            hi_ = [o[(f2, lab)][0] for _, _, o in res]; lo_ = [o[(f2, lab)][1] for _, _, o in res]
            print(f"  f2>={f2} {lab:6s}: {min(hi_):.2f}-{max(hi_):.2f} ({sum(x > 1.25 for x in hi_)}) | {min(lo_):.2f}-{max(lo_):.2f} ({sum(x < 0.80 for x in lo_)})")
