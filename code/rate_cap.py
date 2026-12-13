"""Rate-cap premise: an intermediate, physically interpretable premise between any shape and the
parametric families. Lots may have any shape, but their release rate never exceeds r times the steepest rate of the
target curve (seven products: the originator's curve as read, steepest segment; r = 1.5, 2, 3); it stays a linear
program (mass per release-time step <= r * rate * step). Highest and lowest admitted Cmax / originator for the public,
+/-10 and +/-5 limits at S_MAX = 1.5 x last time. Lamotrigine: the cap is on the ABSORPTION rate dFa/dt, at r times the
steepest absorption rate among the three observed lots (their correlation applied to the read profiles), LP in Fa.
Same model and conventions as public_specs_ref.py / design_rules.py / zidan_case.py.
The steepest rate is taken from the READ points (slopes between consecutive read
times up to the last read time), not from the grid, so that the forced 100 % at S_MAX (bezafibrate) does not enter; a
second baseline excludes the first read interval (0-15 min), where five curves have their steepest segment. For
lamotrigine the absorption rate is the steepest slope of h(F) on the fine grid, h without the intercept 6.8e-4."""
import numpy as np
from multiprocessing import Pool
from scipy.optimize import linprog
from spec_range import ka_from_tmax, sup_cmax, min_cmax, cmax_of_cdf
from public_specs import P
from public_specs_ref import REF, ref_cdf
from reference_curves import REFERENCE_CURVES as R

PRODUCTS = [p[0] for p in P if not p[0].startswith("propranolol")]
CAPS = (1.5, 2.0, 3.0)


def run(name):
    spec0, th, tmax = next((sp, t, tm) for n_, sp, t, tm, _ in P if n_ == name)
    ke = np.log(2) / th; ka = ka_from_tmax(tmax, ke)
    smax = 1.5 * spec0[-1][0]
    s = np.linspace(0, smax, 601); tg = np.linspace(0.05, smax + 8 / ke, 400); tf = np.linspace(0.01, smax + 8 / ke, 4000)
    Fr = ref_cdf(R[REF[name]], smax, s); cref = cmax_of_cdf(Fr, s, ka, ke, tf)
    tp = np.array([p[0] for p in R[REF[name]]], float); vp = np.minimum(np.maximum.accumulate([p[1] for p in R[REF[name]]]), 1.0)
    keep = tp <= smax; tp, vp = tp[keep], vp[keep]
    sl_ = np.diff(vp) / np.diff(tp)
    rate_all, rate_x1 = float(np.max(sl_)), float(np.max(sl_[1:]))
    ts = np.array([t for t, _, _ in spec0]); rv = np.interp(ts, s, Fr)
    specs = {"public": spec0, "+/-10": [(t, max(0.0, v - 0.10), min(1.0, v + 0.10)) for t, v in zip(ts, rv)],
             "+/-5": [(t, max(0.0, v - 0.05), min(1.0, v + 0.05)) for t, v in zip(ts, rv)]}
    out = {}
    for base, rate in (("all", rate_all), ("x1", rate_x1)):
      for lab, lim in specs.items():
        for r in CAPS:
            ub = r * rate * (s[1] - s[0])
            _, hi_, _ = sup_cmax(s, lim, ka, ke, tg, tf, ub)
            _, lo_, _ = min_cmax(s, lim, ka, ke, np.linspace(0.05, smax + 8 / ke, 300), tf, ub)
            out[(base, lab, r)] = (hi_ / cref, lo_ / cref)
    return name, (rate_all, rate_x1), out


def lamotrigine():
    from zidan_case import u, h, SMAX, T7, MED, T2, FAST, SLOW, curve
    sg_ = np.linspace(0, 18.0, 721); ds = sg_[1] - sg_[0]
    s2 = np.linspace(0, SMAX, 2701); tf2 = np.linspace(0, SMAX + 150, 6001)
    cref = (u(tf2[:, None] - s2[None, :]) @ np.diff(np.r_[0.0, h(curve(T7, MED, s2))])).max()
    h0 = lambda x: np.minimum(1.0, 2.3 * np.asarray(x) - 1.3 * np.asarray(x) ** 2)
    rates = {lab: float(np.max(np.diff(h0(curve(tt, vv, s2)))) / (s2[1] - s2[0])) for lab, tt, vv in (("fast", T2, FAST), ("medium", T7, MED), ("slow", T2, SLOW))}
    rmax = max(rates.values())
    lines = [f"  steepest absorption rate of the observed lots (h^-1): " + ", ".join(f"{k} {v:.3f}" for k, v in rates.items())]
    A = [(sg_ <= 2 + 1e-9).astype(float), (sg_ <= 6 + 1e-9).astype(float)]; b = [float(h(0.10)), float(h(0.45))]
    tfine = np.linspace(0, 60, 6001)
    for r in CAPS:
        ub = r * rmax * ds; best = (-1, None)
        for t in np.linspace(0, 40, 401):
            res = linprog(-u(t - sg_), A_ub=np.array(A), b_ub=b, A_eq=np.ones((1, sg_.size)), b_eq=[1.0], bounds=(0, ub), method="highs")
            if res.status == 0 and -res.fun > best[0]: best = (-res.fun, res.x)
        q = best[1]; hi_ = (u(tfine[:, None] - sg_[None, :]) @ q).max()
        # lowest: epigraph LP
        tg = np.linspace(0, 60, 1201); U = u(tg[:, None] - sg_[None, :]); n = sg_.size
        A_ub = np.vstack([np.hstack([U, -np.ones((tg.size, 1))]), np.hstack([np.array(A), np.zeros((2, 1))])])
        res = linprog(np.r_[np.zeros(n), 1.0], A_ub=A_ub, b_ub=np.r_[np.zeros(tg.size), b], A_eq=np.r_[np.ones(n), 0.0][None], b_eq=[1.0],
                      bounds=[(0, ub)] * n + [(None, None)], method="highs")
        lo_ = (u(tfine[:, None] - sg_[None, :]) @ res.x[:n]).max()
        Fa = np.cumsum(q); lines.append(f"  cap {r:.1f} x: highest {hi_ / cref:.3f} (Fa at 2, 6, 10, 18 h = {[round(float(np.interp(x, sg_, Fa)), 2) for x in (2, 6, 10, 18)]}), lowest {lo_ / cref:.3f}")
    return lines


if __name__ == "__main__":
    with Pool(7) as pool:
        res = pool.map(run, PRODUCTS)
    print("Rate-cap premise: highest / lowest admitted Cmax relative to the originator; cap = r x steepest rate of the originator's")
    print("curve between read points (base 'all'), or excluding the first read interval (base 'x1').")
    for name, (ra, rx), out in res:
        print(f"{name} (steepest rate {100 * ra:.1f} %/h; excluding the first interval {100 * rx:.1f} %/h)")
        for base in ("all", "x1"):
            for lab in ("public", "+/-10", "+/-5"):
                print(f"  {base:3s} {lab:6s} | " + " | ".join(f"r {r:.1f}: {out[(base, lab, r)][0]:.3f} / {out[(base, lab, r)][1]:.3f}" for r in CAPS))
    print("\nSummary over seven products: range of the highest (number above 1.25) and of the lowest (number below 0.80)")
    for base in ("all", "x1"):
        for lab in ("public", "+/-10", "+/-5"):
            for r in CAPS:
                hi_ = [o[(base, lab, r)][0] for _, _, o in res]; lo_ = [o[(base, lab, r)][1] for _, _, o in res]
                print(f"  {base:3s} {lab:6s} r {r:.1f}: highest {min(hi_):.2f}-{max(hi_):.2f} ({sum(x > 1.25 for x in hi_)}) | lowest {min(lo_):.2f}-{max(lo_):.2f} ({sum(x < 0.80 for x in lo_)})")
    print("\nLamotrigine, cap on the absorption rate (r x steepest of the observed lots), Cmax / medium lot:")
    for l in lamotrigine():
        print(l)
