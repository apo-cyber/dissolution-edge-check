"""Design use of Box 1: how far does the worst admitted lot (any shape, highest Cmax) fall
when one time point is added to the specification, and where should it go?

Both parts use the exact reduction of f2_reduced.py / allsampling_reduced.py: for a fixed peak time t*, the limits see
a lot only at the constraint times, and the increment of each interval between them is best placed at the point of the
interval closest to t* - m (m = mode of the unit response). For fixed t* this is a linear program in the values at the
constraint times; the supremum is its maximum over t*.

A. Seven ER products, originator +/- 5 points at the three specification times (Table 4); one time t_add is added with
   the originator's value +/- 5 there. Scan t_add on a 0.5 h grid; then a second time is added greedily.
B. Lamotrigine (Zidan et al.): the published limits (2 h <= 10 %, 6 h <= 45 %, 18 h >= 80 %); one time t_add is added
   with a window of +/- 10 points around the medium lot as read (also upper only and lower only). Because the correlation
   h is increasing, limits on F map to limits on Fa = h(F) and the problem is a linear program in Fa. Unit response:
   absorbed fraction entering the circulation directly (u, mode 0) and through a first-order absorption step, ka = 1 /h."""
import numpy as np
from scipy.optimize import linprog, brentq
from public_specs import P
from public_specs_ref import REF
from reference_curves import REFERENCE_CURVES as R
from zidan_case import h, SMAX as LSMAX, T7, MED, AL, BE, K21, VC

SAMPLING = (0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 24)


def sup_reduced(K, m, tau, lo, hi, smax, tgrid):
    """max over t* of the LP: values y at constraint times tau within [lo, hi], non-decreasing, 1 at smax."""
    tau = np.asarray(tau, float); n = tau.size
    lo_e = np.r_[0.0, tau]; hi_e = np.r_[tau, smax]
    A = np.zeros((n - 1, n))
    for i in range(n - 1): A[i, i] = 1; A[i, i + 1] = -1
    bnds = list(zip(lo, hi))
    def val(t):
        w = K(t - np.clip(t - m, lo_e, hi_e)); c = w[:-1] - w[1:]
        r = linprog(-c, A_ub=A if n > 1 else None, b_ub=np.zeros(n - 1) if n > 1 else None, bounds=bnds, method="highs")
        return (w[-1] + c @ r.x) if r.status == 0 else -np.inf
    v = np.array([val(t) for t in tgrid]); i = int(np.argmax(v)); best = (v[i], tgrid[i])
    for t in np.linspace(tgrid[max(i - 1, 0)], tgrid[min(i + 1, tgrid.size - 1)], 61):
        vv = val(t)
        if vv > best[0]: best = (vv, t)
    return best


def product(name):
    spec0, th, tmax = next((sp, t, tm) for n_, sp, t, tm, _ in P if n_ == name)
    ke = np.log(2) / th; ka = brentq(lambda k: np.log(k / ke) / (k - ke) - tmax, ke * 1.0001, 200)
    g = lambda x: np.where(np.asarray(x) > 0, ka * (np.exp(-ke * np.clip(x, 0, None)) - np.exp(-ka * np.clip(x, 0, None))) / (ka - ke), 0.0)
    Gi = lambda x: np.where(np.asarray(x) > 0, ka / (ka - ke) * ((1 - np.exp(-ke * np.clip(x, 0, None))) / ke - (1 - np.exp(-ka * np.clip(x, 0, None))) / ka), 0.0)
    u0 = np.log(ka / ke) / (ka - ke)
    last = spec0[-1][0]; smax = 1.5 * last
    pts = R[REF[name]]; tt = np.array([a for a, _ in pts], float); ff = np.minimum(np.maximum.accumulate([b for _, b in pts]), 1.0)
    k = tt <= smax; tt, ff = tt[k], ff[k]
    if tt[-1] < smax: tt, ff = np.r_[tt, smax], np.r_[ff, 1.0]
    else: ff[-1] = 1.0
    ref = lambda t: np.interp(t, tt, ff)
    sl = np.diff(ff) / np.diff(tt)
    cref = max(np.sum(sl * (Gi(t - tt[:-1]) - Gi(t - tt[1:]))) for t in np.linspace(0.01, smax + 8 / ke, 20001))
    tg = np.linspace(0.02, smax + 6 / ke, 700)
    def worst(times):
        times = np.array(sorted(times)); r = ref(times)
        return sup_reduced(g, u0, times, np.clip(r - .05, 0, 1), np.clip(r + .05, 0, 1), smax, tg)
    ts = [t for t, _, _ in spec0]
    base = worst(ts)
    cands = [t for t in np.arange(0.5, smax, 0.5) if min(abs(t - s) for s in ts) > 1e-9]
    one = [(t, worst(ts + [t])[0]) for t in cands]
    t1, v1 = min(one, key=lambda x: x[1])
    two = [(t, worst(ts + [t1, t])[0]) for t in cands if abs(t - t1) > 1e-9]
    t2, v2 = min(two, key=lambda x: x[1])
    return name, base[0] / cref, base[1], t1, v1 / cref, t2, v2 / cref, [(t, v / cref) for t, v in one]


def lamotrigine():
    c1 = (AL - K21) / ((AL - BE) * VC); c2 = (K21 - BE) / ((AL - BE) * VC)
    kern = {"direct": (lambda x: np.where(np.asarray(x) >= 0, c1 * np.exp(-AL * np.clip(x, 0, None)) + c2 * np.exp(-BE * np.clip(x, 0, None)), 0.0)), }
    ka = 1.0
    kern["ka 1"] = lambda x: np.where(np.asarray(x) > 0, sum(c * ka / (ka - lam) * (np.exp(-lam * np.clip(x, 0, None)) - np.exp(-ka * np.clip(x, 0, None))) for c, lam in ((c1, AL), (c2, BE))), 0.0)
    xs = np.linspace(0, 30, 300001)
    mode = {"direct": 0.0, "ka 1": xs[int(np.argmax(kern["ka 1"](xs)))]}
    gs = np.arange(0, LSMAX + 1e-9, 0.0025)
    medF = np.interp(gs, list(T7) + [LSMAX], list(np.maximum.accumulate(np.array(MED) / 100)) + [1.0])
    med = lambda t: float(np.interp(t, gs, medF))
    dq = np.diff(np.r_[0.0, h(medF)]); nz = np.nonzero(dq)[0]
    out = {}
    for kn, K in kern.items():
        cref = max(float(K(t - gs[nz]) @ dq[nz]) for t in np.arange(0, LSMAX + 40, 0.01))
        tg = np.linspace(0.0, LSMAX + 20, 800)
        def worst(extra, mode_=mode[kn]):
            lim = {2.0: (0.0, 0.10), 6.0: (0.0, 0.45), 18.0: (0.80, 1.0)}
            for t, (a, b) in extra.items(): lim[t] = (max(a, lim.get(t, (0, 1))[0]), min(b, lim.get(t, (0, 1))[1]))
            tau = sorted(lim); lo = [float(h(lim[t][0])) for t in tau]; hi = [float(h(lim[t][1])) for t in tau]
            return sup_reduced(K, mode_, tau, lo, hi, LSMAX, tg)
        base = worst({})
        rows = []
        for t in np.arange(2.5, 17.6, 0.5):
            if t in (6.0,): continue
            m = med(t)
            rows.append((t, m, worst({t: (max(0, m - .10), min(1, m + .10))})[0] / cref,
                         worst({t: (0.0, min(1, m + .10))})[0] / cref, worst({t: (max(0, m - .10), 1.0)})[0] / cref))
        out[kn] = (base[0] / cref, base[1], rows, mode[kn])
    return out


if __name__ == "__main__":
    from multiprocessing import Pool
    names = [p[0] for p in P if not p[0].startswith("propranolol")]
    with Pool(len(names)) as pool:
        res = pool.map(product, names)
    print("A. Originator +/- 5 points at the three specification times, any shape: highest Cmax / originator")
    print("   (supremum, exact reduction). One added time (+/- 5 around the originator) on a 0.5 h grid; then a second.")
    for name, b, tb, t1, v1, t2, v2, one in res:
        print(f"  {name:24s} | none {b:.3f} (peak {tb:.1f} h) | best one: {t1:g} h -> {v1:.3f} | best second: {t2:g} h -> {v2:.3f}")
    print("  summary: none {:.2f}-{:.2f} ({} above 1.25) | one added {:.2f}-{:.2f} ({}) | two added {:.2f}-{:.2f} ({})".format(
        min(r[1] for r in res), max(r[1] for r in res), sum(r[1] > 1.25 for r in res),
        min(r[4] for r in res), max(r[4] for r in res), sum(r[4] > 1.25 for r in res),
        min(r[6] for r in res), max(r[6] for r in res), sum(r[6] > 1.25 for r in res)))
    th = next(r for r in res if r[0].startswith("theophylline"))
    print("  theophylline, one added time: " + ", ".join(f"{t:g} h {v:.2f}" for t, v in th[7] if float(t).is_integer()))
    print("\nB. Lamotrigine, any shape, highest Cmax / medium lot; one added time with a window of +/- 10 points around the")
    print("   medium lot as read (two-sided | upper only | lower only).")
    for kn, (b, tb, rows, md) in lamotrigine().items():
        print(f"  {kn} (mode of the unit response {md:.2f} h): published limits {b:.3f} (peak {tb:.2f} h)")
        for t, m, v2s, vu, vl in rows:
            print(f"    t_add {t:4.1f} h (medium {100 * m:5.1f} %): two-sided {v2s:.3f} | upper only {vu:.3f} | lower only {vl:.3f}")
        bt = min(rows, key=lambda r: r[2]); print(f"    best two-sided: {bt[0]:g} h -> {bt[2]:.3f}")
