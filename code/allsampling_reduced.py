"""Any-shape supremum in continuous time with limits at all sampling times (or at the three specification times) of
the originator's curve, width +/- w (w = 0, 5, 10 points); checks design_rules.txt (600-point grid) and gives the
values for Table 4 and the text (the grid value can fall below the supremum by up to 0.01).

Reduction (as f2_reduced.py without the f2 constraint): for a fixed t*, all limits involve F only at the constraint
times tau_1 < ... < tau_K, and the best place for the increment of each interval is the point of the interval closest
to t* - u0 (u0 = mode of the Bateman function). For fixed t* this is a linear program in y_k = F(tau_k) (exact), and
the supremum is its maximum over t* (grid of 3000 plus local refinement)."""
import numpy as np
from scipy.optimize import linprog, brentq
from public_specs import P
from public_specs_ref import REF
from reference_curves import REFERENCE_CURVES as R
SAMPLING = (0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 24)


def run(name):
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
    cref = max(np.sum(sl * (Gi(t - tt[:-1]) - Gi(t - tt[1:]))) for t in np.linspace(0.01, smax + 8 / ke, 40001))
    out = {}
    designs = {"all": np.array([t for t in SAMPLING if t <= last + 1e-9]), "spec": np.array([t for t, _, _ in spec0])}
    for dname, tau in designs.items():
        K = tau.size; lo_e = np.r_[0.0, tau]; hi_e = np.r_[tau, smax]
        A = np.zeros((K - 1, K))
        for i in range(K - 1): A[i, i] = 1; A[i, i + 1] = -1
        for w in ((0.0, 0.05, 0.10) if dname == "all" else (0.0, None)):
            if w is None:   # the public limits at the three specification times
                bnds = [(lo, hi) for _, lo, hi in spec0]
            else:
                r = ref(tau); bnds = list(zip(np.clip(r - w, 0, 1), np.clip(r + w, 0, 1)))
            def val(t):
                wt = g(t - np.clip(t - u0, lo_e, hi_e)); c = wt[:-1] - wt[1:]
                res = linprog(-c, A_ub=A, b_ub=np.zeros(K - 1), bounds=bnds, method="highs")
                return wt[-1] + c @ res.x, res.x
            tg = np.linspace(0.02, smax + 6 / ke, 3000); v = [val(t)[0] for t in tg]; i = int(np.argmax(v))
            best = (v[i], tg[i])
            for t in np.linspace(tg[max(i - 1, 0)], tg[min(i + 1, tg.size - 1)], 201):
                vv = val(t)[0]
                if vv > best[0]: best = (vv, t)
            out[(dname if w is not None else "public", w if w is not None else 0.0)] = (best[0] / cref, best[1])
    return name, out


if __name__ == "__main__":
    names = [p[0] for p in P]   # propranolol is printed (Online Resource 3) but left out of the summary
    from multiprocessing import Pool
    with Pool(len(names)) as pool:
        res_all = pool.map(run, names)
    res = [r for r in res_all if not r[0].startswith("propranolol")]
    print("Any shape, supremum in continuous time (Cmax / originator; t* in h). all = limits at all sampling times up to")
    print("the last specification time; spec = the three specification times (zero width); public = the public limits.")
    for name, out in res_all:
        print(f"{name:24s} | " + " | ".join((f"{d}: {v:.4f} (t* {t:.2f})" if d == "public" else f"{d} w{int(round(100 * w))}: {v:.4f} (t* {t:.2f})") for (d, w), (v, t) in out.items()))
    print("\nSummary over seven products: range (number above 1.25)")
    for key in (("spec", 0.0), ("all", 0.0), ("all", 0.05), ("all", 0.10)):
        x = [o[key][0] for _, o in res]
        print(f"  {key[0]:4s} w{int(round(100 * key[1])):2d}: {min(x):.2f}-{max(x):.2f} ({sum(v > 1.25 for v in x)})  [{min(x):.4f}, {max(x):.4f}]")
