"""Two added time points chosen together: for each of the seven products (originator +/- 5 points at
the three specification times, any shape), every pair of added times on the 0.5 h grid, each with the originator's
value +/- 5; the lowest supremum over pairs. Same exact reduction and inputs as add_timepoint.py; the peak-time grid is
coarser (300 points plus local refinement), so each value is a lower bound on the supremum for that pair, and the best
pair is then recomputed on the fine grid of add_timepoint.py."""
import numpy as np
from itertools import combinations
from scipy.optimize import brentq
from public_specs import P
from public_specs_ref import REF
from reference_curves import REFERENCE_CURVES as R
from add_timepoint import sup_reduced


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
    cref = max(np.sum(sl * (Gi(t - tt[:-1]) - Gi(t - tt[1:]))) for t in np.linspace(0.01, smax + 8 / ke, 20001))
    def worst(times, n):
        times = np.array(sorted(times)); r = ref(times)
        return sup_reduced(g, u0, times, np.clip(r - .05, 0, 1), np.clip(r + .05, 0, 1), smax, np.linspace(0.02, smax + 6 / ke, n))[0]
    ts = [t for t, _, _ in spec0]
    cands = [t for t in np.arange(0.5, smax, 0.5) if min(abs(t - s) for s in ts) > 1e-9]
    vals = [((a, b), worst(ts + [a, b], 300)) for a, b in combinations(cands, 2)]
    vals.sort(key=lambda x: x[1])
    top = [(p, worst(ts + list(p), 700) / cref) for p, _ in vals[:5]]        # recompute the best few on the fine grid
    p, v = min(top, key=lambda x: x[1])
    return name, p, v


if __name__ == "__main__":
    from multiprocessing import Pool
    names = [p[0] for p in P if not p[0].startswith("propranolol")]
    with Pool(len(names)) as pool:
        res = pool.map(run, names)
    print("Two added time points chosen together (0.5 h grid, +/- 5 around the originator), any shape, highest Cmax / originator")
    for name, p, v in res:
        print(f"  {name:24s} | best pair {p[0]:g} h and {p[1]:g} h -> {v:.3f}")
    x = [v for _, _, v in res]
    print(f"  summary: {min(x):.2f}-{max(x):.2f} ({sum(v > 1.25 for v in x)} above 1.25)  [{min(x):.4f}, {max(x):.4f}]")
