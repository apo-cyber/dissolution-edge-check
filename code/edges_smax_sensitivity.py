"""Sensitivity of the edge ratios R (higher / lower edge Cmax) and the 20 % counts to the completion time S_MAX:
S_MAX = 1.25, 1.5 (paper) and 2 x the last specification time. For each S_MAX the originator
curve is completed to 100 % at S_MAX (ref_cdf), the +/-10 and +/-5 limits are rebuilt around it, and both edge
constructions are recomputed: PL edges (spec_range.edges) and stretched-target edges (as in band_grades.py, P3).
Counts: R <= 1.20 (difference relative to the lower edge) and R <= 1.25 (relative to the higher edge). 7 products."""
import numpy as np
from multiprocessing import Pool
from spec_range import ka_from_tmax, g, edges
from public_specs import P
from public_specs_ref import REF, ref_cdf
from reference_curves import REFERENCE_CURVES as R

PRODUCTS = [p[0] for p in P if not p[0].startswith("propranolol")]
FACTORS = (1.25, 1.5, 2.0)


def run(name):
    spec0, th, tmax = next((sp, t, tm) for n_, sp, t, tm, _ in P if n_ == name)
    ke = np.log(2) / th; ka = ka_from_tmax(tmax, ke)
    L = spec0[-1][0]; ts = np.array([t for t, _, _ in spec0])
    out = {}
    for f in FACTORS:
        smax = f * L
        s = np.linspace(0, smax, 6001); tf = np.linspace(0.01, smax + 8 / ke, 4000)
        G = g(tf[:, None] - s[None, :], ka, ke); cm = lambda F: (G @ np.diff(np.r_[0.0, F])).max()
        Fr = ref_cdf(R[REF[name]], smax, s); cref = cm(Fr); rv = np.interp(ts, s, Fr)
        sl = np.linspace(0, 8 * smax, 16001); Frl = ref_cdf(R[REF[name]], smax, sl)
        tfl = np.linspace(0.01, 8 * smax + 8 / ke, 4000); Gl = g(tfl[:, None] - sl[None, :], ka, ke)
        cml = lambda F: (Gl @ np.diff(np.r_[0.0, F])).max()
        Ffun = lambda x: np.interp(x, sl, Frl, right=1.0)
        specs = {"public": spec0,
                 "+/-10": [(t, max(0.0, v - 0.10), min(1.0, v + 0.10)) for t, v in zip(ts, rv)],
                 "+/-5": [(t, max(0.0, v - 0.05), min(1.0, v + 0.05)) for t, v in zip(ts, rv)]}
        for lab, lim in specs.items():
            Fu, Fl = edges(lim, smax, s)
            pl = (cm(Fl) / cref, cm(Fu) / cref)
            lo_v = np.array([l for _, l, _ in lim]); hi_v = np.array([h for _, _, h in lim])
            thetas = np.exp(np.linspace(np.log(0.2), np.log(5), 2001))
            ok = [x for x in thetas if np.all(Ffun(ts / x) >= lo_v - 1e-9) and np.all(Ffun(ts / x) <= hi_v + 1e-9)]
            c3 = sorted(cml(np.where(sl >= smax, 1.0, Ffun(sl / x))) / cref for x in (min(ok), max(ok)))  # complete by S_MAX
            out[(f, lab)] = {"PL": pl, "ST": tuple(c3)}
    return name, out


if __name__ == "__main__":
    with Pool(7) as pool:
        res = dict(pool.map(run, PRODUCTS))
    print("Edge ratio R = higher / lower edge Cmax, by S_MAX factor. PL = piecewise-linear edges, ST = stretched-target edges.")
    for name in PRODUCTS:
        print(name)
        for f in FACTORS:
            print(f"  S_MAX {f:4.2f} x L | " + " | ".join(
                f"{lab:6s} PL {max(v['PL']) / min(v['PL']):.3f} ST {v['ST'][1] / v['ST'][0]:.3f}"
                for (ff, lab), v in res[name].items() if ff == f))
    print("\nCounts of products (of 7) meeting the criterion: R <= 1.20 / R <= 1.25")
    for f in FACTORS:
        line = []
        for c in ("ST", "PL"):
            for lab in ("public", "+/-10", "+/-5"):
                r = [(max(res[n][(f, lab)][c]) / min(res[n][(f, lab)][c])) for n in PRODUCTS]
                line.append(f"{c} {lab}: {sum(x <= 1.20 + 1e-9 for x in r)}/{sum(x <= 1.25 + 1e-9 for x in r)} (R {min(r):.2f}-{max(r):.2f})")
        print(f"  S_MAX {f:4.2f} x L | " + " | ".join(line))
