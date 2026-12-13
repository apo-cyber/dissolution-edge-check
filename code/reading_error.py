"""Propagation of the reading error of the originator curves: each curve is perturbed by
+/-2 percentage points at every read time after 0 (level shift up / down) and by a tilt (-2 early to +2 at the last
read time, and the reverse), kept non-decreasing and within [0, 1]. For each perturbation the quantities of Table 1
and the any-shape and stretched-target rows of Table 4 are recomputed: PL edges and any-shape supremum (public
limits), stretched-target edges (public, +/-10, +/-5), any-shape supremum (+/-10, +/-5). Ratios to the perturbed
originator. Same model and conventions as public_specs_ref.py / band_grades.py / design_rules.py."""
import numpy as np
from multiprocessing import Pool
from spec_range import ka_from_tmax, g, edges, sup_cmax
from public_specs import P
from public_specs_ref import REF, ref_cdf
from reference_curves import REFERENCE_CURVES as R

PRODUCTS = [p[0] for p in P if not p[0].startswith("propranolol")]
PERT = ["none", "+2", "-2", "tilt+", "tilt-"]


def perturb(pts, kind):
    t = np.array([p[0] for p in pts], float); v = np.array([p[1] for p in pts], float)
    w = (t - t[1]) / (t[-1] - t[1]) if len(t) > 2 else np.ones_like(t)
    d = {"none": 0 * t, "+2": 0.02 + 0 * t, "-2": -0.02 + 0 * t, "tilt+": -0.02 + 0.04 * w, "tilt-": 0.02 - 0.04 * w}[kind]
    d[0] = 0.0
    v2 = np.clip(np.maximum.accumulate(np.clip(v + d, 0, None)), 0, None)
    return list(zip(t, v2))


def run(args):
    name, kind = args
    spec0, th, tmax = next((sp, t, tm) for n_, sp, t, tm, _ in P if n_ == name)
    ke = np.log(2) / th; ka = ka_from_tmax(tmax, ke)
    smax = 1.5 * spec0[-1][0]
    pts = perturb(R[REF[name]], kind)
    sF = np.linspace(0, smax, 4001); tf = np.linspace(0.01, smax + 8 / ke, 4000)
    GF = g(tf[:, None] - sF[None, :], ka, ke); cm = lambda F: (GF @ np.diff(np.r_[0.0, F])).max()
    Fr = ref_cdf(pts, smax, sF); cref = cm(Fr)
    ts = np.array([t for t, _, _ in spec0]); rv = np.interp(ts, sF, Fr)
    specs = {"public": spec0, "+/-10": [(t, max(0.0, v - 0.10), min(1.0, v + 0.10)) for t, v in zip(ts, rv)],
             "+/-5": [(t, max(0.0, v - 0.05), min(1.0, v + 0.05)) for t, v in zip(ts, rv)]}
    sl = np.linspace(0, 8 * smax, 16001); Frl = ref_cdf(pts, smax, sl)
    tfl = np.linspace(0.01, 8 * smax + 8 / ke, 4000); Gl = g(tfl[:, None] - sl[None, :], ka, ke)
    cml = lambda F: (Gl @ np.diff(np.r_[0.0, F])).max()
    crefl = cml(Frl)
    Ffun = lambda x: np.interp(x, sl, Frl, right=1.0)
    out = {}
    s6 = np.linspace(0, smax, 601); tg = np.linspace(0.05, smax + 8 / ke, 400)
    cref6 = (g(tf[:, None] - s6[None, :], ka, ke) @ np.diff(np.r_[0.0, ref_cdf(pts, smax, s6)])).max()
    for lab, lim in specs.items():
        lo = np.array([l for _, l, _ in lim]); hi = np.array([h for _, _, h in lim])
        th_ = np.exp(np.linspace(np.log(0.2), np.log(5), 2001))
        ok = [x for x in th_ if np.all(Ffun(ts / x) >= lo - 1e-9) and np.all(Ffun(ts / x) <= hi + 1e-9)]
        st = sorted(cml(np.where(sl >= smax, 1.0, Ffun(sl / x))) / crefl for x in (min(ok), max(ok))) if ok else (np.nan, np.nan)  # complete by S_MAX
        _, sup, _ = sup_cmax(s6, lim, ka, ke, tg, tf)
        res = {"ST": tuple(st), "any": sup / cref6}
        if lab == "public":
            Fu, Fl = edges(lim, smax, sF); res["PL"] = (cm(Fl) / cref, cm(Fu) / cref)
        out[lab] = res
    return name, kind, out


if __name__ == "__main__":
    jobs = [(n, k) for n in PRODUCTS for k in PERT]
    with Pool(8) as pool:
        res = pool.map(run, jobs)
    D = {(n, k): o for n, k, o in res}
    print("Reading-error propagation: value with the curve as read [range over the four perturbations of +/-2 points]")
    for n in PRODUCTS:
        b = D[(n, "none")]
        def rng(f):
            v = [f(D[(n, k)]) for k in PERT[1:]]; return f"{f(b):.2f} [{min(v):.2f}-{max(v):.2f}]"
        print(n)
        print("  public: PL slow " + rng(lambda o: o["public"]["PL"][0]) + ", PL fast " + rng(lambda o: o["public"]["PL"][1])
              + ", ST slow " + rng(lambda o: o["public"]["ST"][0]) + ", ST fast " + rng(lambda o: o["public"]["ST"][1])
              + ", any " + rng(lambda o: o["public"]["any"]))
        for lab in ("+/-10", "+/-5"):
            print(f"  {lab}: ST fast " + rng(lambda o: o[lab]["ST"][1]) + ", ST R " + rng(lambda o: o[lab]["ST"][1] / o[lab]["ST"][0]) + ", any " + rng(lambda o: o[lab]["any"]))
    print("\nTable 4 rows (range over products) and counts above 1.25, as read and over the perturbations:")
    for lab in ("public", "+/-10", "+/-5"):
        for row, f in (("stretched (max)", lambda o: o[lab]["ST"][1]), ("any shape", lambda o: o[lab]["any"])):
            line = []
            for k in PERT:
                v = [f(D[(n, k)]) for n in PRODUCTS]
                line.append(f"{k}: {min(v):.2f}-{max(v):.2f} ({sum(x > 1.25 for x in v)})")
            print(f"  {lab:6s} {row:16s} | " + " | ".join(line))
    print("\n20 % counts (stretched-target edges, R <= 1.20 / 1.25) by perturbation:")
    for lab in ("public", "+/-10", "+/-5"):
        line = []
        for k in PERT:
            r = [D[(n, k)][lab]["ST"][1] / D[(n, k)][lab]["ST"][0] for n in PRODUCTS]
            line.append(f"{k}: {sum(x <= 1.2 + 1e-9 for x in r)}/{sum(x <= 1.25 + 1e-9 for x in r)}")
        print(f"  {lab:6s} | " + " | ".join(line))
