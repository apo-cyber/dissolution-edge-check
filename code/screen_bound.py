"""The shape screen: a bound on how far Cmax can move when a profile departs from another by at most eps.

Proposition 2 of the paper. With F and G distribution functions of the release time on [0, S_MAX] (F(0-) = G(0-) = 0,
F(S_MAX) = G(S_MAX) = 1) and the Bateman function g (continuous, g(0) = 0, one maximum g_max at u0, g -> 0),
  C_F(t) - C_G(t) = int (F - G)(s) g'(t - s) ds,  so  |Cmax(F) - Cmax(G)| <= sup|F - G| * TV(g) = 2 g_max sup|F - G|.
Relative to the target's Cmax the factor is L = 2 g_max / Cmax(target). This script prints L for the seven products
(and propranolol) and, for the 10 marketed products of nihs_case.py, the bound L * eps with eps the largest distance
from the closest stretched copy of the target at the sampling times (as in nihs_case.py), next to the actual difference.
It also checks the identity numerically for each marketed product. Output: screen_bound.txt.
"""
import json, os, numpy as np
from scipy.optimize import minimize_scalar
from spec_range import ka_from_tmax, g
from public_specs import P
from public_specs_ref import ref_cdf, REF
from reference_curves import REFERENCE_CURVES as R

HERE = os.path.dirname(os.path.abspath(__file__))
H = [("diso", "disopyramide ER tab", 60.0), ("valp", "valproate ER tab A", 60.0)]   # diltiazem products left out (2026-12-13)


def setup(name):
    spec, th, tmax = next((sp, t, tm) for n_, sp, t, tm, _ in P if n_ == name)
    ke = np.log(2) / th; ka = ka_from_tmax(tmax, ke); smax = 1.5 * spec[-1][0]
    u0 = np.log(ka / ke) / (ka - ke); gmax = float(g(np.array([u0]), ka, ke)[0])
    return spec, ka, ke, smax, gmax


def main():
    print("L = 2 g_max / Cmax(target): Cmax moves by at most L * eps (relative to the target) when the profile moves by at most eps")
    for n_, spec, th, tmax, _ in P:
        _, ka, ke, smax, gmax = setup(n_)
        s = np.linspace(0, smax, 6001); tf = np.linspace(0.01, smax + 8 / ke, 4000)
        G = g(tf[:, None] - s[None, :], ka, ke)
        F = ref_cdf(R[REF[n_]], smax, s); c = (G @ np.diff(np.r_[0.0, F])).max()
        print(f"  {n_:24s} g_max/Cmax(target) {gmax / c:.3f}  L {2 * gmax / c:.2f}  (5 points -> {0.05 * 2 * gmax / c:.2f})")
    print("\nMarketed products: eps at the sampling times, bound L*eps, and the actual |Cmax - Cmax(closest stretched copy)|")
    worst_ratio = 0; ratio_samp = []
    for key, name, tdiv in H:
        spec, ka, ke, smax, gmax = setup(name)
        ser = json.load(open(os.path.join(HERE, "data", "nihs", f"{key}_water.json")))
        curves = [list(zip(np.array(x["t"]) / tdiv, np.array(x["y"]) / 100)) for x in ser]
        ob = curves[-1]
        sl = np.linspace(0, 8 * smax, 16001); Frl = ref_cdf(ob, smax, sl)
        tfl = np.linspace(0.01, 8 * smax + 8 / ke, 4000); Gl = g(tfl[:, None] - sl[None, :], ka, ke)
        cml = lambda F: (Gl @ np.diff(np.r_[0.0, F])).max()
        Ff = lambda x: np.interp(x, sl, Frl, right=1.0)
        stretch = lambda x: np.where(sl >= smax, 1.0, Ff(sl / x))
        cob = cml(np.where(sl >= smax, 1.0, Frl)); L = 2 * gmax / cob
        tp = np.array([t for t, _ in ob])[1:]; tp = tp[tp <= smax]
        tk_ob = np.array([t for t, _ in ob]); fk_ob = np.minimum(np.maximum.accumulate([f for _, f in ob]), 1.0)
        fk_ob = fk_ob[tk_ob <= smax]; tk_ob = tk_ob[tk_ob <= smax]
        if tk_ob[-1] < smax: tk_ob, fk_ob = np.r_[tk_ob, smax], np.r_[fk_ob, 1.0]
        print(f"== {name}: L {L:.2f}")
        for i, c in enumerate(curves[:-1]):
            F = np.where(sl >= smax, 1.0, ref_cdf(c, smax, sl)); r = cml(F) / cob
            # the product's own values at the sampling times (audit r27 S1: interpolating the grid curve cut the kinks)
            tk_c = np.array([t for t, _ in c]); fk_c = np.minimum(np.maximum.accumulate([f for _, f in c]), 1.0)
            yk = np.interp(tp, tk_c[tk_c <= smax], fk_c[tk_c <= smax])
            # stretched copy evaluated exactly on the piecewise-linear target (audit r26/r27 S1: the grid gave 3.2 for 3.29)
            res = lambda lt: np.max(np.abs(yk - np.interp(tp / np.exp(lt), tk_ob, fk_ob, right=1.0)))
            o = minimize_scalar(res, bounds=(np.log(.3), np.log(3)), method="bounded", options={"xatol": 1e-6})
            Fs = stretch(np.exp(o.x)); cst = cml(Fs) / cob
            sup_all = max(np.max(np.abs(F - Fs)), o.fun)   # distance on the whole grid (both curves interpolated linearly); not below the sampling-time distance (audit r28 S4)
            # numerical check of the identity C_F - C_G = int (F - G)(s) g'(t - s) ds at the peak of C_F
            # (sl is extended to 8 S_MAX; both F and Fs are 1 beyond S_MAX, so (F - Fs) vanishes there)
            CF = Gl @ np.diff(np.r_[0.0, F]); CS = Gl @ np.diff(np.r_[0.0, Fs])
            worst_ratio = max(worst_ratio, np.max(np.abs(CF - CS)) / (2 * gmax * sup_all))
            ratio_samp.append(abs(r - cst) / (L * o.fun))
            print(f"  No.{i + 1}: eps {100 * o.fun:4.1f} points at the sampling times ({100 * sup_all:4.1f} on the interpolated curves), "
                  f"bound {L * o.fun:.3f} ({L * sup_all:.3f}), actual |Cmax diff| {abs(r - cst):.3f}, Cmax {r:.3f}")
    print(f"\nlargest ratio |Cmax diff| / (L * eps at the sampling times) over the {len(ratio_samp)} products: {max(ratio_samp):.3f}")
    print(f"largest ratio sup_t|C_F - C_G| / (2 g_max sup|F - G|) over the {len(ratio_samp)} products: {worst_ratio:.3f} (must be <= 1)")


if __name__ == "__main__":
    main()
