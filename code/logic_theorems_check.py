"""Numerical check of two statements of the logical formulation of the edge inference.

Statements checked (model and PK as in spec_range.py / public_specs.py; all assumed):
 Thm 2  (edge inference unsound): for a multi-point spec S, sup_{F in S} Cmax(F) > max(Cmax(fast edge), Cmax(slow edge)),
        and inf_{F in S} Cmax(F) < min(...). Argument: within each gap (t_{j-1}, t_j] the mass of an edge profile can be
        moved to the point where g(t* - s) is largest without changing any F(t_j); g is not constant on any interval, so
        C(t*) rises strictly. The argument does not use the width b_j - a_j, so it should also hold for ZERO-width specs.
 Thm 3  (bound by spacing): for F, G in S, |C_F(t) - C_G(t)| = |int g'(t - s) (F - G)(s) ds| <= Lip(g) * int |F - G| ds,
        and for s in (t_{j-1}, t_j] both F(s), G(s) lie in [a_{j-1}, b_j], so
            |Cmax(F) - Cmax(G)| <= Lip(g) * D(S),   D(S) = sum_j (t_j - t_{j-1}) (b_j - a_{j-1})  (+ tail to S_MAX).
        For the Bateman g of spec_range.py, Lip(g) = g'(0+) = ka. The question is whether the bound is tight enough to
        be a design rule.
Part A: random 3-point specs (and the same specs with zero width), LP sup / min against the edges.
Part B: public specs and the profile-band designs of design_rules.py: bound ka * D(S) / Cmax_ref against the LP range.
"""
import numpy as np
from spec_range import ka_from_tmax, sup_cmax, min_cmax, cmax_of_cdf, edges, g
from public_specs import P
from public_specs_ref import REF, ref_cdf
from reference_curves import REFERENCE_CURVES as R
from design_rules import SAMPLING, pick

rng = np.random.default_rng(20261109)


def lp_range(spec, smax, ka, ke, n=400):
    s = np.linspace(0, smax, n + 1)
    tend = smax + 8 / ke
    tgrid = np.linspace(0.05, tend, 300); tfine = np.linspace(0.01, tend, 3000)
    _, sup, _ = sup_cmax(s, spec, ka, ke, tgrid, tfine)
    _, mn, _ = min_cmax(s, spec, ka, ke, tgrid, tfine)
    sF = np.linspace(0, smax, 4001)
    Fu, Fl = edges(spec, smax, sF)
    tf2 = np.linspace(0.01, tend, 4000)
    return sup, mn, cmax_of_cdf(Fu, sF, ka, ke, tf2), cmax_of_cdf(Fl, sF, ka, ke, tf2)


def D(spec, smax):
    t_prev, a_prev, tot = 0.0, 0.0, 0.0
    for t, a, b in spec:
        tot += (t - t_prev) * (b - a_prev)
        t_prev, a_prev = t, max(a_prev, a)
    return tot + (smax - t_prev) * (1 - a_prev)


def part_a(n_spec=40):
    print("Part A: random 3-point specs. ratio = LP sup / max(edges), LP min / min(edges)")
    rows = []
    for k in range(n_spec):
        t = np.sort(rng.uniform(0.5, 12, 3)); t = np.maximum.accumulate(t + np.arange(3) * 0.3)
        mids = np.sort(rng.uniform(0.15, 0.9, 3))
        w = rng.uniform(0.05, 0.15)
        th = rng.uniform(1, 10); tmax = rng.uniform(0.5, 3); ke = np.log(2) / th
        try:
            ka = ka_from_tmax(tmax, ke)
        except ValueError:
            continue
        smax = 1.5 * t[-1]
        for width in (w, 0.0):
            spec = [(float(t[j]), float(max(0, mids[j] - width)), float(min(1, mids[j] + width))) for j in range(3)]
            if width == 0.0:
                spec[-1] = (spec[-1][0], spec[-1][1], spec[-1][1])
            sup, mn, cf, cs = lp_range(spec, smax, ka, ke)
            rows.append((width > 0, sup / max(cf, cs), mn / min(cf, cs)))
    for lab, flag in (("width 5-15 %", True), ("zero width", False)):
        r = np.array([(a, b) for f, a, b in rows if f == flag])
        print(f"  {lab:13s} n={len(r):3d} | sup/max(edges): min {r[:, 0].min():.3f} median {np.median(r[:, 0]):.3f} max {r[:, 0].max():.3f}"
              f" | count sup <= edges*(1+1e-3): {(r[:, 0] <= 1.001).sum()}"
              f" | min/min(edges): max {r[:, 1].max():.3f} median {np.median(r[:, 1]):.3f}")


def part_b():
    print("\nPart B: bound ka*D(S) relative to Cmax_ref vs LP range (sup - min) relative to Cmax_ref")
    print("product                  | design        | LP min-sup   | (sup-min)/ref | bound ka*D/ref | bound/(sup-min)")
    for name, spec0, th, tmax, _ in P:
        ke = np.log(2) / th; ka = ka_from_tmax(tmax, ke)
        last = spec0[-1][0]; smax = 1.5 * last
        s = np.linspace(0, smax, 601)
        tfine = np.linspace(0.01, smax + 8 / ke, 4000)
        Fref = ref_cdf(R[REF[name]], smax, s)
        cref = cmax_of_cdf(Fref, s, ka, ke, tfine)
        lipnum = np.max(np.diff(g(np.linspace(0, 5, 50001), ka, ke))) / (5 / 50000)
        times_all = [t for t in SAMPLING if t <= last + 1e-9]
        designs = [("public spec", spec0)]
        for w in (0.05,):
            designs.append((f"all {len(times_all)} +/-5%", [(t, max(0.0, float(np.interp(t, s, Fref)) - w), min(1.0, float(np.interp(t, s, Fref)) + w)) for t in times_all]))
            designs.append(("all, zero width", [(t, float(np.interp(t, s, Fref)), float(np.interp(t, s, Fref))) for t in times_all]))
        for dname, spec in designs:
            sup, mn, _, _ = lp_range(spec, smax, ka, ke, n=600)
            bound = ka * D(spec, smax)
            print(f"{name:24s} | {dname:13s} | {mn / cref:.2f}-{sup / cref:.2f}    | {(sup - mn) / cref:.2f}          | {bound / cref:6.2f}         | {bound / (sup - mn):5.1f}"
                  f"   (ka {ka:.2f}, numeric Lip {lipnum:.2f})" if dname == "public spec" else
                  f"{'':24s} | {dname:13s} | {mn / cref:.2f}-{sup / cref:.2f}    | {(sup - mn) / cref:.2f}          | {bound / cref:6.2f}         | {bound / (sup - mn):5.1f}")


if __name__ == "__main__":
    part_a()
    part_b()
