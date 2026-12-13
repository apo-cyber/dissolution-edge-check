"""Range of Cmax over all in-spec profiles of the eight public ER specifications (public_specs.py), relative to the
REFERENCE (originator) product's dissolution curve read from the Japanese Orange Book figures (reference_curves.py),
instead of the mid-specification profile. Same PK, same LP and same controls as public_specs.py.

The reference curve is taken as piecewise linear between the read points (values above 1 capped at 1); after the last
point it rises linearly to 1 at S_MAX (1.5 x the last specification time), as the in-spec profiles are complete by S_MAX. All PK values and
the 1:1 in vitro-in vivo time scale are assumptions (see public_specs.py).
"""
import numpy as np
from spec_range import analyse, ka_from_tmax, cmax_of_cdf, describe
from public_specs import P
from reference_curves import REFERENCE_CURVES as R

REF = {"bezafibrate ER tab": "bezafibrate_sr_200mg", "diclofenac ER cap": "diclofenac_sr_cap_37_5mg",
       "nifedipine L tab": "nifedipine_l_20mg", "propranolol ER cap": "propranolol_sr_cap_60mg",
       "disopyramide ER tab": "disopyramide_sr_150mg", "diltiazem ER cap": "diltiazem_sr_cap_100mg",
       "valproate ER tab A": "valproate_sr_a_200mg", "theophylline ER tab (3)": "theophylline_sr3_unicon_200"}


def ref_cdf(points, smax, s):
    """reference cdf on grid s: piecewise linear through the read points (capped at 1); after the last point inside
    [0, S_MAX] it rises linearly to 1 at S_MAX (release complete by S_MAX, as for the in-spec profiles)."""
    t = np.array([p[0] for p in points], float); f = np.minimum(np.maximum.accumulate([p[1] for p in points]), 1.0)
    keep = t <= smax
    t, f = t[keep], f[keep]
    if t[-1] < smax:
        t, f = np.r_[t, smax], np.r_[f, 1.0]
    F = np.interp(s, t, f)
    F[-1] = 1.0
    return F


if __name__ == "__main__":
    print("Cmax relative to the REFERENCE product's curve (Orange Book figure) = 1. BE limits for Cmax 0.80-1.25.")
    print("product                  | ref curve                    | mid-spec | edges slow, fast | in-spec min - sup | with rate cap | min if complete at last time")
    for name, spec, th, tmax, note in P:
        ke = np.log(2) / th
        ka = ka_from_tmax(tmax, ke)
        last = spec[-1][0]
        smax = 1.5 * last
        o = analyse(spec, smax, ka, ke, n_s=(600,))
        oc = analyse(spec, smax, ka, ke, n_s=(600,), cap=2.0)
        o1 = analyse(spec, last, ka, ke, n_s=(600,))
        sF = np.linspace(0, smax, 4001)
        tfine = np.linspace(0.01, smax + 8 / ke, 4000)
        cref = cmax_of_cdf(ref_cdf(R[REF[name]], smax, sF), sF, ka, ke, tfine)
        b = o[600]
        print(f"{name:24s} | {REF[name]:28s} | {o['mid'] / cref:.2f}     | {o['slow_edge'] / cref:.2f}, {o['fast_edge'] / cref:.2f}       "
              f"| {b['min_fine'] / cref:.2f} - {b['sup_fine'] / cref:.2f}       | {oc[600]['min_fine'] / cref:.2f} - {oc[600]['sup_fine'] / cref:.2f}   "
              f"| {o1[600]['min_fine'] / cref:.2f}   {('[' + note + ']') if note else ''}")
