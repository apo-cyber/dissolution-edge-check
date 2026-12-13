"""Sensitivity to the immediate-release tmax that was ASSUMED for three products (public_specs.py: bezafibrate 2 h,
diclofenac 1 h, theophylline 1.5 h). tmax is varied by x0.5, x1, x1.5 (capped below the Bateman limit 1/ke); ka is
re-derived. Cmax relative to the reference (originator) curve = 1, time scale 1:1. All values are assumed.
"""
import numpy as np
from spec_range import analyse, ka_from_tmax, cmax_of_cdf
from public_specs import P
from public_specs_ref import REF, ref_cdf
from reference_curves import REFERENCE_CURVES as R

ASSUMED = ("bezafibrate ER tab", "diclofenac ER cap", "theophylline ER tab (3)")

if __name__ == "__main__":
    print("product                  | IR tmax (h) | ka (/h) | edges slow, fast | in-spec min - sup")
    for name, spec, th, tmax0, note in P:
        if name not in ASSUMED:
            continue
        ke = np.log(2) / th
        for f in (0.5, 1.0, 1.5):
            tmax = min(f * tmax0, 0.95 / ke)
            ka = ka_from_tmax(tmax, ke)
            last = spec[-1][0]; smax = 1.5 * last
            o = analyse(spec, smax, ka, ke, n_s=(600,))
            sF = np.linspace(0, smax, 4001); tfine = np.linspace(0.01, smax + 8 / ke, 4000)
            cref = cmax_of_cdf(ref_cdf(R[REF[name]], smax, sF), sF, ka, ke, tfine)
            b = o[600]
            print(f"{name:24s} | {tmax:11.2f} | {ka:7.2f} | {o['slow_edge'] / cref:.3f}, {o['fast_edge'] / cref:.3f}       | "
                  f"{b['min_fine'] / cref:.3f} - {b['sup_fine'] / cref:.3f}", flush=True)
