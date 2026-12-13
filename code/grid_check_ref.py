"""Grid check for the originator-based ratios (public_specs_ref.py): change of the in-spec minimum and supremum of
Cmax, relative to the reference, between 300 and 600 release times."""
import numpy as np
from spec_range import analyse, ka_from_tmax, cmax_of_cdf
from public_specs import P
from public_specs_ref import REF, ref_cdf
from reference_curves import REFERENCE_CURVES as R

if __name__ == "__main__":
    worst = 0
    for name, spec, th, tmax, note in P:
        ke = np.log(2) / th; ka = ka_from_tmax(tmax, ke); smax = 1.5 * spec[-1][0]
        o = analyse(spec, smax, ka, ke, n_s=(300, 600))
        sF = np.linspace(0, smax, 4001); tf = np.linspace(0.01, smax + 8 / ke, 4000)
        cref = cmax_of_cdf(ref_cdf(R[REF[name]], smax, sF), sF, ka, ke, tf)
        d = max(abs(o[300]["sup_fine"] - o[600]["sup_fine"]), abs(o[300]["min_fine"] - o[600]["min_fine"])) / cref
        worst = max(worst, d)
        print(f"{name:24s} grid 300 vs 600: max change of ratio {d:.4f}")
    print(f"largest {worst:.4f}")
