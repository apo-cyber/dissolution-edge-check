"""Extra digits for values of shape_grades.txt that sit on a rounding boundary (P3 for all products, P2 at zero width).
Same functions and grids as shape_grades.py."""
import numpy as np
from spec_range import ka_from_tmax, cmax_of_cdf
from public_specs import P
from public_specs_ref import REF, ref_cdf
from reference_curves import REFERENCE_CURVES as R
from shape_grades import timescale_range, sup_class, N_S, N_T

for name, spec0, th, tmax, _ in P:
    ke = np.log(2) / th; ka = ka_from_tmax(tmax, ke)
    smax = 1.5 * spec0[-1][0]
    s = np.linspace(0, smax, N_S)
    tgrid = np.linspace(0.05, smax + 6 / ke, N_T); tfine = np.linspace(0.01, smax + 8 / ke, 4000)
    Fref = ref_cdf(R[REF[name]], smax, s); cref = cmax_of_cdf(Fref, s, ka, ke, tfine)
    sF = np.linspace(0, smax, 20001); FrefF = ref_cdf(R[REF[name]], smax, sF)
    fun = lambda x: np.interp(x, sF, FrefF, right=1.0)
    a, b, c1, c2 = timescale_range(fun, spec0, smax, ka, ke, tfine, cref)
    zspec = [(t, float(fun(t)), float(fun(t))) for t, _, _ in spec0]
    sup2, _ = sup_class(s, zspec, ka, ke, "concave", tgrid, tfine)
    print(f"{name:24s} | P3 {c1:.5f} - {c2:.5f} | zero-width P2 sup {sup2 / cref:.5f}")
