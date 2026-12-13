"""Upper bound on Cmax for any profile: the whole dose released at once (immediate release), relative to the
originator's Cmax, for the products of the paper (typical subject, time scale 1:1, PK as in public_specs.py).
Cmax(F) <= max_u g(u) for every F, because C_F(t) is an average of g(t - s) over the release times.
Referee 23 (2026-11-19) M2; used in the DT version (2026-12-11).
"""
import numpy as np
from spec_range import ka_from_tmax, g, cmax_of_cdf
from public_specs import P
from public_specs_ref import REF, ref_cdf
from reference_curves import REFERENCE_CURVES as R

print("Whole dose at once: max_u g(u) / Cmax(originator), typical subject")
for name, spec0, th, tmax, _ in P:
    ke = np.log(2) / th; ka = ka_from_tmax(tmax, ke)
    smax = 1.5 * spec0[-1][0]
    s = np.linspace(0, smax, 601)
    tfine = np.linspace(0.01, smax + 8 / ke, 4000)
    cref = cmax_of_cdf(ref_cdf(R[REF[name]], smax, s), s, ka, ke, tfine)
    u0 = np.log(ka / ke) / (ka - ke)
    print(f"{name:28s} {float(g(u0, ka, ke)) / cref:.3f}")
