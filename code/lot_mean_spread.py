"""S is a set of single profiles, but an IVIVC is applied to the lot mean.
If units of a lot share the worst-case shape but differ in timing, the lot mean is a mixture and its Cmax falls.
Here: the worst single-peak-rate (unimodal) in-spec profile of the public specification, F_w, and lot means
F_sigma(s) = E[F_w(s / u)], log u ~ N(0, sigma^2) (unit-to-unit spread of the time scale, sigma = CV approximately).
Reported: Cmax / originator and whether F_sigma still meets the specification. Same model and PK as shape_grades.py."""
import numpy as np
from spec_range import ka_from_tmax, cmax_of_cdf
from public_specs import P
from public_specs_ref import REF, ref_cdf
from reference_curves import REFERENCE_CURVES as R
from shape_grades import sup_class, N_S, N_T

SIGMAS = (0.0, 0.05, 0.10, 0.20, 0.30)
NODES, WTS = np.polynomial.hermite_e.hermegauss(41)
WTS = WTS / WTS.sum()

if __name__ == "__main__":
    print("Lot mean of the worst unimodal in-spec profile with unit-to-unit time-scale spread sigma (log scale).")
    print("product                  | " + " | ".join(f"sigma {sg:.2f}" for sg in SIGMAS))
    for name, spec, th, tmax, _ in P:
        ke = np.log(2) / th; ka = ka_from_tmax(tmax, ke)
        smax = 1.5 * spec[-1][0]
        s = np.linspace(0, smax, N_S)
        tgrid = np.linspace(0.05, smax + 6 / ke, N_T); tfine = np.linspace(0.01, smax + 8 / ke, 4000)
        Fref = ref_cdf(R[REF[name]], smax, s)
        cref = cmax_of_cdf(Fref, s, ka, ke, tfine)
        _, p = sup_class(s, spec, ka, ke, "unimodal", tgrid, tfine)
        Fw = np.cumsum(p)
        sl = np.linspace(0, 4 * smax, 16001)
        Fw_fun = lambda x: np.interp(x, s, Fw, right=1.0)
        cells = []
        for sg in SIGMAS:
            if sg == 0:
                F = Fw_fun(sl)
            else:
                F = sum(w * Fw_fun(sl / np.exp(sg * z)) for z, w in zip(NODES, WTS))
            ok = all(lo - 1e-6 <= np.interp(t, sl, F) <= hi + 1e-6 for t, lo, hi in spec)
            cells.append(f"{cmax_of_cdf(F, sl, ka, ke, tfine) / cref:.2f}{'' if ok else '*'}")
        print(f"{name:24s} | " + " | ".join(f"{c:10s}" for c in cells))
    print("* = the lot mean no longer meets the specification")
