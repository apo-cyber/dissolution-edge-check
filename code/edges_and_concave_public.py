"""Edges and concave profiles: (a) piecewise-linear (PL) edges for the +/-10 and +/-5 bands around the
originator (and the public limits, for comparison): Cmax / originator of the slow and fast edge and their ratio;
(b) concave profiles without a burst at time zero (release rate never rises) under the public limits.
Same model and conventions as concave_band_check.py / spec_range.py (all assumed)."""
import numpy as np
from multiprocessing import Pool
from spec_range import ka_from_tmax, edges, cmax_of_cdf
from public_specs import P
from public_specs_ref import REF, ref_cdf
from reference_curves import REFERENCE_CURVES as R
import shape_grades as sg
from concave_band_check import sup_noburst, cmax_cells


def run(name):
    spec0, th, tmax = next((sp, t, tm) for n_, sp, t, tm, _ in P if n_ == name)
    ke = np.log(2) / th; ka = ka_from_tmax(tmax, ke)
    smax = 1.5 * spec0[-1][0]
    sF = np.linspace(0, smax, 4001); tf = np.linspace(0.01, smax + 8 / ke, 4000)
    Fr = ref_cdf(R[REF[name]], smax, sF); cref = cmax_of_cdf(Fr, sF, ka, ke, tf)
    rv = [float(np.interp(t, sF, Fr)) for t, _, _ in spec0]
    out = [name]
    for lab, w in (("public", None), ("+/-10", 0.10), ("+/-5", 0.05)):
        spec = spec0 if w is None else [(t, max(0, v - w), min(1, v + w)) for (t, _, _), v in zip(spec0, rv)]
        Fu, Fl = edges(spec, smax, sF)
        cf, cs = cmax_of_cdf(Fu, sF, ka, ke, tf) / cref, cmax_of_cdf(Fl, sF, ka, ke, tf) / cref
        line = f"  {lab:6s} | PL edges slow {cs:.4f} fast {cf:.4f} ratio {cf / cs:.4f}"
        if w is None:
            s = sg.aligned_grid(smax, [t for t, _, _ in spec]); tg = np.linspace(0.05, smax + 6 / ke, sg.N_T)
            cref2 = cmax_cells(ref_cdf(R[REF[name]], smax, s), s, ka, ke, tf)
            c, _ = sup_noburst(s, spec, ka, ke, tg, tf)
            line += f" | concave, no burst, sup {c / cref2:.4f}"
        out.append(line)
    return "\n".join(out)


if __name__ == "__main__":
    print("PL edges by width, and concave (no burst) under the public limits. Cmax / originator.")
    with Pool(8) as pool:
        for b in pool.map(run, [p[0] for p in P]):
            print(b, flush=True)
