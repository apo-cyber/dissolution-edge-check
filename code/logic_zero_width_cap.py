"""Follow-up of logic_theorems_check.py: profiles that EQUAL the reference curve at every Orange Book
sampling time (zero-width spec), with the release rate capped at r x the steepest slope of the reference curve
(r = none, 3, 2, 1.5). Cmax range relative to the reference. Same model and PK as design_rules.py (all assumed)."""
import numpy as np
from multiprocessing import Pool
from spec_range import ka_from_tmax, sup_cmax, min_cmax, cmax_of_cdf
from public_specs import P
from public_specs_ref import REF, ref_cdf
from reference_curves import REFERENCE_CURVES as R
from design_rules import SAMPLING

CAPS = (None, 3.0, 2.0, 1.5)


def run(name):
    spec0, th, tmax = next((sp, t, tm) for n, sp, t, tm, _ in P if n == name)
    ke = np.log(2) / th; ka = ka_from_tmax(tmax, ke)
    last = spec0[-1][0]; smax = 1.5 * last
    s = np.linspace(0, smax, 601)
    tgrid = np.linspace(0.05, smax + 8 / ke, 400); tfine = np.linspace(0.01, smax + 8 / ke, 4000)
    Fref = ref_cdf(R[REF[name]], smax, s)
    cref = cmax_of_cdf(Fref, s, ka, ke, tfine)
    slope = np.max(np.diff(Fref)) / (s[1] - s[0])
    times = [t for t in SAMPLING if t <= last + 1e-9]
    out = []
    for pts, ts in (("public times", [t for t, _, _ in spec0]), (f"all {len(times)}", times)):
        spec = [(t, float(np.interp(t, s, Fref)), float(np.interp(t, s, Fref))) for t in ts]
        for cap in CAPS:
            ub = None if cap is None else cap * slope * (s[1] - s[0])
            _, vf, _ = sup_cmax(s, spec, ka, ke, tgrid, tfine, ub)
            _, mf, _ = min_cmax(s, spec, ka, ke, tgrid, tfine, ub)
            ok = "OK" if (mf / cref >= 0.8 and vf / cref <= 1.25) else ""
            out.append(f"{name:24s} | {pts:12s} | cap {'none' if cap is None else f'{cap:.1f}x':5s} | {mf / cref:.2f} - {vf / cref:.2f} {ok}")
    return out


if __name__ == "__main__":
    print("Zero-width spec = reference curve values at the listed times. Cmax range relative to the reference (OK = 0.80-1.25).")
    with Pool(8) as pool:
        for rows in pool.map(run, [p[0] for p in P]):
            print("\n".join(rows))
