"""What must be added to a dissolution specification so that EVERY profile
meeting it has a Cmax within the BE limits (0.80-1.25 of the reference) for the typical subject?

Candidate specifications are profile bands around the reference (originator) curve: n time points taken from the
sampling times of the Japanese Orange Book curves (0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 24 h, those up to the
last time of the public specification), limits F_ref(t) +/- w (clipped to [0, 1]). n = the 3 public time points
(with the band, not the public limits), 5, 7, 9 and all; w = 5, 10, 15 percentage points. Optionally the release rate
is capped at r times the steepest slope of the reference curve. Output: in-spec minimum and supremum of Cmax relative
to the reference; "OK" when both are within 0.80-1.25. Time scale 1:1, PK as in public_specs.py. All assumed.
"""
import numpy as np
from multiprocessing import Pool
from scipy.optimize import linprog
from spec_range import ka_from_tmax, sup_cmax, min_cmax, cmax_of_cdf
from public_specs import P
from public_specs_ref import REF, ref_cdf
from reference_curves import REFERENCE_CURVES as R

SAMPLING = (0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 24)
WS = (0.05, 0.10, 0.15)
CAPS = (None, 2.0)


def pick(times, n):
    """n time points spread over the list (always including the last)."""
    if n >= len(times):
        return list(times)
    idx = np.unique(np.round(np.linspace(0, len(times) - 1, n)).astype(int))
    return [times[i] for i in idx]


def run(name):
    spec0, th, tmax = next((sp, t, tm) for n, sp, t, tm, _ in P if n == name)
    ke = np.log(2) / th; ka = ka_from_tmax(tmax, ke)
    last = spec0[-1][0]; smax = 1.5 * last
    s = np.linspace(0, smax, 601)
    tgrid = np.linspace(0.05, smax + 8 / ke, 400); tfine = np.linspace(0.01, smax + 8 / ke, 4000)
    Fref = ref_cdf(R[REF[name]], smax, s)
    cref = cmax_of_cdf(Fref, s, ka, ke, tfine)
    slope_ref = np.max(np.diff(Fref)) / (s[1] - s[0])
    times_all = [t for t in SAMPLING if t <= last + 1e-9]
    designs = [("public times", [t for t, _, _ in spec0])] + [(f"{n} points", pick(times_all, n)) for n in (5, 7, 9)] + [(f"all {len(times_all)}", times_all)]
    out = []
    for cap in CAPS:
        ub = None if cap is None else cap * slope_ref * (s[1] - s[0])
        for dname, ts in designs:
            for w in WS:
                spec = [(t, max(0.0, float(np.interp(t, s, Fref)) - w), min(1.0, float(np.interp(t, s, Fref)) + w)) for t in ts]
                v, vf, _ = sup_cmax(s, spec, ka, ke, tgrid, tfine, ub)
                m, mf, _ = min_cmax(s, spec, ka, ke, tgrid, tfine, ub)
                lo, hi = mf / cref, vf / cref
                ok = "OK" if (lo >= 0.80 and hi <= 1.25) else "  "
                out.append(f"{name:24s} | cap {('none' if cap is None else f'{cap:g}x ref'):8s} | {dname:12s} | w {int(w * 100):2d} | {lo:.2f} - {hi:.2f} {ok}")
    return out


if __name__ == "__main__":
    names = [n for n, *_ in P if not n.startswith("propranolol")]
    print("Profile-band specifications around the reference: in-spec Cmax range relative to the reference (OK = within 0.80-1.25)")
    with Pool(7) as pool:
        for lines in pool.map(run, names):
            print("\n".join(lines), flush=True)
