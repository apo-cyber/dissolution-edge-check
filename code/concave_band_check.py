"""Concave profiles (non-increasing release rate, no burst at time zero) within the +/-5 and +/-10 bands: the
release rate is constant within each grid cell and never rises from cell to cell (sup_noburst), so F is piecewise
linear, concave and F(0) = 0. At least 300 release-time cells on a uniform grid that contains the specification
times, 200 t refined. Cmax / originator. Time scale 1:1, S_MAX = 1.5 L, PK as in public_specs.py (all assumed)."""
import numpy as np
from scipy.optimize import linprog
from multiprocessing import Pool
from spec_range import ka_from_tmax
from public_specs import P
from public_specs_ref import REF, ref_cdf
from reference_curves import REFERENCE_CURVES as R
import shape_grades as sg


def G_int(x, ka, ke):
    """Antiderivative of the Bateman function g: int_0^x g(u) du (0 for x <= 0)."""
    xc = np.clip(np.asarray(x, float), 0, None)
    return ka / (ka - ke) * ((1 - np.exp(-ke * xc)) / ke - (1 - np.exp(-ka * xc)) / ka)


def cell_kernel(t, s, ka, ke):
    """C(t) per unit mass released at a constant rate over each cell (s_i, s_i+1] of the grid s."""
    t = np.asarray(t, float)[..., None]
    return (G_int(t - s[:-1], ka, ke) - G_int(t - s[1:], ka, ke)) / np.diff(s)


def cmax_cells(F, s, ka, ke, tfine):
    """Cmax of the piecewise-linear profile with values F at the grid points s (exact within each cell)."""
    return (cell_kernel(tfine, s, ka, ke) @ np.diff(F)).max()


def sup_noburst(s, spec, ka, ke, tgrid, tfine):
    """Concave profiles without a burst, in continuous time on a uniform grid s whose points include the specification
    times: the release rate is constant within each cell (s_i, s_i+1] and non-increasing from cell to cell, so F is
    piecewise linear, concave and F(0) = 0. LP in the cell masses q_i for each t of tgrid (then refined locally).
    Returns the highest Cmax (exact for the profile found) and the masses at the grid points, p_0 = 0 and
    p_i+1 = q_i, so that cumsum(p) is F at the grid points."""
    n = s.size - 1
    A, b = [], []
    for tj, lo, hi in spec:
        row = (s[1:] <= tj + 1e-9).astype(float)
        if hi < 1:
            A.append(row); b.append(hi)
        if lo > 0:
            A.append(-row); b.append(-lo)
    for i in range(n - 1):
        r = np.zeros(n); r[i + 1] = 1; r[i] = -1; A.append(r); b.append(0.0)
    A, b = np.array(A), np.array(b)
    def at(t):
        r = linprog(-cell_kernel(t, s, ka, ke), A_ub=A, b_ub=b, A_eq=np.ones((1, n)), b_eq=[1.0], bounds=(0, None),
                    method="highs")
        return (-r.fun, r.x) if r.status == 0 else (-np.inf, None)
    best = (-np.inf, None, None)
    for t in tgrid:
        v, q = at(t)
        if v > best[0]:
            best = (v, q, t)
    if best[1] is None:
        return np.nan, None
    step = tgrid[1] - tgrid[0]
    v, q = best[0], best[1]
    for t in np.linspace(max(best[2] - step, 1e-3), best[2] + step, 11):
        vv, qq = at(t)
        if vv > v:
            v, q = vv, qq
    return (cell_kernel(tfine, s, ka, ke) @ q).max(), np.r_[0.0, q]


def run(name):
    spec0, th, tmax = next((sp, t, tm) for n_, sp, t, tm, _ in P if n_ == name)
    ke = np.log(2) / th; ka = ka_from_tmax(tmax, ke)
    smax = 1.5 * spec0[-1][0]
    s = sg.aligned_grid(smax, [t for t, _, _ in spec0])   # specification times on the grid
    tgrid = np.linspace(0.05, smax + 6 / ke, sg.N_T); tfine = np.linspace(0.01, smax + 8 / ke, 4000)
    Fr = ref_cdf(R[REF[name]], smax, s)
    cref = cmax_cells(Fr, s, ka, ke, tfine)   # exact for the piecewise-linear originator curve
    rv = [float(np.interp(t, s, Fr)) for t, _, _ in spec0]
    out = [name]
    for w in (0.05, 0.10):
        spec = [(t, max(0, v - w), min(1, v + w)) for (t, _, _), v in zip(spec0, rv)]
        c2, p2 = sup_noburst(s, spec, ka, ke, tgrid, tfine)
        out.append(f"  +/-{int(w * 100):2d}: concave, no burst " + ("none" if p2 is None else f"{c2 / cref:.4f}"))
    return "\n".join(out)


if __name__ == "__main__":
    print("Concave profiles in the narrow bands: highest Cmax / originator.")
    with Pool(8) as pool:
        for b in pool.map(run, [p[0] for p in P]):
            print(b, flush=True)
