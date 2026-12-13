"""Does the zero-width result survive when the in-spec profiles
are restricted to realistic shape classes?

Classes (on the release-time grid, p_i = mass released in cell i, i.e. the release rate):
  any       : no shape restriction (as in logic_zero_width_cap.py)
  concave   : non-increasing release rate (p_0 >= p_1 >= ...), i.e. F concave; excludes lag phases
  unimodal  : release rate increases up to some mode and then decreases (sigmoid or concave F); the mode is free,
              so the LP is solved for each mode position on a coarse set and the extreme over modes is taken
Specifications: (a) zero width at the three public specification times (F equal to the originator's curve there),
(b) the public three-point limits. Cmax relative to the originator's curve. S_MAX = 1.5 x the last specification time.
Time scale 1:1, PK as in public_specs.py (all assumed). Also reports whether the originator's own curve belongs to
each class (a class that excludes the reference is not a fair restriction for that product).
"""
import numpy as np
from multiprocessing import Pool
from scipy.optimize import linprog
from spec_range import ka_from_tmax, g, cmax_of_cdf, _cons
from public_specs import P
from public_specs_ref import REF, ref_cdf
from reference_curves import REFERENCE_CURVES as R

N_S = 241          # release-time grid
N_MODES = 30       # mode positions tried for the unimodal class


def shape_rows(n, cls, mode=None):
    rows = []
    if cls == "concave":
        for i in range(n - 1):
            r = np.zeros(n); r[i + 1] = 1; r[i] = -1; rows.append(r)          # p_{i+1} - p_i <= 0
    elif cls == "unimodal":
        for i in range(n - 1):
            r = np.zeros(n)
            if i < mode:
                r[i] = 1; r[i + 1] = -1                                          # p_i <= p_{i+1} up to the mode
            else:
                r[i + 1] = 1; r[i] = -1                                          # p_{i+1} <= p_i after it
            rows.append(r)
    return np.array(rows) if rows else np.zeros((0, n))


def solve(s, spec, ka, ke, cls, tgrid, tfine, mode=None):
    """returns (min Cmax, sup Cmax) for one class (and one mode for 'unimodal'); nan if infeasible."""
    n = s.size
    A, b = _cons(s, spec)
    Sh = shape_rows(n, cls, mode)
    A_all = np.vstack([A, Sh]) if Sh.size else A
    b_all = np.r_[b, np.zeros(Sh.shape[0])]
    # sup: max over t of max_p sum p g(t - s)
    best = -np.inf; best_p = None
    for t in tgrid:
        r = linprog(-g(t - s, ka, ke), A_ub=A_all, b_ub=b_all, A_eq=np.ones((1, n)), b_eq=[1.0], bounds=(0, None), method="highs")
        if r.status != 0:
            return np.nan, np.nan
        if -r.fun > best:
            best, best_p = -r.fun, r.x
    sup = (g(tfine[:, None] - s[None, :], ka, ke) @ best_p).max()
    # min: epigraph
    G = g(tgrid[:, None] - s[None, :], ka, ke)
    A_ub = np.vstack([np.hstack([G, -np.ones((tgrid.size, 1))]), np.hstack([A_all, np.zeros((A_all.shape[0], 1))])])
    r = linprog(np.r_[np.zeros(n), 1.0], A_ub=A_ub, b_ub=np.r_[np.zeros(tgrid.size), b_all],
                A_eq=np.r_[np.ones(n), 0.0][None], b_eq=[1.0], bounds=[(0, None)] * n + [(None, None)], method="highs")
    mn = (g(tfine[:, None] - s[None, :], ka, ke) @ r.x[:n]).max() if r.status == 0 else np.nan
    return mn, sup


def in_class(Fref, cls):
    p = np.diff(np.r_[0.0, Fref])
    d = np.diff(p)
    if cls == "concave":
        return bool(np.all(d <= 1e-9))
    sgn = np.sign(np.where(np.abs(d) < 1e-9, 0, d)); sgn = sgn[sgn != 0]
    return bool(np.all(np.diff(sgn) <= 0))   # +...+ then -...-


def run(name):
    spec0, th, tmax = next((sp, t, tm) for n_, sp, t, tm, _ in P if n_ == name)
    ke = np.log(2) / th; ka = ka_from_tmax(tmax, ke)
    smax = 1.5 * spec0[-1][0]
    s = np.linspace(0, smax, N_S)
    tgrid = np.linspace(0.1, smax + 6 / ke, 120); tfine = np.linspace(0.01, smax + 8 / ke, 3000)
    Fref = ref_cdf(R[REF[name]], smax, s)
    cref = cmax_of_cdf(Fref, s, ka, ke, tfine)
    specs = {"zero width, 3 times": [(t, float(np.interp(t, s, Fref)), float(np.interp(t, s, Fref))) for t, _, _ in spec0],
             "public limits": spec0}
    out = [f"{name:24s} | reference in class: concave {in_class(Fref, 'concave')}, unimodal rate {in_class(Fref, 'unimodal')}"]
    for sname, spec in specs.items():
        for cls in ("any", "concave", "unimodal"):
            if cls == "unimodal":
                vals = [solve(s, spec, ka, ke, cls, tgrid, tfine, mode=k) for k in np.unique(np.linspace(0, N_S - 1, N_MODES).astype(int))]
                vals = [v for v in vals if np.isfinite(v[1])]
                mn = min(v[0] for v in vals) if vals else np.nan
                sup = max(v[1] for v in vals) if vals else np.nan
            else:
                mn, sup = solve(s, spec, ka, ke, cls, tgrid, tfine)
            out.append(f"{'':24s} | {sname:20s} | {cls:8s} | {mn / cref:.2f} - {sup / cref:.2f}")
    return "\n".join(out)


if __name__ == "__main__":
    print("Cmax relative to the originator's curve over in-spec profiles of a shape class (grid 241, t-grid 120; coarser than")
    print("the main runs, so the 'any' row is a check against logic_zero_width_cap.txt / public_specs_ref.txt).")
    with Pool(8) as pool:
        for block in pool.map(run, [p[0] for p in P]):
            print(block)
