"""Graded picture: range of Cmax over in-spec profiles under successively stronger shape premises.

Premises (classes of lot profiles):
  any       : every distribution function (as in public_specs_ref.py / logic_zero_width_cap.py)
  unimodal  : release rate rises to one maximum and then falls (lag phases and late single bursts allowed); the
              position of the maximum is free: LP for each of N_MODES positions, extreme over positions, then the
              best (mode, t) refined
  concave   : release rate never rises (no lag); typical of matrix products
  timescale : the originator's curve stretched in time, F(t) = F_ref(t / theta) -- a chain (Lemma 2); theta ranges
              over the values for which the stretched curve meets the specification
Specifications: the public three-point limits; zero width at the three specification times; zero width at all
sampling times of the originator's curve up to the last specification time.
Cmax relative to the originator's curve. Time scale 1:1, S_MAX = 1.5 x last specification time, PK as in
public_specs.py (all assumed). Also: whether the originator's own curve belongs to the class.
"""
import numpy as np
from multiprocessing import Pool
from scipy.optimize import linprog
from spec_range import ka_from_tmax, g, cmax_of_cdf, _cons
from public_specs import P
from public_specs_ref import REF, ref_cdf
from reference_curves import REFERENCE_CURVES as R
from design_rules import SAMPLING

N_S = 301
N_T = 200
N_MODES = 40


def aligned_grid(smax, times, n_min=N_S - 1, n_max=20 * (N_S - 1)):
    """Uniform release-time grid 0, smax/N, ..., smax with the smallest N >= n_min for which every specification time is
    a grid point, so that the limits act exactly at their times (a shape constraint such as concavity needs a uniform
    grid). Falls back to N = n_min if no such N exists up to n_max."""
    for n in range(n_min, n_max + 1):
        if all(abs(t * n / smax - round(t * n / smax)) < 1e-9 * n for t in times):
            return np.linspace(0, smax, n + 1)
    return np.linspace(0, smax, n_min + 1)


def shape_rows(n, cls, mode=None):
    rows = []
    for i in range(n - 1):
        r = np.zeros(n)
        if cls == "concave" or (cls == "unimodal" and i >= mode):
            r[i + 1] = 1; r[i] = -1
        elif cls == "unimodal":
            r[i] = 1; r[i + 1] = -1
        else:
            continue
        rows.append(r)
    return np.array(rows) if rows else np.zeros((0, n))


class Prob:
    def __init__(self, s, spec, ka, ke, cls, mode=None):
        self.s, self.ka, self.ke, self.n = s, ka, ke, s.size
        A, b = _cons(s, spec)
        Sh = shape_rows(self.n, cls, mode)
        self.A = np.vstack([A, Sh]) if Sh.size else A
        self.b = np.r_[b, np.zeros(Sh.shape[0])]

    def at(self, t):
        r = linprog(-g(t - self.s, self.ka, self.ke), A_ub=self.A, b_ub=self.b, A_eq=np.ones((1, self.n)), b_eq=[1.0],
                    bounds=(0, None), method="highs")
        return (-r.fun, r.x) if r.status == 0 else (-np.inf, None)

    def minimum(self, tgrid, tfine):
        G = g(tgrid[:, None] - self.s[None, :], self.ka, self.ke)
        A_ub = np.vstack([np.hstack([G, -np.ones((tgrid.size, 1))]), np.hstack([self.A, np.zeros((self.A.shape[0], 1))])])
        r = linprog(np.r_[np.zeros(self.n), 1.0], A_ub=A_ub, b_ub=np.r_[np.zeros(tgrid.size), self.b],
                    A_eq=np.r_[np.ones(self.n), 0.0][None], b_eq=[1.0], bounds=[(0, None)] * self.n + [(None, None)], method="highs")
        return (g(tfine[:, None] - self.s[None, :], self.ka, self.ke) @ r.x[:self.n]).max() if r.status == 0 else np.nan


def sup_class(s, spec, ka, ke, cls, tgrid, tfine):
    modes = [None] if cls != "unimodal" else list(np.unique(np.linspace(0, s.size - 1, N_MODES).astype(int)))
    best = (-np.inf, None, None, None)
    for m in modes:
        pr = Prob(s, spec, ka, ke, cls, m)
        for t in tgrid:
            v, p = pr.at(t)
            if v > best[0]:
                best = (v, p, m, t)
    if best[1] is None:
        return np.nan, None
    v, p, m, t0 = best
    step = tgrid[1] - tgrid[0]
    nb = [m] if m is None else [mm for mm in range(max(0, m - 8), min(s.size - 1, m + 8) + 1, 2)]
    for mm in nb:
        pr = Prob(s, spec, ka, ke, cls, mm)
        for t in np.linspace(max(t0 - step, 1e-3), t0 + step, 11):
            vv, pp = pr.at(t)
            if vv > v:
                v, p = vv, pp
    return (g(tfine[:, None] - s[None, :], ka, ke) @ p).max(), p


def min_class(s, spec, ka, ke, cls, tgrid, tfine):
    modes = [None] if cls != "unimodal" else list(np.unique(np.linspace(0, s.size - 1, N_MODES).astype(int)))
    vals = [Prob(s, spec, ka, ke, cls, m).minimum(tgrid, tfine) for m in modes]
    vals = [v for v in vals if np.isfinite(v)]
    return min(vals) if vals else np.nan


def in_class(Fref, cls):
    p = np.diff(Fref); d = np.diff(p)  # masses between grid points (no spurious zero mass at s = 0)
    d = np.where(np.abs(d) < 1e-9, 0, d)
    if cls == "concave":
        return bool(np.all(d <= 0))
    sg = np.sign(d); sg = sg[sg != 0]
    return bool(np.all(np.diff(sg) <= 0))


def timescale_range(Fref_fun, spec, smax, ka, ke, tfine, cref):
    """theta with F_ref(t_j / theta) within limits; Cmax over the admissible theta (computed on a theta grid)."""
    thetas = np.exp(np.linspace(np.log(0.2), np.log(5), 801))
    ok = [th for th in thetas if all(lo - 1e-9 <= Fref_fun(t / th) <= hi + 1e-9 for t, lo, hi in spec)]
    if not ok:
        return np.nan, np.nan, np.nan, np.nan
    s = np.linspace(0, 8 * smax, 8001)
    cs = []
    for th in (min(ok), max(ok)):
        F = np.where(s >= smax, 1.0, Fref_fun(s / th))  # complete by S_MAX
        cs.append(cmax_of_cdf(F, s, ka, ke, tfine) / cref)
    return min(ok), max(ok), min(cs), max(cs)


def run(name):
    spec0, th, tmax = next((sp, t, tm) for n_, sp, t, tm, _ in P if n_ == name)
    ke = np.log(2) / th; ka = ka_from_tmax(tmax, ke)
    last = spec0[-1][0]; smax = 1.5 * last
    s = aligned_grid(smax, [t for t, _, _ in spec0])   # specification times on the grid
    tgrid = np.linspace(0.05, smax + 6 / ke, N_T); tfine = np.linspace(0.01, smax + 8 / ke, 4000)
    Fref = ref_cdf(R[REF[name]], smax, s)
    cref = cmax_of_cdf(Fref, s, ka, ke, tfine)
    sF = np.linspace(0, smax, 20001)
    FrefF = ref_cdf(R[REF[name]], smax, sF)
    Fref_fun = lambda x: np.interp(x, sF, FrefF, right=1.0)
    times_all = [t for t in SAMPLING if t <= last + 1e-9]
    specs = {"public limits": spec0,
             "zero width, 3 times": [(t, float(Fref_fun(t)), float(Fref_fun(t))) for t, _, _ in spec0],
             f"zero width, all {len(times_all)} times": [(t, float(Fref_fun(t)), float(Fref_fun(t))) for t in times_all]}
    lines = [f"{name:24s} | originator in class: unimodal {in_class(Fref, 'unimodal')}, concave {in_class(Fref, 'concave')}"]
    for sname, spec in specs.items():
        for cls in ("any", "unimodal", "concave"):
            sup, _ = sup_class(s, spec, ka, ke, cls, tgrid, tfine)
            mn = min_class(s, spec, ka, ke, cls, tgrid, tfine)
            lines.append(f"{'':24s} | {sname:22s} | {cls:9s} | {mn / cref:.3f} - {sup / cref:.3f}")
        if sname == "public limits":
            a, b, c1, c2 = timescale_range(Fref_fun, spec, smax, ka, ke, tfine, cref)
            lines.append(f"{'':24s} | {sname:22s} | timescale | {c1:.3f} - {c2:.3f}   (theta {a:.3f}-{b:.3f})")
    return "\n".join(lines)


if __name__ == "__main__":
    print(f"Cmax / originator over in-spec profiles by shape premise. Grid: {N_S} release times, {N_T} t (refined), {N_MODES} modes.")
    with Pool(8) as pool:
        for block in pool.map(run, [p[0] for p in P]):
            print(block, flush=True)
