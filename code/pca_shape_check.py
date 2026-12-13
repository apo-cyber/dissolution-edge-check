"""F + PCA: if one "shape-residual test" is added to a public dissolution specification, how far does the worst
in-spec Cmax shrink?

Range of shapes (PCA): lots F_lot(t) = F_ref(t/c), the originator's curve stretched by a time scale c
(ln c ~ N(0, SIG_C^2)), plus a measurement error N(0, SIG_E^2) at each time point; 400 such lots are put through PCA at
the measured times M (centre = the originator's values). The top k components are taken as "speed (and curvature)",
and the projection on the remaining directions is the shape residual.
Specification: the public three-point limits (public_specs.P) unchanged; in addition, for the lot's values x at M and
each remaining direction u, |u'(x - F_ref(M))| <= q (linear constraints; a box rather than a ball, so the admitted set
is slightly larger than the ball = the worst case comes out somewhat larger).
Worst and lowest Cmax by the same linear program as spec_range (only the constraints added). q = none should reproduce
public_specs_ref.txt (control).
PK and the 1:1 time scale assumed as in public_specs.py.
"""
import sys
import numpy as np
from multiprocessing import Pool
from scipy.optimize import linprog
from spec_range import ka_from_tmax, g, _cons, _peak, cmax_of_cdf
from public_specs import P
from public_specs_ref import REF, ref_cdf
from reference_curves import REFERENCE_CURVES as R

SAMPLING = (0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 24)
SIG_C, SIG_E, NLOT = 0.15, 0.01, 400
QS = (None, 0.10, 0.05, 0.02)
KS = (1, 2)


def pick(times, n):
    if n >= len(times):
        return list(times)
    idx = np.unique(np.round(np.linspace(0, len(times) - 1, n)).astype(int))
    return [times[i] for i in idx]


def ref_at(points, t):
    tp = np.array([p[0] for p in points], float); fp = np.minimum(np.maximum.accumulate([p[1] for p in points]), 1.0)
    return np.interp(t, tp, fp)


def shape_basis(points, M, k, rng):
    M = np.asarray(M, float)
    c = np.exp(rng.normal(0, SIG_C, NLOT))
    X = np.array([ref_at(points, M / ci) for ci in c]) + rng.normal(0, SIG_E, (NLOT, M.size))
    mu = ref_at(points, M)
    w, V = np.linalg.eigh(np.cov((X - mu).T, bias=False) + np.outer((X - mu).mean(0), (X - mu).mean(0)))
    V = V[:, ::-1]; w = w[::-1]
    return mu, V[:, k:], w


def extra_rows(s, M, mu, Ures, q):
    if q is None or Ures.shape[1] == 0:
        return np.zeros((0, s.size)), np.zeros(0)
    Cm = np.array([(s <= t + 1e-9).astype(float) for t in M])      # F(M) = Cm p
    A, b = [], []
    for u in Ures.T:
        row = u @ Cm; c0 = u @ mu
        A += [row, -row]; b += [q + c0, q - c0]
    return np.array(A), np.array(b)


def sup_min(s, spec, A2, b2, ka, ke, tgrid, tfine):
    A, b = _cons(s, spec)
    A = np.vstack([A, A2]) if A2.size else A
    b = np.r_[b, b2]
    Aeq, beq = np.ones((1, s.size)), [1.0]
    def at(t):
        r = linprog(-g(t - s, ka, ke), A_ub=A, b_ub=b, A_eq=Aeq, b_eq=beq, bounds=(0, None), method="highs")
        return (-r.fun, r.x) if r.status == 0 else (-np.inf, None)
    vals = [at(t) for t in tgrid]
    kk = int(np.argmax([v[0] for v in vals]))
    if vals[kk][1] is None:
        return np.nan, np.nan
    step = tgrid[1] - tgrid[0]; best_v, best_p = vals[kk]
    for t in np.linspace(tgrid[kk] - step, tgrid[kk] + step, 21):
        v, p = at(max(t, 1e-3))
        if v > best_v:
            best_v, best_p = v, p
    sup = _peak(best_p, s, ka, ke, tfine)
    n = s.size
    G = g(tgrid[:, None] - s[None, :], ka, ke)
    A_ub = np.vstack([np.hstack([G, -np.ones((tgrid.size, 1))]), np.hstack([A, np.zeros((A.shape[0], 1))])])
    r = linprog(np.r_[np.zeros(n), 1.0], A_ub=A_ub, b_ub=np.r_[np.zeros(tgrid.size), b],
                A_eq=np.r_[np.ones(n), 0.0][None], b_eq=[1.0], bounds=[(0, None)] * n + [(None, None)], method="highs")
    mn = _peak(r.x[:n], s, ka, ke, tfine) if r.status == 0 else np.nan
    return mn, sup


def run(name):
    rng = np.random.default_rng(11)
    spec, th, tmax = next((sp, t, tm) for n, sp, t, tm, _ in P if n == name)
    ke = np.log(2) / th; ka = ka_from_tmax(tmax, ke)
    last = spec[-1][0]; smax = 1.5 * last
    s = np.linspace(0, smax, 601)
    tgrid = np.linspace(0.05, smax + 8 / ke, 300); tfine = np.linspace(0.01, smax + 8 / ke, 4000)
    pts = R[REF[name]]
    cref = cmax_of_cdf(ref_cdf(pts, smax, s), s, ka, ke, tfine)
    times_all = [t for t in SAMPLING if t <= last + 1e-9]
    designs = [("public 3", [t for t, _, _ in spec]), ("5 points", pick(times_all, 5)), (f"all {len(times_all)}", times_all)]
    out = []
    # range of Cmax over the originator stretched in time that meets the public spec (width of the 'same shape' family)
    cs = np.exp(np.linspace(-1.0, 1.0, 201))
    fam = []
    for c in cs:
        if all(lo - 1e-9 <= ref_at(pts, t / c) <= hi + 1e-9 for t, lo, hi in spec):
            pc = [(tt * c, f) for tt, f in pts]
            fam.append(cmax_of_cdf(ref_cdf(pc, smax, s), s, ka, ke, tfine) / cref)
    famtxt = f"{min(fam):.2f} - {max(fam):.2f}" if fam else "none"
    out.append(f"{name:24s} | time-scale family inside the public spec: Cmax {famtxt}")
    done_none = False
    for dname, M in designs:
        for k in KS:
            if k >= len(M):
                continue
            mu, Ures, w = shape_basis(pts, M, k, rng)
            share = w[:k].sum() / w.sum()
            for q in QS:
                if q is None and done_none:
                    continue
                A2, b2 = extra_rows(s, M, mu, Ures, q)
                mn, sup = sup_min(s, spec, A2, b2, ka, ke, tgrid, tfine)
                lo, hi = mn / cref, sup / cref
                ok = "OK" if (lo >= 0.80 and hi <= 1.25) else "  "
                tag = "no shape check (control)" if q is None else f"{dname:9s} k={k} (PC share {share:.3f}) q={int(q * 100):2d}%"
                out.append(f"{name:24s} | {tag:44s} | {lo:.2f} - {hi:.2f} {ok}")
                if q is None:
                    done_none = True
    return out


if __name__ == "__main__":
    names = [n for n, *_ in P if not n.startswith("propranolol")]
    if len(sys.argv) > 1:
        names = [n for n in names if sys.argv[1] in n]
    print(f"Public spec + shape-residual check from PCA of time-scaled reference lots (sig_c {SIG_C}, sig_e {SIG_E}). "
          "Cmax relative to the reference; OK = within 0.80-1.25.")
    with Pool(min(7, len(names))) as pool:
        for lines in pool.map(run, names):
            print("\n".join(lines), flush=True)
