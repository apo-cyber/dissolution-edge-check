"""Range of Cmax over all dissolution profiles that meet a multi-point dissolution specification, against the two
edge profiles. Library + command line.

Model (assumed): in vivo input = in vitro dissolution (Level A, time scale 1:1); linear PK with a Bateman unit
response (first-order absorption ka, elimination ke); a profile is a distribution of dissolution times on a grid
s_i in [0, S_MAX] with masses p_i >= 0, sum = 1 (complete by S_MAX). Specification: F(t_j) in [a_j, b_j].

 sup Cmax: for each t, an LP maximizing sum p_i g(t - s_i); maximum over a t-grid, refined around the best t.
           The LP solution is an in-spec discrete profile, so its Cmax (evaluated on a fine t-grid) is a valid lower
           bound of the supremum; refining the s-grid shows convergence.
 min Cmax: LP in epigraph form on a t-grid. Its value is the minimum for that s-grid with the peak constrained only
           on the t-grid; the Cmax of the LP solution evaluated on a fine t-grid is an upper bound of that minimum.
           Both are reported at two s-grid resolutions.
Edge profiles: piecewise-linear F through the upper limits (fast edge) and the lower limits (slow edge), F(0) = 0,
reaching 1 at the first time the limits allow (fast) or at S_MAX (slow).
"""
import numpy as np
from scipy.optimize import linprog, brentq


def ka_from_tmax(tmax, ke):
    """first-order absorption rate giving the Bateman tmax = ln(ka/ke)/(ka - ke) for an immediate-release dose."""
    f = lambda ka: np.log(ka / ke) / (ka - ke) - tmax
    return brentq(f, ke * 1.0001, 200.0)


def g(u, ka, ke):
    u = np.asarray(u, float)
    uc = np.clip(u, 0, None)
    return np.where(u > 0, ka * (np.exp(-ke * uc) - np.exp(-ka * uc)) / (ka - ke), 0.0)


def _cons(s, spec):
    A, b = [], []
    for tj, lo, hi in spec:
        row = (s <= tj + 1e-9).astype(float)
        if hi < 1:
            A.append(row); b.append(hi)
        if lo > 0:
            A.append(-row); b.append(-lo)
    return np.array(A), np.array(b)


def _peak(p, s, ka, ke, tfine):
    return (g(tfine[:, None] - s[None, :], ka, ke) @ p).max()


def sup_cmax(s, spec, ka, ke, tgrid, tfine, ub=None):
    A, b = _cons(s, spec)
    def at(t):
        r = linprog(-g(t - s, ka, ke), A_ub=A, b_ub=b, A_eq=np.ones((1, s.size)), b_eq=[1.0], bounds=(0, ub), method="highs")
        return (-r.fun, r.x) if r.status == 0 else (-np.inf, None)
    vals = [at(t) for t in tgrid]
    k = int(np.argmax([v[0] for v in vals]))
    step = tgrid[1] - tgrid[0]
    best_v, best_p = vals[k]
    for t in np.linspace(tgrid[k] - step, tgrid[k] + step, 41):
        v, p = at(max(t, 1e-3))
        if v > best_v:
            best_v, best_p = v, p
    return best_v, _peak(best_p, s, ka, ke, tfine), best_p


def min_cmax(s, spec, ka, ke, tgrid, tfine, ub=None):
    A, b = _cons(s, spec)
    n = s.size
    G = g(tgrid[:, None] - s[None, :], ka, ke)
    A_ub = np.vstack([np.hstack([G, -np.ones((tgrid.size, 1))]), np.hstack([A, np.zeros((A.shape[0], 1))])])
    r = linprog(np.r_[np.zeros(n), 1.0], A_ub=A_ub, b_ub=np.r_[np.zeros(tgrid.size), b],
                A_eq=np.r_[np.ones(n), 0.0][None], b_eq=[1.0], bounds=[(0, ub)] * n + [(None, None)], method="highs")
    if r.status != 0:
        return np.nan, np.nan, None
    p = r.x[:n]
    return r.fun, _peak(p, s, ka, ke, tfine), p


def edges(spec, smax, s):
    ts = np.r_[0.0, [t for t, _, _ in spec]]
    hi = np.maximum.accumulate(np.r_[0.0, [h for _, _, h in spec]])
    lo = np.maximum.accumulate(np.r_[0.0, [l for _, l, _ in spec]])
    # fast edge: through the upper limits; after the last limit it rises to 1 at the slope of its last segment (or at once)
    tf = list(ts); vf = list(hi)
    if vf[-1] < 1:
        tf.append(smax); vf.append(1.0)
    Fu = np.interp(s, tf, vf)
    Fl = np.interp(s, list(ts) + [smax], list(lo) + [1.0])
    return Fu, Fl


def mid(spec, smax, s):
    """reference batch: piecewise-linear F through the midpoints of the limits (upper limit 1 where none is given)."""
    ts = np.r_[0.0, [t for t, _, _ in spec], smax]
    m = np.maximum.accumulate(np.r_[0.0, [(l + h) / 2 for _, l, h in spec], 1.0])
    return np.interp(s, ts, m)


def cmax_of_cdf(F, s, ka, ke, tfine):
    p = np.diff(np.r_[0.0, F])
    return _peak(p, s, ka, ke, tfine)


def analyse(spec, smax, ka, ke, n_s=(300, 600), cap=None):
    """cap: release-rate cap as a multiple of the steepest slope of the two edge profiles (None = no cap)."""
    tend = smax + 8 / ke
    tgrid = np.linspace(0.05, tend, 400)
    tfine = np.linspace(0.01, tend, 4000)
    out = {}
    sF = np.linspace(0, smax, 4001)
    Fu, Fl = edges(spec, smax, sF)
    out["fast_edge"] = cmax_of_cdf(Fu, sF, ka, ke, tfine)
    out["slow_edge"] = cmax_of_cdf(Fl, sF, ka, ke, tfine)
    out["mid"] = cmax_of_cdf(mid(spec, smax, sF), sF, ka, ke, tfine)
    slope = max(np.max(np.diff(np.r_[0.0, Fu])), np.max(np.diff(np.r_[0.0, Fl]))) / (sF[1] - sF[0])
    out["edge_slope"] = slope
    for n in n_s:
        s = np.linspace(0, smax, n + 1)
        ub = None if cap is None else cap * slope * (s[1] - s[0])
        v, vfine, pmax = sup_cmax(s, spec, ka, ke, tgrid, tfine, ub)
        m, mfine, pmin = min_cmax(s, spec, ka, ke, tgrid, tfine, ub)
        out[n] = dict(sup_lp=v, sup_fine=vfine, min_lp=m, min_fine=mfine, pmax=pmax, pmin=pmin, s=s)
    return out


def describe(p, s, kmax=4):
    if p is None:
        return "-"
    # group neighbouring grid masses into blocks
    idx = np.where(p > 1e-4)[0]
    blocks, cur = [], [idx[0]]
    for i in idx[1:]:
        if i - cur[-1] <= 2:
            cur.append(i)
        else:
            blocks.append(cur); cur = [i]
    blocks.append(cur)
    blocks.sort(key=lambda b: -p[b].sum())
    blocks = sorted(blocks[:kmax], key=lambda b: s[b[0]])
    return ", ".join(f"{p[b].sum() * 100:.0f} % at {s[b[0]]:.1f}-{s[b[-1]]:.1f} h" if len(b) > 1 else f"{p[b].sum() * 100:.0f} % at {s[b[0]]:.1f} h" for b in blocks)


if __name__ == "__main__":
    # self-test on the hypothetical spec of theorem2_spec_range.py (ka 1, ke 0.2; expected about 0.28 - 0.63)
    spec = [(1.0, 0.20, 0.40), (4.0, 0.50, 0.70), (8.0, 0.80, 1.0)]
    o = analyse(spec, 16.0, 1.0, 0.2)
    print(f"edges fast {o['fast_edge']:.3f} slow {o['slow_edge']:.3f}")
    for n in (300, 600):
        r = o[n]
        print(f"n_s {n}: sup {r['sup_lp']:.3f} (fine {r['sup_fine']:.3f}) [{describe(r['pmax'], r['s'])}] | "
              f"min {r['min_lp']:.3f} (fine {r['min_fine']:.3f}) [{describe(r['pmin'], r['s'])}]")
