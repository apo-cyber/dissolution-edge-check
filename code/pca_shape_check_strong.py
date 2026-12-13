"""Stress test of pca_shape_check.py: the strongest shape specification on principal components.

In addition to the public three-point limits, at all sampling times M
  - the scores of the top k components are confined to the box +/-3 sqrt(eigenvalue) of the past lots (a specification
    in principal-component coordinates, of the Tsong, Hammerstrom & Chen 1997 type)
  - the residual in the remaining directions is confined to |u'(x - mu)| <= q
The spread of the past lots SIG_C (SD of the time scale) is set to 0.05 / 0.10 / 0.15; the smaller, the narrower the
specification.
Comparison: the range of Cmax over the time-scale family with the same SIG_C (|ln c| <= 3 SIG_C) = the answer when
"the same shape" is really assumed.
"""
import numpy as np
from multiprocessing import Pool
import pca_shape_check as base
from spec_range import ka_from_tmax, cmax_of_cdf
from public_specs import P
from public_specs_ref import REF, ref_cdf
from reference_curves import REFERENCE_CURVES as R


def rows(s, M, mu, V, w, k, q):
    Cm = np.array([(s <= t + 1e-9).astype(float) for t in M])
    A, b = [], []
    for j in range(V.shape[1]):
        u = V[:, j]; row = u @ Cm; c0 = u @ mu
        lim = 3 * np.sqrt(w[j]) if j < k else q
        A += [row, -row]; b += [lim + c0, lim - c0]
    return np.array(A), np.array(b)


def run(args):
    name, sigc = args
    base.SIG_C = sigc
    rng = np.random.default_rng(13)
    spec, th, tmax = next((sp, t, tm) for n, sp, t, tm, _ in P if n == name)
    ke = np.log(2) / th; ka = ka_from_tmax(tmax, ke)
    last = spec[-1][0]; smax = 1.5 * last
    s = np.linspace(0, smax, 601)
    tgrid = np.linspace(0.05, smax + 8 / ke, 300); tfine = np.linspace(0.01, smax + 8 / ke, 4000)
    pts = R[REF[name]]
    cref = cmax_of_cdf(ref_cdf(pts, smax, s), s, ka, ke, tfine)
    M = [t for t in base.SAMPLING if t <= last + 1e-9]
    fam = []
    for c in np.exp(np.linspace(-3 * sigc, 3 * sigc, 61)):
        fam.append(cmax_of_cdf(ref_cdf([(tt * c, f) for tt, f in pts], smax, s), s, ka, ke, tfine) / cref)
    out = [f"{name:24s} sig_c {sigc:.2f} | time-scale family |ln c|<=3sig: Cmax {min(fam):.2f} - {max(fam):.2f}"]
    Mv = np.asarray(M, float)
    c = np.exp(rng.normal(0, sigc, base.NLOT))
    X = np.array([base.ref_at(pts, Mv / ci) for ci in c]) + rng.normal(0, base.SIG_E, (base.NLOT, Mv.size))
    mu = base.ref_at(pts, Mv)
    D = X - mu
    w, V = np.linalg.eigh(D.T @ D / (len(D) - 1)); w, V = w[::-1], V[:, ::-1]
    for k in (1, 2):
        for q in (0.05, 0.02, 0.01):
            A2, b2 = rows(s, M, mu, V, w, k, q)
            mn, sup = base.sup_min(s, spec, A2, b2, ka, ke, tgrid, tfine)
            lo, hi = mn / cref, sup / cref
            ok = "OK" if (lo >= 0.80 and hi <= 1.25) else "  "
            out.append(f"{name:24s} sig_c {sigc:.2f} | all {len(M):2d} pts, k={k} scores<=3sd, residual q={int(q * 100)}% | {lo:.2f} - {hi:.2f} {ok}")
    return out


if __name__ == "__main__":
    names = [n for n, *_ in P if not n.startswith("propranolol")]
    jobs = [(n, sc) for n in names for sc in (0.05, 0.10, 0.15)]
    print("Strongest PCA specification: public spec + PC scores within 3 SD of historical lots + residual box, all sampling times.")
    with Pool(7) as pool:
        for lines in pool.map(run, jobs):
            print("\n".join(lines), flush=True)
