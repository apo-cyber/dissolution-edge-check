"""Steady state under repeated dosing of the same lot: highest admitted Cmax at steady state,
relative to the steady-state Cmax of the reference curve, for lamotrigine (once daily, tau = 24 h) and theophylline
(originator +/- 5 points at 4, 10 and 24 h; twice daily, tau = 12 h, and once daily for comparison).

At steady state C_ss(t) = sum_{k>=0} C_single(t + k tau) for t in [0, tau), which is again linear in the release
profile, with the kernel K_ss(t - s) = sum_k g(t + k tau - s). The any-shape maximum is then a linear program for each
t (release masses on a 0.05 h grid, limits as cumulative constraints; for lamotrigine in Fa through the increasing
correlation), maximized over t on a 0.05 h grid: a grid value, i.e. a lower bound on the supremum. The same program
with no earlier doses (single dose) is printed as a check against the paper's single-dose values. For lamotrigine the
Weibull family of the observed lots (widened by 0 / 25 / 50 %) is scanned on a 61 x 61 grid (a lower bound)."""
import numpy as np
from scipy.optimize import linprog, brentq
from zidan_case import u, h, SMAX as LSMAX, T7, MED, curve
from weibull_edges import weib
from public_specs import P
from public_specs_ref import REF, ref_cdf
from reference_curves import REFERENCE_CURVES as R


def kss(g, tau, nd):
    return lambda x: sum(g(x + k * tau) for k in range(nd))


def worst_any(K, s, A, lo, hi, tgrid):
    """max over t of max_p sum_i p_i K(t - s_i) s.t. lo_j <= A_j p <= hi_j, sum p = 1, p >= 0."""
    A_ub = np.vstack([A, -A]); b_ub = np.r_[hi, -np.asarray(lo)]
    best = -1.0
    for t in tgrid:
        r = linprog(-K(t - s), A_ub=A_ub, b_ub=b_ub, A_eq=np.ones((1, s.size)), b_eq=[1.0], bounds=(0, None), method="highs")
        if r.status == 0: best = max(best, -r.fun)
    return best


def cmax_profile(K, s, dq, tgrid):
    return max(float(K(t - s) @ dq) for t in tgrid)


def lamotrigine():
    s = np.arange(0, LSMAX + 1e-9, 0.05); spec_t = [2.0, 6.0, 18.0]
    A = np.array([(s <= tj + 1e-9).astype(float) for tj in spec_t])
    lo = [0.0, 0.0, float(h(0.80))]; hi = [float(h(0.10)), float(h(0.45)), 1.0]
    dq_med = np.diff(np.r_[0.0, h(curve(T7, MED, s))])
    out = {}
    for lab, tau, nd in (("single dose", 24.0, 1), ("once daily, steady state", 24.0, 40)):
        K = kss(u, tau, nd)
        tg = np.arange(0, (LSMAX + 30) if nd == 1 else tau, 0.05)
        cref = cmax_profile(K, s, dq_med, tg)
        anys = worst_any(K, s, A, lo, hi, tg) / cref
        taus = (10.81, 14.31, 19.61); bets = (1.34, 1.61, 1.71); fam = []
        for w in (0.0, 0.25, 0.5):
            best = 0.0
            for a in np.linspace(np.log(min(taus) / (1 + w)), np.log(max(taus) * (1 + w)), 61):
                for b in np.linspace(np.log(min(bets) / (1 + w)), np.log(max(bets) * (1 + w)), 61):
                    F = weib(s, 0.0, np.exp(a), np.exp(b), LSMAX); v = np.interp([2, 6, 18], s, F)
                    if v[0] <= 0.10 + 1e-9 and v[1] <= 0.45 + 1e-9 and v[2] >= 0.80 - 1e-9:
                        best = max(best, cmax_profile(K, s, np.diff(np.r_[0.0, h(F)]), tg[::2]))
            fam.append(best / cref)
        out[lab] = (anys, fam)
    return out


def theophylline():
    name = "theophylline ER tab (3)"
    spec0, th, tmax = next((sp, t, tm) for n_, sp, t, tm, _ in P if n_ == name)
    ke = np.log(2) / th; ka = brentq(lambda k: np.log(k / ke) / (k - ke) - tmax, ke * 1.0001, 200)
    g = lambda x: np.where(np.asarray(x) > 0, ka * (np.exp(-ke * np.clip(x, 0, None)) - np.exp(-ka * np.clip(x, 0, None))) / (ka - ke), 0.0)
    smax = 1.5 * spec0[-1][0]; s = np.arange(0, smax + 1e-9, 0.05)
    Fr = ref_cdf(R[REF[name]], smax, s); ts = [t for t, _, _ in spec0]; rv = np.interp(ts, s, Fr)
    A = np.array([(s <= tj + 1e-9).astype(float) for tj in ts])
    lo = np.clip(rv - 0.05, 0, 1); hi = np.clip(rv + 0.05, 0, 1)
    dq = np.diff(np.r_[0.0, Fr]); out = {}
    for lab, tau, nd in (("single dose", 12.0, 1), ("twice daily, steady state", 12.0, 30), ("once daily, steady state", 24.0, 20)):
        K = kss(g, tau, nd)
        tg = np.arange(0, (smax + 30) if nd == 1 else tau, 0.05)
        out[lab] = worst_any(K, s, A, lo, hi, tg) / cmax_profile(K, s, dq, tg)
    return out


if __name__ == "__main__":
    print("Steady state: highest admitted Cmax / reference (grid values, lower bounds on the supremum)")
    print("Lamotrigine (published limits; reference = medium lot as read; any shape absorbed directly):")
    for lab, (a, fam) in lamotrigine().items():
        print(f"  {lab:28s}: any shape {a:.3f} | Weibull family of the observed lots 0/25/50 % {fam[0]:.3f} / {fam[1]:.3f} / {fam[2]:.3f}")
    print("Theophylline (originator +/- 5 points at 4, 10, 24 h; any shape):")
    for lab, v in theophylline().items():
        print(f"  {lab:28s}: any shape {v:.3f}")
