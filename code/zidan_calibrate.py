"""Lamotrigine: calibrating the absorption step of the surrogate.

The surrogate (absorbed fraction of the correlation entering the circulation directly) over-predicts the medium lot's
Cmax (3,710 ng/mL for 300 mg, against 3,120 predicted by the original model and 2,940 observed) and under-predicts the
fast/medium contrast (1.08 against 1.15 predicted and 1.23 observed). The only free element is a first-order
absorption step with rate ka between the absorbed fraction and the circulation.

1. Scan ka: medium-lot Cmax (ng/mL) and tmax, fast/medium and slow/medium ratios.
2. Solve for the ka that reproduces the medium-lot Cmax of the original model (3,120) and the observed one (2,940).
3. At those ka: any-shape supremum (exact reduction, linear program in Fa), the Weibull family of the observed lots
   widened by 0 / 25 / 50 %, and the stretched-target edges (limits relaxed by 2 points), as in zidan_absorption.py."""
import numpy as np
from scipy.optimize import linprog, minimize, brentq
from zidan_case import h, SMAX, T7, MED, T2, FAST, SLOW, curve, AL, BE, K21, VC
from weibull_edges import weib
from add_timepoint import sup_reduced

DOSE_UG = 3e5                                                     # 300 mg; u is per litre -> ug/L = ng/mL
c1 = (AL - K21) / ((AL - BE) * VC); c2 = (K21 - BE) / ((AL - BE) * VC)
def kern(ka):
    if ka is None:
        return lambda x: np.where(np.asarray(x) >= 0, c1 * np.exp(-AL * np.clip(x, 0, None)) + c2 * np.exp(-BE * np.clip(x, 0, None)), 0.0)
    return lambda x: np.where(np.asarray(x) > 0, sum(c * ka / (ka - lam) * (np.exp(-lam * np.clip(x, 0, None)) - np.exp(-ka * np.clip(x, 0, None))) for c, lam in ((c1, AL), (c2, BE))), 0.0)

s2 = np.linspace(0, SMAX, 1351); tf2 = np.linspace(0, SMAX + 120, 6001)
def profile_cmax(K, F):
    C = K(tf2[:, None] - s2[None, :]) @ np.diff(np.r_[0.0, h(F)]); i = int(np.argmax(C)); return C[i], tf2[i]

def summary(ka):
    K = kern(ka); cm, tm = profile_cmax(K, curve(T7, MED, s2))
    return cm * DOSE_UG, tm, profile_cmax(K, curve(T2, FAST, s2))[0] / cm, profile_cmax(K, curve(T2, SLOW, s2))[0] / cm

if __name__ == "__main__":
    print("1. Scan of the absorption rate (none = absorbed fraction enters the circulation directly)")
    print("   ka (/h) | medium Cmax (ng/mL) | medium tmax (h) | fast / medium | slow / medium")
    for ka in (None, 5.0, 3.0, 2.0, 1.5, 1.0, 0.75, 0.5, 0.35, 0.25):
        m, tm, f, s = summary(ka)
        print(f"   {'none' if ka is None else f'{ka:5.2f}':>8s} | {m:8.0f} | {tm:5.2f} | {f:.3f} | {s:.3f}")
    print("   targets: their model 3,120 ng/mL, fast 1.15, slow 0.96; observed 2,940 ng/mL, fast 1.23, slow 0.93")
    kas = {}
    for lab, target in (("their model", 3120.0), ("observed", 2940.0)):
        kas[lab] = brentq(lambda k: summary(k)[0] - target, 0.05, 50)
    print("\n2. ka reproducing the medium-lot Cmax: " + ", ".join(f"{lab} {v:.3f} /h" for lab, v in kas.items()))
    print("\n3. Results at the calibrated ka (Cmax relative to the medium lot)")
    tsj = np.array([2., 6., 18.]); lo = np.array([0, 0, .8]); hi = np.array([.1, .45, 1.])
    taus = (10.81, 14.31, 19.61); bets = (1.34, 1.61, 1.71)
    for lab, ka in [("none", None)] + list(kas.items()):
        K = kern(ka)
        xs = np.linspace(0, 30, 300001); mode = 0.0 if ka is None else xs[int(np.argmax(K(xs)))]
        cref = profile_cmax(K, curve(T7, MED, s2))[0]
        m, tm, f, s = summary(ka)
        tau = [2.0, 6.0, 18.0]; zlo = [0.0, 0.0, float(h(0.8))]; zhi = [float(h(0.10)), float(h(0.45)), 1.0]
        # exact supremum: same reduction; cref from the same grid as profile_cmax (medium lot)
        anys = sup_reduced(K, mode, tau, zlo, zhi, SMAX, np.linspace(0.0, SMAX + 20, 800))[0] / cref
        cmF = lambda F: profile_cmax(K, F)[0] / cref
        F_of = lambda p: weib(s2, 0.0, np.exp(p[0]), np.exp(p[1]), SMAX)
        fam = []
        for w in (0.0, 0.25, 0.5):
            bnd = [(np.log(min(taus) / (1 + w)), np.log(max(taus) * (1 + w))), (np.log(min(bets) / (1 + w)), np.log(max(bets) * (1 + w)))]
            pts = []
            for a in np.linspace(*bnd[0], 41):
                for bb in np.linspace(*bnd[1], 41):
                    F = F_of((a, bb)); v = np.interp(tsj, s2, F)
                    if np.all(v >= lo - 1e-9) and np.all(v <= hi + 1e-9): pts.append((cmF(F), (a, bb)))
            pts.sort(key=lambda x: x[0]); best = pts[-1]
            cons = [{"type": "ineq", "fun": lambda p: np.interp(tsj, s2, F_of(p)) - lo}, {"type": "ineq", "fun": lambda p: hi - np.interp(tsj, s2, F_of(p))}]
            for _, p0 in pts[-6:]:
                r = minimize(lambda p: -cmF(F_of(p)), p0, method="SLSQP", bounds=bnd, constraints=cons)
                v = np.interp(tsj, s2, F_of(r.x))
                if np.all(v >= lo - 1e-6) and np.all(v <= hi + 1e-6) and cmF(F_of(r.x)) > best[0]: best = (cmF(F_of(r.x)), tuple(r.x))
            fam.append(best[0])
        # stretched medium lot, limits relaxed by 2 points
        st = []
        for th in np.linspace(0.6, 1.6, 1001):
            F = np.interp(s2 / th, list(T7) + [SMAX], list(np.maximum.accumulate(np.array(MED) / 100)) + [1.0]); F[-1] = 1.0  # complete by S_MAX
            v = np.interp(tsj, s2, F)
            if np.all(v >= lo - 0.02 - 1e-9) and np.all(v <= hi + 0.02 + 1e-9): st.append(cmF(F))
        kal = "none" if ka is None else f"{ka:.3f}"
        print(f"  {lab:12s} ka {kal:>6s} /h | medium {m:.0f} ng/mL, tmax {tm:.2f} h | fast {f:.3f}, slow {s:.3f} | "
              f"any shape {anys:.3f} | Weibull family 0/25/50 % {fam[0]:.3f} / {fam[1]:.3f} / {fam[2]:.3f} | stretched edges {min(st):.3f}, {max(st):.3f}")
