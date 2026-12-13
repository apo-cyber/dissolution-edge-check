"""Between-subject variability and the BE decision for the in-spec profiles of the public specifications.

For each product (time scale 1:1), five in vitro profiles are compared with the reference (originator) curve:
the slow and fast edges, and the in-spec profiles that give the minimum and the supremum of Cmax for the typical
subject (the LP solutions of spec_range.py). Virtual subjects: ka and ke log-normal around the typical values
(public_specs.py) with between-subject SD omega on the log scale (0.3 by default), independent; dose-normalized,
linear PK, in vivo release = in vitro dissolution.

Reported per profile: the population geometric mean ratio (GMR) of Cmax test/reference over N_SUBJ virtual subjects,
and the probability that a standard 2 x 2 crossover BE study with n subjects concludes BE for Cmax (90 % CI of the GMR
within 0.80-1.25), given a within-subject CV. The trial is simulated from the normal model of the log ratio:
mean log GMR, residual SD sigma_w = sqrt(ln(1 + CV_w^2)); 20 000 simulated trials. All values are assumed.
"""
import numpy as np
from scipy.signal import fftconvolve
from scipy.stats import t as tdist
from spec_range import analyse, ka_from_tmax, edges
from public_specs import P
from public_specs_ref import REF, ref_cdf
from reference_curves import REFERENCE_CURVES as R

N_SUBJ, OMEGA, N_GRID = 400, 0.3, 600
rng = np.random.default_rng(20261107)


def cmax_subjects(p, ds, ka, ke, horizon):
    """Cmax per subject for one discrete release distribution p on a uniform grid of step ds (dose-normalized)."""
    u = np.arange(0, horizon, ds)
    kas, kes = ka[:, None], ke[:, None]
    G = kas * (np.exp(-kes * u) - np.exp(-kas * u)) / (kas - kes)
    C = fftconvolve(G, p[None, :], axes=1)
    return C.max(1)


def be_power(log_gmr, cv_w, n, nsim=20000):
    sw = np.sqrt(np.log(1 + cv_w ** 2))
    df = n - 2
    se = sw * np.sqrt(2.0 / n)
    d = rng.normal(log_gmr, se, nsim)
    s = sw * np.sqrt(rng.chisquare(df, nsim) / df) * np.sqrt(2.0 / n)
    q = tdist.ppf(0.95, df)
    return np.mean((d - q * s > np.log(0.8)) & (d + q * s < np.log(1.25)))


if __name__ == "__main__":
    print(f"{N_SUBJ} virtual subjects, between-subject SD of ln ka and ln ke {OMEGA}; time scale 1:1; reference = originator curve")
    print("GMR of Cmax (test/reference) and P(conclude BE for Cmax) for n = 24 with within-subject CV 20 % / 30 %")
    print("product                  | profile      | GMR  | P(BE) CV20 | P(BE) CV30")
    for name, spec, th, tmax, note in P:
        ke0 = np.log(2) / th
        ka0 = ka_from_tmax(tmax, ke0)
        last = spec[-1][0]
        smax = 1.5 * last
        o = analyse(spec, smax, ka0, ke0, n_s=(N_GRID,))
        s = o[N_GRID]["s"]
        ds = s[1] - s[0]
        Fu, Fl = edges(spec, smax, s)
        prof = {
            "reference": np.diff(np.r_[0.0, ref_cdf(R[REF[name]], smax, s)]),
            "slow edge": np.diff(np.r_[0.0, Fl]),
            "fast edge": np.diff(np.r_[0.0, Fu]),
            "worst low": o[N_GRID]["pmin"],
            "worst high": o[N_GRID]["pmax"],
        }
        ka = ka0 * np.exp(OMEGA * rng.standard_normal(N_SUBJ))
        ke = ke0 * np.exp(OMEGA * rng.standard_normal(N_SUBJ))
        ok = np.abs(ka - ke) > 1e-3 * ke
        ka, ke = ka[ok], ke[ok]
        horizon = smax + 10 / ke0
        cm = {k: cmax_subjects(v, ds, ka, ke, horizon) for k, v in prof.items()}
        for k in ("slow edge", "fast edge", "worst low", "worst high"):
            lr = np.log(cm[k] / cm["reference"])
            g = np.exp(lr.mean())
            p20, p30 = be_power(lr.mean(), 0.2, 24), be_power(lr.mean(), 0.3, 24)
            tag = f"  [{note}]" if (note and k == "slow edge") else ""
            print(f"{name:24s} | {k:12s} | {g:4.2f} | {p20:10.2f} | {p30:10.2f}{tag}", flush=True)
