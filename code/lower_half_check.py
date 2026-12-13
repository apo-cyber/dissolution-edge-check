"""Theorem 1, lower half. Check of the one-sided-derivative (Danskin) argument.

Claim. Let F_e in S release a positive amount continuously over an interval I inside a gap (t_{j-1}, t_j] with I before
the peak time t* of C_{F_e}, and let t* be the ONLY time at which C_{F_e} attains its maximum. Move a small amount eps of
mass inside the gap from where g(t* - s) is high to where it is low. F(t_k) is unchanged at every specification time, so
the new profile F_eps is in S, and by Danskin's theorem
    d/d eps Cmax(F_eps) at 0+ = D(t*) = (change in C at t*) / eps < 0,
because the maximiser is unique. Hence Cmax(F_eps) < Cmax(F_e) for small eps. Applied to the edge with the smaller Cmax,
some in-spec profile is below both edges; the move never uses the width b_j - a_j (zero width included).

This script, for the two edge profiles of each public specification, for the originator's curve (zero-width case), and
for random 3-point specifications:
  (1) checks that the maximiser of C_{F_e} is unique (number of local maxima within 5 % of Cmax, and the largest other
      local maximum relative to Cmax);
  (2) moves a fraction eps of the mass that F_e releases in the gap at points where g(t* - s) is above its median over
      the gap to the gap point where g(t* - s) is smallest, and reports Cmax(F_eps) / Cmax(F_e) for several eps; the
      reverse move (upper half, as in the existing proof) is reported for comparison;
  (3) checks F_eps(t_k) = F_e(t_k) (discrete cdf; sources and target kept 2 grid steps inside the gap).
Model and PK as in spec_range.py / public_specs.py (all assumed).
"""
import numpy as np
from scipy.optimize import minimize_scalar
from spec_range import ka_from_tmax, edges, g
from public_specs import P
from public_specs_ref import REF, ref_cdf
from reference_curves import REFERENCE_CURVES as R

N_S = 4001
EPS = (0.01, 0.1, 0.5, 1.0)


def conc(p, s, ka, ke, t):
    return g(np.atleast_1d(t)[:, None] - s[None, :], ka, ke) @ p


def peak(p, s, ka, ke, tend):
    t = np.linspace(0.01, tend, 6000)
    c = conc(p, s, ka, ke, t)
    i = int(c.argmax())
    lo, hi = t[max(i - 1, 0)], t[min(i + 1, len(t) - 1)]
    r = minimize_scalar(lambda x: -conc(p, s, ka, ke, x)[0], bounds=(lo, hi), method="bounded", options={"xatol": 1e-9})
    # local maxima within 5 % of the maximum, other than the global one
    lm = [k for k in range(1, len(c) - 1) if c[k] >= c[k - 1] and c[k] >= c[k + 1]]
    others = [c[k] for k in lm if abs(t[k] - t[i]) > 3 * (t[1] - t[0])]
    return -r.fun, r.x, (max(others) / c[i] if others else 0.0), sum(1 for k in lm if c[k] >= 0.95 * c[i])


def move(p, s, ka, ke, tstar, gap, direction):
    """direction 'down': mass from high g(t*-s) to the lowest-g point of the gap; 'up': from low g to the highest-g point.
    Only points of the gap before t* with positive mass are sources; the target may be anywhere in the gap."""
    lo, hi = gap
    h = s[1] - s[0]
    in_gap = (s > lo + 2 * h) & (s < hi - 2 * h)  # strictly inside the gap, away from the specification times
    w = g(tstar - s, ka, ke)
    src_pool = in_gap & (s < tstar) & (p > 1e-12)
    if src_pool.sum() < 4:
        return None
    med = np.median(w[src_pool])
    if direction == "down":
        src = src_pool & (w > med); tgt = int(np.where(in_gap)[0][np.argmin(w[in_gap])])
    else:
        src = src_pool & (w < med); tgt = int(np.where(in_gap)[0][np.argmax(w[in_gap])])
    if src.sum() == 0:
        return None
    return src, tgt


def check(Fe, s, spec, ka, ke, label):
    tend = s[-1] + 8 / ke
    p = np.diff(np.r_[0.0, Fe])
    c0, tstar, other, n_near = peak(p, s, ka, ke, tend)
    ts = [0.0] + [t for t, _, _ in spec] + [s[-1]]
    gaps = [(ts[j - 1], ts[j]) for j in range(1, len(ts)) if ts[j - 1] < tstar]
    out = {"label": label, "c0": c0, "tstar": tstar, "other": other, "n_near": n_near}
    for direction in ("down", "up"):
        best = None
        for gap in gaps:
            mv = move(p, s, ka, ke, tstar, gap, direction)
            if mv is None:
                continue
            src, tgt = mv
            m = p[src].sum()
            deriv = (g(tstar - s[tgt], ka, ke) * m - (g(tstar - s[src], ka, ke) * p[src]).sum())  # dC(t*)/d eps
            ratios = []
            for eps in EPS:
                q = p.copy(); q[src] *= (1 - eps); q[tgt] += eps * m
                drift = max(abs(q[s <= t + 1e-12].sum() - p[s <= t + 1e-12].sum()) for t, _, _ in spec)  # F(t_k), discrete
                ratios.append((peak(q, s, ka, ke, tend)[0] / c0, drift))
            key = ratios[0][0] if direction == "down" else -ratios[0][0]
            if best is None or key < best[0]:
                best = (key, gap, deriv / c0, ratios)
        out[direction] = best
    return out


def show(o):
    d, u = o["down"], o["up"]
    fmt = lambda b: ("no gap with mass before t*" if b is None else
                     f"gap {b[1][0]:.2f}-{b[1][1]:.2f} h, dC(t*)/deps/Cmax {b[2]:+.3f}, ratio at eps "
                     + " ".join(f"{e}:{r:.4f}" for e, (r, _) in zip(EPS, b[3]))
                     + f", max |dF(t_k)| {max(dr for _, dr in b[3]):.1e}")
    print(f"  {o['label']:10s} t* {o['tstar']:6.2f} h | other local max / Cmax {o['other']:.3f}, local maxima within 5 %: {o['n_near']}")
    print(f"      lower half (down): {fmt(d)}")
    print(f"      upper half (up)  : {fmt(u)}")


def public():
    print("Public specifications: both edges and the originator's curve (zero width). S_MAX = 1.5 x last time.")
    for name, spec, th, tmax, _ in P:
        ke = np.log(2) / th; ka = ka_from_tmax(tmax, ke)
        smax = 1.5 * spec[-1][0]
        s = np.linspace(0, smax, N_S)
        Fu, Fl = edges(spec, smax, s)
        Fr = ref_cdf(R[REF[name]], smax, s)
        print(name)
        res = [check(Fl, s, spec, ka, ke, "slow edge"), check(Fu, s, spec, ka, ke, "fast edge"), check(Fr, s, spec, ka, ke, "originator")]
        for o in res:
            show(o)
        lower = min(res[:2], key=lambda o: o["c0"])
        print(f"   -> smaller edge = {lower['label']}; Cmax below it after the move: "
              f"{'yes' if lower['down'] and lower['down'][3][0][0] < 1 else 'NO'}")


def random_specs(n_spec=40, seed=20261109):
    """same draws as logic_theorems_check.part_a (same seed and order)."""
    rng = np.random.default_rng(seed)
    print("\nRandom 3-point specifications (draws of logic_theorems_check.py): edge with the smaller Cmax")
    n = n_ok = n_unique = 0; worst_other = 0.0; ratios = []
    for k in range(n_spec):
        t = np.sort(rng.uniform(0.5, 12, 3)); t = np.maximum.accumulate(t + np.arange(3) * 0.3)
        mids = np.sort(rng.uniform(0.15, 0.9, 3))
        w = rng.uniform(0.05, 0.15)
        th = rng.uniform(1, 10); tmax = rng.uniform(0.5, 3); ke = np.log(2) / th
        try:
            ka = ka_from_tmax(tmax, ke)
        except ValueError:
            continue
        smax = 1.5 * t[-1]
        s = np.linspace(0, smax, 2001)
        for width in (w, 0.0):
            spec = [(float(t[j]), float(max(0, mids[j] - width)), float(min(1, mids[j] + width))) for j in range(3)]
            if width == 0.0:
                spec[-1] = (spec[-1][0], spec[-1][1], spec[-1][1])
            Fu, Fl = edges(spec, smax, s)
            a, b = check(Fl, s, spec, ka, ke, "slow"), check(Fu, s, spec, ka, ke, "fast")
            o = min((a, b), key=lambda x: x["c0"])
            n += 1
            n_unique += o["n_near"] == 1
            worst_other = max(worst_other, o["other"])
            if o["down"] is not None and o["down"][3][0][0] < 1 and o["down"][2] < 0:
                n_ok += 1; ratios.append(o["down"][3][0][0])
    print(f"  specs (with and without width): {n}; single local maximum within 5 % of Cmax: {n_unique}; "
          f"largest other local max / Cmax: {worst_other:.3f}")
    print(f"  move lowers Cmax below the smaller edge (eps = {EPS[0]}): {n_ok} of {n}; ratio range {min(ratios):.5f}-{max(ratios):.5f}")


if __name__ == "__main__":
    public()
    random_specs()
