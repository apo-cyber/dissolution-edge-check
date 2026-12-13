"""Numerical check of a monotonicity claim for the peak under a change of time scale.

Claim: if the unit response g is unimodal (g' changes sign once, + then -), then for ANY
input distribution S (dissolution times) the peak of C_theta(t) = E[g(t - theta S)] is non-increasing in theta > 0.
(Danskin: dCmax/dtheta = -E[S g'(t* - theta S)]; at the peak E[g'(t* - theta S)] = 0; g'(t* - theta s) changes sign once
in s, from - to +, so E[(S - s0) g'(t* - theta S)] >= 0.)

Checks: random discrete S (1-6 atoms, random weights, times 0-8 h) x random Bateman g (unimodal, log-concave), and
random unimodal but NOT log-concave g (gamma-like with a heavy tail, and a sum of a Bateman and a slower Bateman whose
peaks merge into one); plus controls that should fail: bimodal g (two separated peaks). For each case, Cmax on a grid of
theta in [0.2, 3]; count violations of monotonicity beyond the grid tolerance. All values are assumed.
"""
import numpy as np

rng = np.random.default_rng(20261107)
T = np.arange(0, 60, 0.005)  # hours
THETAS = np.linspace(0.2, 3.0, 57)


def bateman(u, ka, ke):
    u = np.clip(u, 0, None)
    return np.where(u > 0, (np.exp(-ke * u) - np.exp(-ka * u)) / (ka - ke), 0.0)  # positive for ka < ke too (flip-flop)


def cmax_curve(atoms, w, gfun):
    out = []
    for th in THETAS:
        C = sum(wi * gfun(T - th * si) for si, wi in zip(atoms, w))
        out.append(C.max())
    return np.array(out)


def is_unimodal(gfun):
    v = gfun(T)
    d = np.sign(np.diff(v)[v[1:] > 1e-12 * v.max()])
    d = d[d != 0]
    return np.sum(d[1:] != d[:-1]) <= 1


def run(kind, n=300):
    viol, worst = 0, 0.0
    for _ in range(n):
        if kind == "bateman":
            ka, ke = np.exp(rng.uniform(np.log(0.3), np.log(10))), np.exp(rng.uniform(np.log(0.05), np.log(1.5)))
            if abs(ka - ke) < 1e-3:
                continue
            gfun = lambda u, ka=ka, ke=ke: bateman(u, ka, ke)
        elif kind == "unimodal non-log-concave":
            # Bateman plus a smaller, slower Bateman (heavy shoulder); keep only unimodal draws
            ka, ke = np.exp(rng.uniform(np.log(1), np.log(10))), np.exp(rng.uniform(np.log(0.2), np.log(1.5)))
            a2, kb = rng.uniform(0.05, 0.4), np.exp(rng.uniform(np.log(0.05), np.log(0.3)))
            gfun = lambda u, ka=ka, ke=ke, a2=a2, kb=kb: bateman(u, ka, ke) + a2 * bateman(u, 0.5, kb)
            if not is_unimodal(gfun):
                continue
        else:  # bimodal control: two separated peaks (e.g. two absorption windows)
            ka, ke = np.exp(rng.uniform(np.log(3), np.log(10))), np.exp(rng.uniform(np.log(0.5), np.log(1.5)))
            lag, a2 = rng.uniform(3, 6), rng.uniform(0.5, 1.0)
            gfun = lambda u, ka=ka, ke=ke, lag=lag, a2=a2: bateman(u, ka, ke) + a2 * bateman(u - lag, ka, ke)
        k = rng.integers(1, 7)
        atoms = rng.uniform(0, 8, k); w = rng.dirichlet(np.ones(k))
        cm = cmax_curve(atoms, w, gfun)
        if not np.all(cm > 0):
            raise RuntimeError("zero peak: check g")
        rise = np.max(np.diff(cm) / cm[:-1])  # largest relative increase along theta
        if rise > 1e-3:
            viol += 1
        worst = max(worst, rise)
    return viol, worst


if __name__ == "__main__":
    for kind in ("bateman", "unimodal non-log-concave", "bimodal control"):
        v, w = run(kind)
        print(f"{kind:26s}: draws with Cmax rising in theta by > 0.1 %: {v} / 300; largest relative rise {w:.4f}")
