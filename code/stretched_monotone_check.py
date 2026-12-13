"""Stretched-target premise with release complete by S_MAX: is Cmax still non-increasing along the chain?
Lemma 2 needs F_theta(t) = F_ref(t / theta) for all t. With the paper's convention that release is complete by S_MAX,
a copy slower than the target releases at S_MAX whatever remains (as in band_grades.py), so the family is no longer an
exact time scaling. This script evaluates Cmax on the admitted theta grid (same grids as band_grades.py) and reports the
largest increase of Cmax with theta (positive = the edges would not bound the family), and the edge ratio to 4 decimals.
Cmax / originator, typical subject, time scale 1:1, S_MAX = 1.5 x last specification time."""
import numpy as np
from multiprocessing import Pool
from spec_range import ka_from_tmax, g
from public_specs import P
from public_specs_ref import REF, ref_cdf
from reference_curves import REFERENCE_CURVES as R


def run(name):
    spec, th, tmax = next((sp, t, tm) for n_, sp, t, tm, _ in P if n_ == name)
    ke = np.log(2) / th; ka = ka_from_tmax(tmax, ke)
    smax = 1.5 * spec[-1][0]
    s = np.linspace(0, smax, 6001); tf = np.linspace(0.01, smax + 8 / ke, 4000)
    Fr = ref_cdf(R[REF[name]], smax, s); cref = (g(tf[:, None] - s[None, :], ka, ke) @ np.diff(np.r_[0.0, Fr])).max()
    ts = np.array([t for t, _, _ in spec]); rv = np.interp(ts, s, Fr)
    specs = {"public": spec,
             "band10": [(t, max(0.0, v - 0.10), min(1.0, v + 0.10)) for t, v in zip(ts, rv)],
             "band5": [(t, max(0.0, v - 0.05), min(1.0, v + 0.05)) for t, v in zip(ts, rv)]}
    sl = np.linspace(0, 8 * smax, 16001); Frl = ref_cdf(R[REF[name]], smax, sl)
    tfl = np.linspace(0.01, 8 * smax + 8 / ke, 4000); Gl = g(tfl[:, None] - sl[None, :], ka, ke)
    cml = lambda F: (Gl @ np.diff(np.r_[0.0, F])).max()
    Ffun = lambda x: np.interp(x, sl, Frl, right=1.0)
    lines = []
    for lab, lim in specs.items():
        lo_v = np.array([l for _, l, _ in lim]); hi_v = np.array([h for _, _, h in lim])
        thetas = np.exp(np.linspace(np.log(0.2), np.log(5), 2001))
        ok = [x for x in thetas if np.all(Ffun(ts / x) >= lo_v - 1e-9) and np.all(Ffun(ts / x) <= hi_v + 1e-9)]
        grid = ok[::max(1, len(ok) // 120)] + [ok[-1]]
        c = np.array([cml(np.where(sl >= smax, 1.0, Ffun(sl / x))) / cref for x in grid])
        rise = float(np.max(np.diff(c))) if c.size > 1 else 0.0
        inside = (c.min() >= min(c[0], c[-1]) - 1e-9) and (c.max() <= max(c[0], c[-1]) + 1e-9)
        lines.append(f"{name:24s} | {lab:6s} | theta {grid[0]:.3f}-{grid[-1]:.3f} ({len(grid)} values) | "
                     f"edges {c[-1]:.4f}, {c[0]:.4f} | R {c[0] / c[-1]:.6f} | family {c.min():.4f}-{c.max():.4f} "
                     f"(lowest at theta {grid[int(np.argmin(c))]:.3f}) | largest rise {rise:+.2e} | "
                     f"family within its edges: {inside}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(__doc__.splitlines()[0])
    with Pool(4) as pool:
        for block in pool.map(run, [p[0] for p in P]):
            print(block, flush=True)
