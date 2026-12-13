"""Worked example, step 4-5 for the hypothetical specification of Figure 1: the highest Cmax
over admitted profiles under the any-shape, concave (no burst) and Weibull premises, relative to the fast PL edge.
Specification 1 h 20-40 %, 4 h 50-70 %, 8 h >= 80 %; ka = 1 /h, ke = 0.2 /h; release complete by S_MAX = 16 h
(as in example_figure.py). Same LP / SLSQP code as for the products (spec_range, concave_band_check, restricted_sensitivity)."""
import numpy as np
from spec_range import sup_cmax, edges, cmax_of_cdf
import shape_grades as sg
from concave_band_check import sup_noburst, cmax_cells
from restricted_sensitivity import w_max

KA, KE, SMAX, L = 1.0, 0.2, 16.0, 8.0
SPEC = [(1.0, 0.20, 0.40), (4.0, 0.50, 0.70), (8.0, 0.80, 1.00)]
tf = np.linspace(0.01, SMAX + 8 / KE, 4000)
def cfast(s, tf_=tf):
    Fu, _ = edges(SPEC, SMAX, s); return cmax_of_cdf(Fu, s, KA, KE, tf_)
def cslow(s):
    _, Fl = edges(SPEC, SMAX, s); return cmax_of_cdf(Fl, s, KA, KE, tf)

if __name__ == "__main__":
    sF = np.linspace(0, SMAX, 4001)
    print(f"PL edges: slow / fast = {cslow(sF) / cfast(sF):.4f}")
    for n in (300, 600):
        s = np.linspace(0, SMAX, n + 1); tg = np.linspace(0.05, SMAX + 6 / KE, 400)
        _, v, p = sup_cmax(s, SPEC, KA, KE, tg, tf)
        print(f"any shape (grid {n}): sup / fast edge = {v / cfast(s):.4f}")
    big = p > 0.005
    print("  worst any-shape profile, masses:", ", ".join(f"{m:.3f} at {x:.2f} h" for x, m in zip(s[big], p[big])))
    for n_min in (2 * (sg.N_S - 1), sg.N_S - 1):   # finer grid first; both contain the specification times
        s = sg.aligned_grid(SMAX, [t for t, _, _ in SPEC], n_min=n_min); n = s.size; tg = np.linspace(0.05, SMAX + 6 / KE, sg.N_T)
        v, pc = sup_noburst(s, SPEC, KA, KE, tg, tf)
        print(f"concave, no burst ({n - 1} cells): sup / fast edge = {v / cmax_cells(edges(SPEC, SMAX, s)[0], s, KA, KE, tf):.4f}")
    Fc = np.cumsum(pc)
    print("  worst concave profile F at 1, 2, 4, 6, 8, 12 h:", [round(float(np.interp(x, s, Fc)), 3) for x in (1, 2, 4, 6, 8, 12)])
    Lb = [(0, 0.6 * L), (np.log(0.03 * L), np.log(4 * L)), (np.log(0.25), np.log(6))]
    print(f"Weibull with lag (SLSQP, lower bound): max / fast edge = {w_max(SPEC, SMAX, L, KA, KE, cfast, Lb):.4f}")
