"""The range of Cmax over all profiles that meet PUBLIC multi-point
dissolution specifications of extended-release products (Japanese Pharmacopoeia 18 and the Japanese Pharmaceutical
Codex part III as reprinted by NIHS; sources and reading conventions in Online Resource 1 of the paper), against the
two edge profiles.

PK: ke = ln 2 / half-life (immediate-release value); ka from the immediate-release tmax (Bateman). Where no
immediate-release tmax could be used, it is ASSUMED and marked. In vivo release = in vitro dissolution (1:1) is an
assumption for every product. S_MAX (time by which release is complete) = 1.5 x the last specification time; the
minimum is also given with S_MAX = the last time (release complete at the last point).
Caveats: propranolol AUC falls with slower release (first pass), so the constant-AUC
model does not hold; valproate is nonlinear at high total concentrations; linearity is stated only for theophylline.
"""
import numpy as np
from spec_range import analyse, ka_from_tmax, describe

P = [  # name, spec [(h, lo, hi)], half-life h, IR tmax h, note on tmax
    ("bezafibrate ER tab", [(1.5, .15, .45), (2.5, .30, .60), (8, .75, 1)], 2.98, 2.0, "IR tmax assumed"),
    ("diclofenac ER cap", [(0.5, .15, .45), (70 / 60, .35, .65), (6, .80, 1)], 1.2, 1.0, "IR tmax assumed (label 2.72 h fed exceeds the Bateman limit)"),
    ("nifedipine L tab", [(0.5, .20, .50), (1, .35, .65), (12, .70, 1)], 1.8, 0.6, ""),
    ("propranolol ER cap", [(2.5, .15, .45), (5, .35, .65), (24, .85, 1)], 3.9, 1.5, "AUC not constant (first pass)"),
    ("disopyramide ER tab", [(1, .15, .45), (3, .35, .65), (10, .70, 1)], 6.05, 3.25, ""),
    ("diltiazem ER cap", [(2, .05, .30), (6, .25, .55), (24, .85, 1)], 4.5, 3.0, "IR tmax 3-5 h, 3 h used"),
    ("valproate ER tab A", [(4, .15, .45), (6, .35, .65), (12, .75, 1)], 9.54, 0.92, "nonlinear at high conc."),
    ("theophylline ER tab (3)", [(4, .15, .45), (10, .35, .65), (24, .70, 1)], 10.0, 1.5, "IR tmax assumed"),
]

if __name__ == "__main__":
    print("Cmax over all in-spec profiles. Reference = mid-spec batch (piecewise-linear through the midpoints) = 1.")
    print("BE limits for Cmax: 0.80-1.25. Rate cap = release rate <= 2 x the steepest slope of the edge profiles.")
    print("product                  | t1/2 ka   | edges slow, fast | in-spec min - sup     | with rate cap     | min if complete at last time | note")
    for name, spec, th, tmax, note in P:
        ke = np.log(2) / th
        ka = ka_from_tmax(tmax, ke)
        last = spec[-1][0]
        o = analyse(spec, 1.5 * last, ka, ke)
        oc = analyse(spec, 1.5 * last, ka, ke, n_s=(600,), cap=2.0)
        o1 = analyse(spec, last, ka, ke, n_s=(600,))
        r = o["mid"]
        b = o[600]; a = o[300]
        conv = max(abs(a["sup_fine"] - b["sup_fine"]), abs(a["min_fine"] - b["min_fine"])) / r
        print(f"{name:24s} | {th:4.1f} {ka:4.2f} | {o['slow_edge'] / r:.2f}, {o['fast_edge'] / r:.2f}       | {b['min_fine'] / r:.2f} - {b['sup_fine'] / r:.2f} (grid {conv:.3f}) "
              f"| {oc[600]['min_fine'] / r:.2f} - {oc[600]['sup_fine'] / r:.2f}       | {o1[600]['min_fine'] / r:.2f}                         | {note}")
        print(f"    sup by [{describe(b['pmax'], b['s'])}]; with cap [{describe(oc[600]['pmax'], oc[600]['s'])}]")
        print(f"    min by [{describe(b['pmin'], b['s'])}]; with cap [{describe(oc[600]['pmin'], oc[600]['s'])}]")
