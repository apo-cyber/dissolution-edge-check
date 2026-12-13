"""Lemma check: on the segment between the two edge profiles, F_lam = lam F_fast + (1 - lam) F_slow,
Cmax is convex in lam (max of linear functions), so Cmax <= max(edges) on the segment (upper side of the edge inference
is sound on the segment). The lower side need not be: is min over lam of Cmax below min(edges)? Public specs, PK as in
public_specs.py (all assumed)."""
import numpy as np
from spec_range import ka_from_tmax, edges, cmax_of_cdf
from public_specs import P

print("product                  | Cmax slow, fast edge | min over segment (lam) | max over segment")
for name, spec, th, tmax, _ in P:
    ke = np.log(2) / th; ka = ka_from_tmax(tmax, ke)
    smax = 1.5 * spec[-1][0]
    s = np.linspace(0, smax, 4001); tfine = np.linspace(0.01, smax + 8 / ke, 4000)
    Fu, Fl = edges(spec, smax, s)
    lams = np.linspace(0, 1, 201)
    c = np.array([cmax_of_cdf(l * Fu + (1 - l) * Fl, s, ka, ke, tfine) for l in lams])
    cs, cf = c[0], c[-1]
    k = int(np.argmin(c))
    print(f"{name:24s} | {cs:.4f}, {cf:.4f}      | {c[k]:.4f} (lam {lams[k]:.2f}) ratio {c[k] / min(cs, cf):.4f} | {c.max() / max(cs, cf):.4f}")
