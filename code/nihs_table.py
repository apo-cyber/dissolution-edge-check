"""Product-level table of the 14 marketed products (Table VI) and the sensitivity of the shape check to the completion
time S_MAX (1.25, 1.5 and 2 times the last specification time). Uses nihs_case.run. Output: nihs_table.txt.
Columns at S_MAX = 1.5 x: predicted Cmax / target, theta of the closest stretched copy, eps at the sampling times and on
the whole (linearly interpolated, completed) curves, Cmax of the copy, the difference, the bound L*eps for both eps,
whether the copy meets the public limits; then the difference and the position against the stretched-target edges of
the public limits at S_MAX = 1.25 and 2 x.
"""
import contextlib, io, numpy as np
from nihs_case import run

res = {}
for f in (1.25, 1.5, 2.0):
    with contextlib.redirect_stdout(io.StringIO()):
        res[f] = run(f)
short = {"disopyramide ER tab": "Disopyramide", "valproate ER tab A": "Valproate", "diltiazem ER cap": "Diltiazem"}
pos = lambda x: {"b": "in", "A": "above", "B": "below"}[x[8][0]]
print("Product   No.  Cmax   theta  eps_samp eps_curve  copyCmax  diff    L*eps_samp L*eps_curve copy_in | diff(1.25) pos(1.25) | diff(2) pos(2) | pos(1.5)")
rat = []
for i, x in enumerate(res[1.5]):
    a, b = res[1.25][i], res[2.0][i]
    L = x[10]; rat.append(abs(x[7]) / (L * x[3]))
    print(f"{short[x[0]]:13s}{x[1][3:]:>3s}  {x[2]:.3f}  {x[12]:.3f}  {100 * x[3]:5.1f}   {100 * x[13]:5.1f}     {x[9]:.3f}  {x[7]:+.3f}  {L * x[3]:.3f}      {L * x[13]:.3f}       "
          f"{'yes' if x[14] else 'no '}    | {a[7]:+.3f}  {pos(a):5s}    | {b[7]:+.3f} {pos(b):5s}  | {pos(x)}")
for f in (1.25, 1.5, 2.0):
    r = res[f]; fit = [x for x in r if x[3] <= 0.06]
    e = {}
    for x in r: e.setdefault(x[0], x[11][:2])
    print(f"S_MAX {f} x: edges (slow, fast) " + "; ".join(f"{short[k]} {v[0]:.3f}-{v[1]:.3f}" for k, v in e.items())
          + f" | {len(fit)} within 6 points: diff {min(x[7] for x in fit):+.3f} to {max(x[7] for x in fit):+.3f}, "
          f"between the edges {sum(pos(x) == 'in' for x in fit)}; the others: " + ", ".join(f"{short[x[0]]} {x[1]} {x[7]:+.3f} {pos(x)}" for x in r if x[3] > 0.06))
print(f"ratio |diff| / (L * eps at the sampling times), S_MAX 1.5 x: median {np.median(rat):.2f}, largest {max(rat):.2f}")
