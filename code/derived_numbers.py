"""Numbers of the AAPS J version that are derived from other outputs or from the marketed-product curves
(audit r29 S6): the median ratio for the eleven close products, the measured originators' distance from their own
Orange Book curve (theta = 1, at the sampling times up to S_MAX), and the share of the excess over the target that
the best added time point removes (any shape, +/-5 points). Reads nihs_table.txt and add_timepoint.txt and
data/nihs/*.json. Output: derived_numbers.txt."""
import json, re, statistics as st, numpy as np
from nihs_case import H, SMAX_FACTOR
from public_specs import P

rows = [l.split() for l in open("nihs_table.txt") if re.match(r"^(Disopyramide|Valproate|Diltiazem)\s+\d", l)]
close = [(r[0], r[1], abs(float(r[7])) / float(r[8])) for r in rows if float(r[4]) < 6]
close_c = [abs(float(r[7])) / float(r[9]) for r in rows if float(r[4]) < 6]
print(f"ratio |diff| / (L * eps at the sampling times), S_MAX 1.5 x: eleven close products (eps < 6 points): n = {len(close)}, "
      f"median {st.median(x[2] for x in close):.3f}, largest {max(x[2] for x in close):.3f}; all 14: median "
      f"{st.median(abs(float(r[7])) / float(r[8]) for r in rows):.3f}")
print(f"ratio |diff| / (L * eps over the whole curves), eleven close products: median {st.median(close_c):.3f}, largest {max(close_c):.3f}")

print("measured originator (product 1) against its own Orange Book curve (theta = 1), at the review's sampling times up to S_MAX:")
for key, name, tdiv in H:
    ser = json.load(open(f"data/nihs/{key}_water.json"))
    spec = next(sp for n_, sp, *_ in P if n_ == name); smax = SMAX_FACTOR * spec[-1][0]
    curves = [list(zip(np.array(x["t"]) / tdiv, np.array(x["y"]) / 100)) for x in ser]
    ob, c = curves[-1], curves[0]
    pts = lambda cv: (np.array([t for t, _ in cv]), np.minimum(np.maximum.accumulate([f for _, f in cv]), 1.0))
    to, fo = pts(ob); tc, fc = pts(c)
    tp = to[1:][to[1:] <= smax]
    d = np.interp(tp, tc, fc) - np.interp(tp, to, fo); i = int(np.argmax(np.abs(d)))
    print(f"  {name:22s} largest |difference| {100 * abs(d[i]):.2f} points at {tp[i]:g} h "
          f"(product {100 * np.interp(tp[i], tc, fc):.1f} %, target {100 * np.interp(tp[i], to, fo):.1f} %)")

print("best added time point, any shape, +/-5 points: share of the excess over the target (1) removed")
sh = []
for l in open("add_timepoint.txt"):
    m = re.match(r"\s+(\S.*?)\s+\| none ([0-9.]+) .*best one: \S+ h -> ([0-9.]+)", l)
    if m:
        a, b = float(m.group(2)), float(m.group(3)); sh.append((a - b) / (a - 1))
        print(f"  {m.group(1):24s} {a:.3f} -> {b:.3f}: {100 * (a - b) / (a - 1):.1f} % of the excess over 1 removed; above 1.25 after: {b > 1.25}")
print(f"  range {100 * min(sh):.1f} to {100 * max(sh):.1f} %")
