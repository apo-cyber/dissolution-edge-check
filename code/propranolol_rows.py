"""Propranolol ER capsules 60 mg with limits of the originator's value +/- 5 points: the values of Table 4 that the
seven-product scripts leave out (2026-12-11, DT version v18; referee 24 M2). Any shape: supremum in continuous time
(f2_reduced.run, 'no f2'); lowest: Cmax of the LP solution of lower_side.run at S_MAX = 1.5 x last specification time;
all sampling times: allsampling_reduced.txt ('all w5'); stretched-target edges, Weibull and concave from band_grades.txt,
weibull_opt.txt and concave_band_check.txt; whole dose from whole_dose_bound.txt."""
from f2_reduced import run as f2run
from lower_side import run as lowrun

name = "propranolol ER cap"
_, _, _, out = f2run(name)
print(f"{name}: any shape, +/-5, highest (sup) {out[(None, 'pt', '+/-5')][0]:.4f}; f2>=65 +/-5 {out[(65, 'pt', '+/-5')][0]:.4f}; f2>=65 PL +/-5 {out[(65, 'PL', '+/-5')][0]:.4f}")
_, f, low = lowrun((name, 1.5))
fine, lp, pl, st = low["+/-5"]
print(f"{name}: any shape, +/-5, lowest (S_MAX 1.5 L) {fine:.5f} [LP {lp:.5f}], PL slow {pl:.3f}, ST slow {st:.3f}")
