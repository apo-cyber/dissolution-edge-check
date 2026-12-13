# Scripts and outputs

Python 3.12, NumPy, SciPy (HiGHS for the linear programs), Matplotlib; the outputs were reproduced with Python 3.12.8, NumPy 2.4.4, SciPy 1.17.1 and Matplotlib 3.10.9. Run each script from this folder; outputs are
written next to it (`*.txt`) or to `../figures/`. All pharmacokinetic and in vitro–in vivo assumptions are stated in
the docstrings and in the paper. Times of the longer runs on 8 cores are given in brackets.

## Inputs (published values, transcribed)

| file | content |
|---|---|
| `public_specs.py` | the eight public three-point specifications, half-lives and IR t_max (Table I of the paper; sources in `SOURCES.md`) |
| `reference_curves.py` | originator dissolution curves read from the published figures (Table III; sources in `SOURCES.md`) |
| `public_specs_ref.py` | mapping of products to originator curves; extension of a curve to 100 % at S_max |

## Library

| file | content |
|---|---|
| `spec_range.py` | Bateman function, LP supremum/infimum of Cmax over a specification, piecewise-linear edges |
| `shape_grades.py` | LP with shape constraints (concave), stretched-target search |
| `weibull_edges.py` | Weibull-with-lag profile (`weib`) |
| `concave_band_check.py` | concave LP without a burst (`sup_noburst`) |

## Results used in the paper

Table numbers are those of the AAPS J version (Table IV: ranges over the seven products; Table V: values by product with ±5 points; Table VI: marketed products). Output headers written for earlier versions may give other numbers ("Table 3", "Table 4", "Online Resource").

| output | script | used for |
|---|---|---|
| `f2_reduced.txt` | `f2_reduced.py` (about 10 s) | any shape ("no f2") and the similarity premise in continuous time (Proposition 1, with a cutting-plane certificate), and with release spread evenly between sampling times ("PL"): Tables IV and V |
| `allsampling_reduced.txt` | `allsampling_reduced.py` (about 10 s) | any shape in continuous time with limits at all sampling times (Tables IV and V), zero width (Results), and with the public limits ("public") |
| `band_grades.txt` | `band_grades.py` (several min) | stretched-target edges and Weibull, public / ±10 / ±5 (Tables IV and V) |
| `concave_band_check.txt` | `concave_band_check.py` | concave, ±10 / ±5 (Tables IV and V) |
| `edges_and_concave_public.txt` | `edges_and_concave_public.py` | PL edges for ±10 / ±5, concave with the public limits |
| `public_specs_ref.txt` | `public_specs_ref.py` | PL edges with the public limits; any shape on a 600-point grid (the suprema are in `f2_reduced.txt` and `allsampling_reduced.txt`) |
| `stretched_monotone_check.txt` | `stretched_monotone_check.py` (about 30 s) | stretched-target family with slow copies completed at S_max: Cmax along theta, lowest member against the slow edge, edge ratios to 6 decimals (Results) |
| `add_timepoint.txt` | `add_timepoint.py` (about 5 min, 7 processes) | one added time point (0.5 h grid), ±5 (Results) |
| `add_timepoint_pairs.txt` | `add_timepoint_pairs.py` (about 15 min, 7 processes) | two added time points chosen together (all pairs on the 0.5 h grid) (Results) |
| `lower_side.txt` | `lower_side.py` (several min) | lower side: lowest admitted Cmax, slow edges, by S_max (Results, Table V) |
| `restricted_sensitivity.txt` | `restricted_sensitivity.py` (several min) | sensitivity of the restricted premises (Discussion) |
| `public_specs_timescale.txt`, `tmax_sensitivity.txt` | same names | sensitivity, any shape, public limits (Results) |
| `reading_error.txt` | `reading_error.py` (several min) | reading error of the originator curves: ±2 points shift / tilt (Results) |
| `logic_zero_width_cap.txt` | `logic_zero_width_cap.py` | zero width, lower values |
| `weibull_family.txt` | `weibull_family.py` | Weibull fits to the originator curves (Discussion) |
| `steady_state.txt` | `steady_state.py` (about 10 min) | steady state under repeated dosing, theophylline ±5 (Discussion) |
| `edges_smax_sensitivity.txt` | `edges_smax_sensitivity.py` | edge ratios and 20 % counts vs S_max |
| `logic_theorems_check.txt` | `logic_theorems_check.py` | 40 random specifications (Theorem 1 check) |
| `grid_check_ref.txt` | `grid_check_ref.py` | grid convergence (300 vs 600 release times) |
| `f2_premise.txt` | `f2_premise.py` (about 2 h, 7 processes) | similarity premise by cutting planes on 600 release times: lowest values; highest values as a check |
| `whole_dose_bound.txt` | `whole_dose_bound.py` | Cmax of the whole dose released at once, the bound no profile exceeds (Results, Table V) |
| `propranolol_rows.txt` | `propranolol_rows.py` | propranolol, ±5: any shape (highest and lowest), similarity (Supplemental 1, Table S1; the other propranolol values are in the outputs above) |
| `nihs_case.txt` | `nihs_case.py` | marketed products of three specifications (curves in `data/nihs/`): Cmax, closest stretched copy, position against the stretched-target edges (The shape check on marketed products; Fig. 4) |
| `screen_bound.txt` | `screen_bound.py` | the shape check (Proposition 2): L = 2 g(u0)/Cmax of the target for the eight products (Table I) and, for the 14 marketed products, the distance eps, the bound L*eps and the actual difference from the closest stretched copy; numerical check of the bound |
| `half_and_half.txt` | `half_and_half.py` | half the dose at 0 and half at tau against the whole dose at tau (Methods) |
| `<product>.png` (not distributed) | `curve_overlays.py` (needs the NIHS PDF images) | overlays of the curves used on the source figures, for the author's check |
| `nihs_table.txt` | `nihs_table.py` (a few minutes) | Table VI: the 10 marketed products with theta, eps at the sampling times and over the whole curves, the bound L*eps, and the difference from the copy with S_max at 1.25, 1.5 and 2 times; positions against the stretched-target edges |
| `nihs_case_smax125.txt`, `nihs_case_smax2.txt` | `PAPERF_SMAX_FACTOR=1.25 python3 nihs_case.py`, `PAPERF_SMAX_FACTOR=2 python3 nihs_case.py` | the marketed products with S_max at 1.25 and 2 times the last specification time (The shape check on marketed products) |
| `derived_numbers.txt` | `derived_numbers.py` | numbers derived from other outputs: median ratio for the nine close products (0.25), the originators' distance from their own Orange Book curve (8.6, 4.3 points), the share of the excess removed by the best added time point (30 to 46 %) (The shape check on marketed products; Using the results) |
| `../figures/aapsj/Fig1.png` | `PAPERF_FIG_STYLE=aapsj python3 fig_concept.py` | Fig. 1: the shape check for one product, and half and half against the whole dose |
| `../figures/aapsj/Fig2.png` | `PAPERF_FIG_STYLE=aapsj python3 fig2_premises.py` | Fig. 2: the worked example (theophylline, ±5 points), worst lot under each premise (the Weibull optimum is refined from the rounded parameters of `band_grades.txt`) |
| `../figures/aapsj/Fig3.png`, `fig3_zero_width.txt` | `PAPERF_FIG_STYLE=aapsj python3 fig3_zero_width.py` | Fig. 3: zero width at the specification and at all sampling times |
| `../figures/aapsj/Fig4.png` | `PAPERF_FIG_STYLE=aapsj python3 fig_marketed.py` (a few minutes) | Fig. 4: the 10 marketed products |
| `../figures/aapsj/GraphicalAbstract.png` | `graphical_abstract_aapsj.py` | graphical abstract (schematic, no results) |
| `../docs/submission/figures-aapsj/*.tif` | `export_figures_aapsj.py` | the figures as TIFF for upload |

With `PAPERF_FIG_STYLE=dt` the same scripts write the Dissolution Technologies layout of 2026-12-11/12 to `../figures/dt/`
(Fig1 = marketed products, Fig2 = premises, ZeroWidth); without the variable, the earlier side-by-side layouts to `../figures/`.

## Earlier version of the paper (not used in the present one)

A longer version also analysed a published IVIVC-based specification for lamotrigine ER tablets with a convolution
surrogate, a hypothetical worked example, and a rate-cap premise. The scripts and outputs are kept:
`zidan_digitize.py`, `zidan_overlay.py`, `zidan_case.py`, `zidan_case_extra.py`, `zidan_case_fit.py`,
`zidan_absorption.py`, `zidan_calibrate.py`, `f2_lamotrigine.py`, `fig4_lamotrigine.py` (lamotrigine);
`example_figure.py`, `fig1_worst.py`, `fig1_sup_exact.py` (hypothetical example); `rate_cap.py` (rate cap);
`virtual_be.py`, `graphical_abstract.py`.

Other scripts in this folder are earlier explorations kept for the record.

`export.sh` writes the public copy (`../../dist/paper-F-code`: this folder as `code/`, the files in `public/` at the top, `../figures/aapsj/*.png` as `figures/aapsj/`). It refuses to overwrite a git checkout.
