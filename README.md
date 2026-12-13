# When do the edges of a dissolution specification speak for the lots in between? — code

Code for the tutorial *When Do the Edges of a Dissolution Specification Speak for the Lots in Between? A Tutorial on
Shape Premises, Worst Admitted Lots and a Check Against Profile Data* (Y. Arai, 2026, manuscript in preparation; the figures follow the style of *The AAPS Journal*).

Self-contained Python scripts (NumPy and SciPy, with the HiGHS linear-programming solver in SciPy; Matplotlib and Pillow
for the figures) produce every number, table and figure of the paper and of its Supplemental 1. For a stated dissolution
specification, shape premise and edge construction they compute the worst admitted lot (the highest or lowest predicted
Cmax over the lots that meet the limits), as in Box 1 of the paper, and the shape check of Proposition 2 (the distance of
a measured profile from the closest time-stretched copy of the target, and the bound L·ε on the difference in Cmax).

## Layout

- `code/` — the scripts, each with the `.txt` output used in the paper next to it. `code/README.md` lists every script,
  its output, where it is used in the paper (tables, figures, sections), and the run time of the longer ones.
- `code/data/nihs/` — the marketed-product dissolution curves (water) taken from the vector figures of the Japanese
  generic-drug quality review, with the extraction script.
- `figures/aapsj/` — Figs. 1–4 and the graphical abstract as prepared (PNG, 1200 dpi).

## Run

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cd code
python3 screen_bound.py          # the shape check (Proposition 2); most scripts run in seconds to minutes
```

Run each script from `code/`; outputs are written next to it (`*.txt`) or to `../figures/`. The figure scripts draw the
AAPS J versions with `PAPERF_FIG_STYLE=aapsj`. The longer runs (for example `f2_premise.py`, about 2 h on 8 cores) are
marked in `code/README.md`. Tested with Python 3.12, NumPy 2.4, SciPy 1.17, Matplotlib 3.10 and Pillow 12.

## Data

No measured data of the author's or of any company are used. The inputs are published values, transcribed:

- `code/public_specs.py`: public dissolution specifications of seven extended-release products (and propranolol) from
  the Japanese Pharmacopoeia, the Japanese Pharmaceutical Codex part III and the public dissolution standards of the
  quality re-evaluation, with half-lives and immediate-release t_max from package inserts.
- `code/reference_curves.py`: originator dissolution curves read from the figures reprinted in the Japanese quality
  information collection (Orange Book); for valproate and diltiazem, from the vector figures of the quality review.
- `code/data/nihs/*.json`: curves of 10 marketed products (disopyramide, valproate), from the Japanese
  generic-drug quality review (reports published by the PMDA).

`code/SOURCES.md` gives each source, page and figure. The source documents are not redistributed. `code/curve_overlays.py`
and `code/data/nihs/extract.py` need the source figures or PDFs, which are not included; their outputs are. Scripts kept from earlier
versions of the paper (lamotrigine, Zidan et al. 2025, and others) are listed at the end of `code/README.md` and are not
used in this version.

## Versions

- 1.0.1 (2026-12-13): the marketed-product analysis is limited to the disopyramide and valproate products (10); the
  diltiazem ER capsule products are left out. The diltiazem specification and Orange Book curve are still analysed.
- 1.0.0 (2026-12-13): first version.

## Licence and citation

MIT licence (see `LICENSE`). Please cite the paper and the Zenodo archive of this repository (`CITATION.cff`).
