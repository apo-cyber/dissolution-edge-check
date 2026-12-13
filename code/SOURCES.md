# Sources of the published values (Tables I and III of the AAPS J version; Table 2 of earlier versions)

Each specification, test condition and originator curve was taken from the official PDF named below; half-lives and
immediate-release (IR) t_max from the package inserts named below. Inserts are in Japanese (PMDA); the National
Institute of Health Sciences (NIHS) "Blue Book" PDFs are in Japanese. URLs were checked in November 2026. The values
used in the calculations are in `public_specs.py` (specifications, half-lives, IR t_max) and `reference_curves.py`
(originator curves as read).

| Product | Specification and test conditions (source, page) | Originator curve read from (page) | Half-life and IR t_max (package inserts) |
|---|---|---|---|
| Bezafibrate ER tablets 200 mg | Japanese Pharmacopoeia 18, English version, Official Monographs A–L, p. 549: https://www.mhlw.go.jp/content/11120000/000904440.pdf | https://www.nihs.go.jp/drug/ecqaged/bluebook/h/o_Bezafibrate_Srt_01.pdf, p. 11 | Bezatol SR tablets: https://www.pmda.go.jp/PmdaSearch/iyakuDetail/ResultDataSetPDF/230034_2183005G1234_1_14 (half-life of the ER product; no IR product, IR t_max assumed) |
| Diclofenac sodium ER capsules 37.5 mg | Japanese Pharmaceutical Codex part III, NIHS reprint, p. 9: https://www.nihs.go.jp/drug/ecqaged/bluebook/s/o_Diclofenac_Src_01.pdf | same PDF, p. 6 | Naboal SR capsules: https://www.pmda.go.jp/PmdaSearch/iyakuDetail/ResultDataSetPDF/650034_1147002N1123_2_12; Voltaren tablets: https://www.pmda.go.jp/PmdaSearch/iyakuDetail/ResultDataSetPDF/300242_1147002F1560_1_11 |
| Nifedipine ER tablets (L) 20 mg | Japanese Pharmaceutical Codex part III, NIHS reprint, pp. 13–14: https://www.nihs.go.jp/drug/ecqaged/bluebook/n/o_Nifedipine_Srt_L_01.pdf | same PDF, p. 9 | Nifedipine L tablets (Sawai): https://www.pmda.go.jp/PmdaSearch/iyakuDetail/ResultDataSetPDF/300119_2171014G1232_2_06; nifedipine capsules (Sawai): https://www.pmda.go.jp/PmdaSearch/iyakuDetail/ResultDataSetPDF/300119_2171014M1120_1_11 |
| Propranolol hydrochloride ER capsules 60 mg (reported separately) | Japanese Pharmaceutical Codex part III, NIHS reprint, p. 7: https://www.nihs.go.jp/drug/ecqaged/bluebook/h/o_Propranolol_Src_01.pdf | same PDF, p. 4 | Inderal tablets: https://www.pmda.go.jp/PmdaSearch/iyakuDetail/ResultDataSetPDF/431010_2123008F1048_4_06; Inderal LA label (FDA, 2023): https://www.accessdata.fda.gov/drugsatfda_docs/label/2023/018553s048s052lbl.pdf |
| Disopyramide ER tablets 150 mg | Japanese Pharmaceutical Codex part III, NIHS reprint, p. 10: https://www.nihs.go.jp/drug/ecqaged/bluebook/s/o_Disopyramide_Srt_01.pdf | same PDF, p. 6 | Rythmodan R tablets: https://www.pmda.go.jp/PmdaSearch/iyakuDetail/ResultDataSetPDF/450900_2129005F1129_3_01; Rythmodan capsules: https://www.pmda.go.jp/PmdaSearch/iyakuDetail/ResultDataSetPDF/450900_2129002M1060_3_02 |
| Diltiazem hydrochloride ER capsules 100 mg | Public dissolution standard of the quality re-evaluation, NIHS reprint, pp. 7, 9 (the apparatus is not stated): https://www.nihs.go.jp/drug/ecqaged/bluebook/s/o_Diltiazem_Src_01.pdf | Water curve of the Orange Book in Fig. 24 of the generic-drug quality review, 9th meeting (September 26, 2012), document 9-1: https://www.pmda.go.jp/files/000145528.pdf, p. 23; values taken from the vector paths of the PDF (given in `reference_curves.py`). It is the thicker solid line of the Blue Book figure (same reprint as the specification, p. 5); the thin solid line, used until 2026-12-12, is the pH 6.8 curve of the review (Fig. 23) | Herbesser R capsules: https://www.pmda.go.jp/PmdaSearch/iyakuDetail/ResultDataSetPDF/400315_2171006N1105_1_15; Herbesser tablets: https://www.pmda.go.jp/PmdaSearch/iyakuDetail/ResultDataSetPDF/400315_2171006F1224_1_14 |
| Sodium valproate ER tablets A 200 mg | Japanese Pharmacopoeia 18, English version, Official Monographs M–Z, p. 1729: https://www.mhlw.go.jp/content/11120000/000904449.pdf | Water curve of the Orange Book in Fig. 70 of the generic-drug quality review, 7th meeting (2011), document 7-1: https://www.pmda.go.jp/files/000146133.pdf; values taken from the vector paths of the PDF (`data/nihs/valp_water.json`). Until 2026-12-12 the curve read from https://www.nihs.go.jp/drug/ecqaged/bluebook/h/o_Valproate_Srt_01.pdf, p. 4 was used; it agrees with the review's pH 6.8 curve (max 0.9 points) and differs from its water curve by up to 3.0 points | Depakene R tablets: https://www.pmda.go.jp/PmdaSearch/iyakuDetail/ResultDataSetPDF/581120_1139004G1040_2_03; Depakene tablets: https://www.pmda.go.jp/PmdaSearch/iyakuDetail/ResultDataSetPDF/581120_1139004F1096_2_03 |
| Theophylline ER tablets (3) 200 mg | Japanese Pharmaceutical Codex part III, NIHS reprint, p. 9: https://www.nihs.go.jp/drug/ecqaged/bluebook/t/o_Theophylline_Srt_01.pdf | same PDF, p. 4 | Unicon tablets: https://www.pmda.go.jp/PmdaSearch/iyakuDetail/ResultDataSetPDF/530169_2251001G1025_1_22 (half-life of the ER product; no IR product, IR t_max assumed) |

The originator curves were read from the published figures (reading error about ±1 to ±2 percentage points) and checked by the author against the figures for all eight products.
Diltiazem and valproate: see their rows (values from the vector figures).

## Marketed products (The shape check on marketed products)

Curves in water of the products of two specifications tested by the NIHS generic-drug quality review (formulation test working group), taken
from the vector paths of the figures with `data/nihs/extract.py` (values in `data/nihs/*.json`; the last series of each
file is the Orange Book curve of the originator drawn in the same figure, product No.1 is the originator):

| Product | Products | Source (figure) |
|---|---|---|
| Disopyramide ER tablets 150 mg | 7 | Document 7-1, 7th meeting (2011), Fig. 46: https://www.pmda.go.jp/files/000146133.pdf |
| Sodium valproate ER tablets A 200 mg | 3 | same document, Fig. 70 |

The documents are listed on https://www.pmda.go.jp/safety/info-services/drugs/generics-info/0022.html (in Japanese).
The x axis of these figures is categorical (0, 15, 30, 60 min, ... equally spaced); `extract.py` maps the categories to
times and fills categories where the path has no vertex (collinear points) by linear interpolation.

The diltiazem ER capsule products of the 9th-meeting review (document 9-1, Fig. 24) were analysed up to version 1.0.0 and are left out from version 1.0.1 on; the diltiazem Orange Book curve used as a target (Table III) is unchanged and is given in `reference_curves.py`.
