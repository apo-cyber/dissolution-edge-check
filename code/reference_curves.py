"""Dissolution curves of the reference (originator) products read by eye from the figures of the quality
re-evaluation (Japanese Orange Book) reprinted in the NIHS bluebook PDFs; diltiazem from the vector figure of the NIHS
generic-drug quality review (see its entry). Source, conditions, line identification and reading error for each curve:
SOURCES.md; the values are printed in Table III of the AAPS J version (Table 2 of earlier versions).
Time in hours, fraction dissolved 0-1. Reading error about +/-1-2 %; diltiazem and valproate taken from vector figures.
"""
REFERENCE_CURVES = {
    # 1. bezafibrate ER tablets 200 mg, pH 7.2, 50 rpm (Bezatol SR tablets 200 mg = reference product a)
    "bezafibrate_sr_200mg": [(0, 0.0), (0.25, 0.034), (0.5, 0.066), (1, 0.130), (1.5, 0.208), (2, 0.302),
                             (3, 0.469), (4, 0.640), (5, 0.757), (6, 0.842), (8, 0.914), (10, 0.956),
                             (12, 0.978), (24, 1.039)],
    # 1b. same, Bezalip tablets 200 mg (reference product b, delisted from the NHI price list). No point at 24 h
    "bezafibrate_sr_200mg_b": [(0, 0.0), (0.25, 0.045), (0.5, 0.083), (1, 0.155), (1.5, 0.229), (2, 0.311),
                               (3, 0.454), (4, 0.565), (5, 0.649), (6, 0.720), (8, 0.846), (10, 0.917),
                               (12, 0.963)],
    # 2. diclofenac Na ER capsules 37.5 mg, pH 6.8 (as labelled in the figure), 50 rpm
    "diclofenac_sr_cap_37_5mg": [(0, 0.0), (0.25, 0.259), (0.5, 0.281), (1, 0.356), (1.5, 0.577), (2, 0.698),
                                 (3, 0.822), (4, 0.870), (5, 0.889), (6, 0.903), (8, 0.918), (10, 0.929),
                                 (12, 0.937), (24, 0.969)],
    # 3. nifedipine L tablets, water + 0.3% polysorbate 80, 75 rpm
    "nifedipine_l_10mg": [(0, 0.0), (0.25, 0.255), (0.5, 0.378), (1, 0.505), (1.5, 0.570), (2, 0.630),
                          (3, 0.698), (4, 0.749), (5, 0.780), (6, 0.811), (8, 0.852), (10, 0.883),
                          (12, 0.913), (24, 0.968)],
    "nifedipine_l_20mg": [(0, 0.0), (0.25, 0.194), (0.5, 0.317), (1, 0.446), (1.5, 0.514), (2, 0.567),
                          (3, 0.619), (4, 0.680), (5, 0.720), (6, 0.750), (8, 0.793), (10, 0.821),
                          (12, 0.851), (24, 0.926)],
    # 4. propranolol hydrochloride ER capsules 60 mg, water, 50 rpm
    "propranolol_sr_cap_60mg": [(0, 0.0), (0.25, 0.019), (0.5, 0.054), (1, 0.123), (1.5, 0.190), (2, 0.245),
                                (3, 0.340), (4, 0.424), (5, 0.493), (6, 0.553), (8, 0.653), (10, 0.735),
                                (12, 0.797), (24, 0.957)],
    # 5. disopyramide phosphate ER tablets 150 mg (as disopyramide), water, 50 rpm. Up to 12 h
    "disopyramide_sr_150mg": [(0, 0.0), (0.25, 0.124), (0.5, 0.180), (1, 0.261), (1.5, 0.323), (2, 0.381),
                              (3, 0.474), (4, 0.541), (5, 0.607), (6, 0.670), (8, 0.760), (10, 0.849),
                              (12, 0.902)],
    # 6. diltiazem hydrochloride ER capsules 100 mg, water, 50 rpm. Orange Book water curve taken from the vector figure
    # of the NIHS generic-drug quality review (9th meeting, 2012, document 9-1, Fig. 24; values extracted from the PDF
    # paths, docs/reading/nihs-case-2026-12-12/). It is the THICKER solid line of the bluebook figure; until 2026-12-12
    # the thin solid line was used, which the review plots as the pH 6.8 curve (max difference 7.8 points at 8 h).
    "diltiazem_sr_cap_100mg": [(0, 0.0), (0.25, 0.139), (0.5, 0.139), (1, 0.139), (1.5, 0.147), (2, 0.160),
                               (3, 0.213), (4, 0.282), (5, 0.360), (6, 0.454), (8, 0.634), (10, 0.777),
                               (12, 0.875), (24, 1.018)],
    # 7. sodium valproate ER tablets A 200 mg (Depakene R tablets 200 mg), water, 50 rpm. Orange Book water curve taken
    # from the vector figure of the NIHS generic-drug quality review (7th meeting, 2011, document 7-1, Fig. 70; values
    # extracted from the PDF paths, code/data/nihs/valp_water.json). Until 2026-12-12 the curve read from the bluebook
    # figure was used; it agrees with the review's pH 6.8 curve (max 0.9 points) and differs from its water curve by up
    # to 3.0 points (audit 2026-12-12, docs/submission/audit-2026-12-12-checks/line_ident.txt).
    "valproate_sr_a_200mg": [(0, 0.0), (0.25, 0.0), (0.5, 0.0), (1, 0.0), (1.5, 0.003), (2, 0.028),
                             (3, 0.126), (4, 0.249), (5, 0.369), (6, 0.470), (8, 0.654), (10, 0.787),
                             (12, 0.876), (24, 1.002)],
    # 8. theophylline ER tablets (3), Unicon tablets 200, water, 100 rpm
    "theophylline_sr3_unicon_200": [(0, 0.0), (0.25, 0.038), (0.5, 0.066), (1, 0.107), (1.5, 0.143), (2, 0.175),
                                    (3, 0.225), (4, 0.275), (5, 0.318), (6, 0.359), (8, 0.436), (10, 0.505),
                                    (12, 0.569), (24, 0.825)],
}
