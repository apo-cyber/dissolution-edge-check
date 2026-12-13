"""Marketed products of two of the seven specifications: where their predicted Cmax lies, and whether they belong to
the stretched-target family (step 2 of Box 1 checked against data).

Data: dissolution curves in water of all products tested by the NIHS generic-drug quality review (formulation test
working group), disopyramide ER tablets 150 mg (7 products) and sodium valproate ER tablets A 200 mg (3), each with
the Orange Book curve of the originator drawn in the same figure. (The diltiazem ER capsule products of the 9th-meeting
review were analysed in earlier versions and are left out from version 1.0.1 on.)
Values were taken from the vector paths of the figures (data/nihs/*.json, made by data/nihs/extract.py from
https://www.pmda.go.jp/files/000146133.pdf, Figs. 46 and 70). In each figure product No.1 is the originator.
Target: the Orange Book curve of the same figure (for valproate it is the curve of Table III). PK and S_MAX: as for the
seven specifications (public_specs.py). Output: nihs_case.txt.
"""
import json, os, numpy as np
from scipy.optimize import minimize_scalar
from spec_range import ka_from_tmax, g, analyse
from public_specs import P
from public_specs_ref import ref_cdf, REF
from reference_curves import REFERENCE_CURVES as R

HERE = os.path.dirname(os.path.abspath(__file__))
SMAX_FACTOR = float(os.environ.get("PAPERF_SMAX_FACTOR", "1.5"))   # completion time S_MAX as a multiple of the last specification time (sensitivity: 1.25, 2)
H = [("diso", "disopyramide ER tab", 60.0), ("valp", "valproate ER tab A", 60.0)]   # diltiazem products left out (2026-12-13)

def run(smax_factor=None):
    SF = SMAX_FACTOR if smax_factor is None else smax_factor
    rows = []
    for key, name, tdiv in H:
        ser = json.load(open(os.path.join(HERE, "data", "nihs", f"{key}_water.json")))
        spec, th, tmax = next((sp, t, tm) for n_, sp, t, tm, _ in P if n_ == name)
        ke = np.log(2) / th; ka = ka_from_tmax(tmax, ke); smax = SF * spec[-1][0]
        s = np.linspace(0, smax, 6001); tf = np.linspace(0.01, smax + 8 / ke, 4000)
        G = g(tf[:, None] - s[None, :], ka, ke)
        cm = lambda F: (G @ np.diff(np.r_[0.0, F])).max()
        curves = [list(zip(np.array(x["t"]) / tdiv, np.array(x["y"]) / 100)) for x in ser]
        ob = curves[-1]; labels = [f"No.{i + 1}" for i in range(len(curves) - 1)]
        Fob = ref_cdf(ob, smax, s); cob = cm(Fob)
        u0 = np.log(ka / ke) / (ka - ke); Lfac = 2 * float(g(np.array([u0]), ka, ke)[0]) / cob   # Proposition 2 (screen_bound.py)
        ts = np.array([t for t, _, _ in spec]); rv = np.interp(ts, s, Fob)
        band = lambda w: [(t, max(0, v - w), min(1, v + w)) for t, v in zip(ts, rv)]
        # stretched copies of the target, slow copies completed at S_MAX (as in stretched_monotone_check.py)
        sl = np.linspace(0, 8 * smax, 16001); Frl = ref_cdf(ob, smax, sl)
        tfl = np.linspace(0.01, 8 * smax + 8 / ke, 4000); Gl = g(tfl[:, None] - sl[None, :], ka, ke)
        cml = lambda F: (Gl @ np.diff(np.r_[0.0, F])).max()
        Ff = lambda x: np.interp(x, sl, Frl, right=1.0)
        stretch = lambda x: np.where(sl >= smax, 1.0, Ff(sl / x))
        thetas = np.exp(np.linspace(np.log(.2), np.log(5), 2001))
        print(f"\n== {name}: t1/2 {th} h, IR tmax {tmax} h, S_MAX {smax:g} h, public limits "
              + ", ".join(f"{t:g} h {100 * a:.0f}-{100 * b:.0f} %" for t, a, b in spec))
        print(f"   target (Orange Book curve) at the specification times: {np.round(100 * rv, 1)} %")
        tt = np.array([t for t, _ in R[REF[name]]]); tt = tt[tt <= max(t for t, _ in ob)]
        d3 = np.max(np.abs(np.interp(tt, *zip(*R[REF[name]])) - np.interp(tt, *zip(*ob))))
        print(f"   Table III curve against this Orange Book curve: largest difference {100 * d3:.2f} points at the Table III times up to {tt[-1]:g} h")
        fam = {}
        for lab, sp in [("public", spec), ("+/-10", band(.10)), ("+/-5", band(.05))]:
            lo = np.array([a for _, a, _ in sp]); hi = np.array([b for _, _, b in sp])
            ok = [x for x in thetas if np.all(Ff(ts / x) >= lo - 1e-9) and np.all(Ff(ts / x) <= hi + 1e-9)]
            ce = [cml(stretch(x)) / cob for x in (ok[0], ok[-1])]
            cf = np.array([cml(stretch(x)) for x in ok[::max(1, len(ok) // 150)] + [ok[-1]]]) / cob
            a = analyse(sp, smax, ka, ke, n_s=(600,))[600]
            fam[lab] = (min(ce), max(ce), cf.min(), cf.max(), a["min_fine"] / cob, a["sup_fine"] / cob)
            print(f"   {lab:6s}: stretched theta {ok[0]:.3f}-{ok[-1]:.3f}, edges {ce[0]:.3f} (fast), {ce[1]:.3f} (slow), "
                  f"family {cf.min():.3f}-{cf.max():.3f} | any shape {a['min_fine'] / cob:.3f}-{a['sup_fine'] / cob:.3f}")
        tp = np.array([t for t, _ in ob])[1:]; tp = tp[tp <= smax]
        tk_ob = np.array([t for t, _ in ob]); fk_ob = np.minimum(np.maximum.accumulate([f for _, f in ob]), 1.0)
        fk_ob = fk_ob[tk_ob <= smax]; tk_ob = tk_ob[tk_ob <= smax]
        if tk_ob[-1] < smax: tk_ob, fk_ob = np.r_[tk_ob, smax], np.r_[fk_ob, 1.0]
        for lab, c in zip(labels, curves):
            F = ref_cdf(c, smax, s); r = cm(F) / cob; v = np.interp(ts, s, F)
            inside = lambda sp: all(a - 1e-9 <= x <= b + 1e-9 for x, (_, a, b) in zip(v, sp))
            # the product's own values at the sampling times (audit r27 S1: interpolating the grid curve cut the kinks)
            tk_c = np.array([t for t, _ in c]); fk_c = np.minimum(np.maximum.accumulate([f for _, f in c]), 1.0)
            yk = np.interp(tp, tk_c[tk_c <= smax], fk_c[tk_c <= smax])
            # stretched copy evaluated exactly on the piecewise-linear target (audit r26/r27 S1: the grid gave 3.2 for 3.29)
            res = lambda lt: np.max(np.abs(yk - np.interp(tp / np.exp(lt), tk_ob, fk_ob, right=1.0)))
            o = minimize_scalar(res, bounds=(np.log(.3), np.log(3)), method="bounded", options={"xatol": 1e-6})
            th_ = np.exp(o.x); cst = cml(stretch(th_)) / cob
            e_lo, e_hi = fam["public"][0], fam["public"][1]
            pos = "between the stretched edges" if e_lo - 1e-9 <= r <= e_hi + 1e-9 else ("ABOVE the fast stretched edge" if r > e_hi else "BELOW the slow stretched edge")
            Fl = np.where(sl >= smax, 1.0, ref_cdf(c, smax, sl)); sup_all = max(float(np.max(np.abs(Fl - stretch(th_)))), float(o.fun))   # whole-curve distance (screen_bound.py); never below the sampling-time distance (audit r28 S4: the grid missed a kink)
            vcopy = Ff(ts / th_); copy_in = all(a - 1e-9 <= x <= b + 1e-9 for x, (_, a, b) in zip(vcopy, spec))   # does the closest copy meet the public limits?
            rows.append((name, lab, r, o.fun, inside(spec), inside(band(.10)), inside(band(.05)), r - cst, pos, cst, Lfac, fam["public"],
                         th_, sup_all, copy_in))
            print(f"   {lab:5s}{' (originator)' if lab == 'No.1' else '             '} Cmax/target {r:.3f} | at spec times {np.round(100 * v, 1)} | "
                  f"public {'in' if inside(spec) else 'OUT'}, +/-10 {'in' if inside(band(.10)) else 'OUT'}, +/-5 {'in' if inside(band(.05)) else 'OUT'} | "
                  f"best stretched copy theta {th_:.3f}, max residual {100 * o.fun:4.1f} points, its Cmax {cst:.3f} (actual - stretched {r - cst:+.3f}) | {pos}")
    rr = np.array([x[2] for x in rows]); res_ = np.array([x[3] for x in rows])
    fit = [x for x in rows if x[3] <= 0.06]; nofit = [x for x in rows if x[3] > 0.06]
    print(f"\nSUMMARY {len(rows)} products: all in the public limits: {all(x[4] for x in rows)}; Cmax/target {rr.min():.3f}-{rr.max():.3f}")
    print(f"  in +/-10: {sum(x[5] for x in rows)}, in +/-5: {sum(x[6] for x in rows)} (originators in +/-5: {sum(x[6] for x in rows if x[1] == 'No.1')} of {len(H)})")
    print(f"  max residual of the best stretched copy: originators {', '.join(f'{100 * x[3]:.1f}' for x in rows if x[1] == 'No.1')} points; "
          f"{len(fit)} products at most 6 points ({100 * min(x[3] for x in fit):.1f}-{100 * max(x[3] for x in fit):.1f}), "
          f"Cmax minus that of the stretched copy {min(x[7] for x in fit):+.3f} to {max(x[7] for x in fit):+.3f}")
    for x in nofit:
        print(f"  not a stretched copy: {x[0]} {x[1]} max residual {100 * x[3]:.1f} points, Cmax {x[2]:.3f}, minus stretched copy {x[7]:+.3f}, {x[8]}")
    print("  outside the range of the stretched edges for the public limits: " + "; ".join(f"{x[0]} {x[1]} {x[2]:.3f} ({x[8]})" for x in rows if not x[8].startswith("between")))
    return rows

if __name__ == "__main__":
    run()
