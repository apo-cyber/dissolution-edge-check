"""Sensitivity of the public-specification results to the in vitro - in vivo time scale.

public_specs_ref.py assumes in vivo release = in vitro dissolution at the same clock (1:1). Here in vivo release time =
c x in vitro time, c in {0.5, 0.75, 1, 1.5, 2} (c < 1: release in vivo is faster than in the vessel). Every
in vitro profile is mapped to F_vivo(t) = F_vitro(t / c): the specification times, S_MAX and the reference (originator)
curve are all scaled by c. Cmax relative to the reference product = 1. PK as in public_specs.py. All assumed.
"""
import numpy as np
from spec_range import analyse, ka_from_tmax, cmax_of_cdf
from public_specs import P
from public_specs_ref import REF, ref_cdf
from reference_curves import REFERENCE_CURVES as R

CS = (0.5, 0.75, 1.0, 1.5, 2.0)

if __name__ == "__main__":
    print("Cmax relative to the reference product (= 1); in vivo time = c x in vitro time. BE limits 0.80-1.25.")
    print("Columns per c: slow edge, fast edge | in-spec min - sup")
    rows = {}
    for name, spec, th, tmax, note in P:
        ke = np.log(2) / th
        ka = ka_from_tmax(tmax, ke)
        line = []
        for c in CS:
            sp = [(c * t, lo, hi) for t, lo, hi in spec]
            smax = 1.5 * c * spec[-1][0]
            o = analyse(sp, smax, ka, ke, n_s=(600,))
            sF = np.linspace(0, smax, 4001)
            tfine = np.linspace(0.01, smax + 8 / ke, 4000)
            refpts = [(c * t, f) for t, f in R[REF[name]]]
            cref = cmax_of_cdf(ref_cdf(refpts, smax, sF), sF, ka, ke, tfine)
            b = o[600]
            vals = (o["slow_edge"] / cref, o["fast_edge"] / cref, b["min_fine"] / cref, b["sup_fine"] / cref)
            rows[(name, c)] = vals
            line.append(f"c={c:<4}: {vals[0]:.4f}, {vals[1]:.4f} | {vals[2]:.4f} - {vals[3]:.4f}")   # 4 decimals so that the table is rounded once (audit r28 S3)
        print(f"{name:24s} " + "  ||  ".join(line), flush=True)
    print("\nSummary per c: number of products (of 8) with in-spec sup > 1.25 / in-spec min < 0.80 / slow edge < 0.80 / fast edge > 1.25")
    for label, names in (("all 8", [n for n, *_ in P]), ("7 without propranolol", [n for n, *_ in P if not n.startswith("propranolol")])):
      print(f" [{label}]")
      for c in CS:
        v = np.array([rows[(n, c)] for n in names])
        print(f"  c = {c:<4}: sup > 1.25: {np.sum(v[:, 3] > 1.25)}/{len(names)} | min < 0.80: {np.sum(v[:, 2] < 0.80)} | "
              f"slow edge < 0.80: {np.sum(v[:, 0] < 0.80)} | fast edge > 1.25: {np.sum(v[:, 1] > 1.25)} | "
              f"sup range {v[:, 3].min():.2f}-{v[:, 3].max():.2f}, min range {v[:, 2].min():.2f}-{v[:, 2].max():.2f}")
