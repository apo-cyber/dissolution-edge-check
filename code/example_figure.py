"""Earlier version of the paper (not in the present one).
Worked example: one hypothetical extended-release specification, the two
edge batches that the edge procedure checks, and two smooth, physically plausible in-spec batches outside the family
of the edges (a late coat rupture, and a stalled middle phase). All values are assumed; no product data.

Specification (hypothetical): 1 h 20-40 %, 4 h 50-70 %, 8 h >= 80 %. PK: first-order absorption ka = 1 /h,
elimination ke = 0.2 /h (half-life 3.5 h). In vivo input = in vitro dissolution (Level A, 1:1).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KA, KE = 1.0, 0.2
SPEC = [(1.0, 0.20, 0.40), (4.0, 0.50, 0.70), (8.0, 0.80, 1.00)]
dt = 0.01
t = np.arange(0, 36 + dt / 2, dt)


def plasma(F):
    """C(t) = sum over dissolved increments of the Bateman response (dose-normalized, V = 1)."""
    dF = np.diff(np.r_[0.0, F])
    G = KA * (np.exp(-KE * t) - np.exp(-KA * t)) / (KA - KE)
    return np.convolve(dF, G)[: t.size]


def check(F):
    return all(lo - 1e-9 <= np.interp(tj, t, F) <= hi + 1e-9 for tj, lo, hi in SPEC)


# edge batches: piecewise-linear through the upper and the lower limits (complete by 16 h)
fast = np.interp(t, [0, 1, 4, 8, 16], [0, 0.40, 0.70, 1.00, 1.00])
slow = np.interp(t, [0, 1, 4, 8, 16], [0, 0.20, 0.50, 0.80, 1.00])

# batch X (late coat rupture): about 20 % leaks out in the first hour, nothing more until the coat ruptures at 3.7 h,
# then the rest is released first-order at 3 /h
leak = 0.205 * (1 - np.exp(-4.0 * t))
burst = np.where(t > 3.7, 1 - np.exp(-3.0 * (t - 3.7)), 0.0)
batch_x = leak + (1 - leak[-1]) * burst

# batch Y (stalled middle phase): 40 % fast, then slowly to 50 % at 4 h and 80 % at 8 h, the rest by 14 h
batch_y = np.interp(t, [0, 0.4, 4, 8, 14, 16], [0, 0.38, 0.50, 0.80, 1.00, 1.00])

rows = []
for name, F in (("fast edge", fast), ("slow edge", slow), ("batch X: late rupture", batch_x), ("batch Y: stalled middle", batch_y)):
    C = plasma(F)
    rows.append((name, F, C, check(F)))

cmax_fast = rows[0][2].max()
print("Hypothetical ER spec 1 h 20-40 %, 4 h 50-70 %, 8 h >= 80 %; ka 1 /h, ke 0.2 /h")
for name, F, C, ok in rows:
    vals = ", ".join(f"{tj:.0f} h {np.interp(tj, t, F) * 100:.0f} %" for tj, _, _ in SPEC)
    print(f"  {name:24s} in spec: {ok} ({vals}) | Cmax {C.max():.3f} = {C.max() / cmax_fast:.2f} x fast edge, "
          f"tmax {t[C.argmax()]:.1f} h, AUC(0-36 h) {C.sum() * dt:.2f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
styles = {"fast edge": ("C0", "-"), "slow edge": ("C0", "--"), "batch X: late rupture": ("C3", "-"), "batch Y: stalled middle": ("C2", "-")}
for name, F, C, ok in rows:
    c, ls = styles[name]
    ax[0].plot(t, F * 100, color=c, ls=ls, lw=2, label=name)
    ax[1].plot(t, C / cmax_fast, color=c, ls=ls, lw=2, label=f"{name} (Cmax {C.max() / cmax_fast:.2f})")
for tj, lo, hi in SPEC:
    ax[0].plot([tj, tj], [lo * 100, hi * 100], color="k", lw=6, alpha=0.25, solid_capstyle="butt")
ax[0].set_xlim(0, 16); ax[0].set_ylim(0, 105)
ax[0].set_xlabel("time (h)"); ax[0].set_ylabel("dissolved (%)")
ax[0].set_title("In vitro dissolution (grey bars: specification)")
ax[0].legend(loc="lower right", fontsize=9)
ax[1].axhline(0.8, color="grey", lw=1, ls=":"); ax[1].axhline(1.25, color="grey", lw=1, ls=":")
ax[1].set_xlim(0, 24); ax[1].set_xlabel("time (h)"); ax[1].set_ylabel("plasma concentration / Cmax of fast edge")
ax[1].set_title("Predicted plasma profile (ka 1/h, ke 0.2/h)")
ax[1].legend(loc="upper right", fontsize=9)
fig.tight_layout()
fig.savefig("../figures/fig1_example.png", dpi=300)
print("saved ../figures/fig1_example.png")
