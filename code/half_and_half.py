"""Methods, after Lemma 2: half the dose released at time 0 and half at tau dissolves faster at every time than the
whole dose at tau, yet its Cmax is lower. Ratio of the two Cmax for tau = 1 h and 4 h, ka = 3 /h, ke = 0.2 /h."""
import numpy as np
from spec_range import g

ka, ke = 3.0, 0.2
t = np.linspace(0, 60, 600001)
for tau in (1.0, 4.0):
    half = 0.5 * g(t, ka, ke) + 0.5 * g(t - tau, ka, ke)
    whole = g(t - tau, ka, ke)
    print(f"tau = {tau:g} h: Cmax(half at 0, half at tau) / Cmax(whole at tau) = {half.max() / whole.max():.4f}")
