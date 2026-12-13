"""Fig. 1 example (hypothetical specification 1 h 20-40 %, 4 h 50-70 %, 8 h >= 80 %, ka 1 /h, ke 0.2 /h, complete by 16 h):
any-shape supremum in continuous time by the exact reduction of add_timepoint.py, relative to the fast PL edge
(through the upper limits, 100 % at 8 h). fig1_worst.txt gives grid values (1.5215 / 1.5238); the supremum is 1.5255."""
import numpy as np
from add_timepoint import sup_reduced
ka, ke, smax = 1.0, 0.2, 16.0
g = lambda x: np.where(np.asarray(x) > 0, ka * (np.exp(-ke * np.clip(x, 0, None)) - np.exp(-ka * np.clip(x, 0, None))) / (ka - ke), 0.0)
u0 = np.log(ka / ke) / (ka - ke)
sup = sup_reduced(g, u0, [1.0, 4.0, 8.0], [0.2, 0.5, 0.8], [0.4, 0.7, 1.0], smax, np.linspace(0.02, smax + 30, 4000))[0]
s = np.linspace(0, smax, 160001); dq = np.diff(np.r_[0.0, np.interp(s, [0, 1, 4, 8, smax], [0, 0.4, 0.7, 1.0, 1.0])])
cfast = max(float(g(t - s) @ dq) for t in np.linspace(0, 40, 2001))
print(f"any shape, supremum in continuous time / fast PL edge = {sup / cfast:.4f}")
