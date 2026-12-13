# Is Cmax monotone in the dissolution profile (pointwise order) for a 1-compartment oral g?
import numpy as np
t = np.arange(0, 48*60, 0.5)  # min
def g(u, ka, ke):  # unit response (dissolved -> plasma), Bateman, scaled
    u = np.clip(u, 0, None)
    return np.where(u > 0, (np.exp(-ke*u) - np.exp(-ka*u)), 0.0)
def cmax(df_times, df_w, ka, ke):
    C = sum(w*g(t - s, ka, ke) for s, w in zip(df_times, df_w))
    return C.max()
for ka_h, ke_h in [(1.0, 0.1), (3.0, 0.2), (10.0, 0.7), (30, 3)]:
    ka, ke = ka_h/60, ke_h/60
    for gap in (10, 60, 240):
        c2 = cmax([gap], [1.0], ka, ke)            # all dissolves at time gap
        c1 = cmax([0, gap], [0.5, 0.5], ka, ke)    # half at 0, half at gap (faster pointwise)
        print(f"ka {ka_h:5.1f}/h ke {ke_h:4.1f}/h gap {gap:4d} min: Cmax(faster)/Cmax(slower) = {c1/c2:.3f}")
