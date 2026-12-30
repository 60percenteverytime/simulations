"""The three extra tests in the video, rebuilt from the main model. Run next to el-nino-swap-simulation.py."""
import importlib, numpy as np
m = importlib.import_module("el-nino-swap-simulation")
months = range(1, 13); when = lambda y, q: y+(q-.5)/12
def model(y, q, c, knots): return float(m.basis(when(y, q), knots)@c[:-1]+c[-1]*m.R[m.shift(y, q, 3)])
# 1. Assume the warming never sped up: no bend in the trend at 2010
for name, knots in (("sped up in 2010", (2010,)), ("steady warming", ())):
    c = m.fit(3, knots)[0]; mean = lambda y: np.mean([m.basis(when(y, q), knots)@c[:-1] for q in months])
    print(f"{name}: warming from 1998 to 2027 = {mean(2027)-mean(1998):.2f}")
# 2. Hide everything after 2014, then predict. The video shows the steady-warming row.
seen = [k for k in m.keys if k[0] <= 2014]
for name, knots in (("steady warming", ()), ("sped up in 2010", (2010,))):
    c = m.fit(3, knots, seen)[0]
    for y in (2015, 2024):
        print(f"{name}, {y}: predicted {np.mean([model(y, q, c, knots) for q in months]):.2f}, measured {np.mean([m.T[y, q] for q in months]):.2f}")
# 3. November 2026 against the full model
print(f"November 2026: model {model(2026, 11, m.fit(3)[0], (2010,)):.2f}, measured {m.T[2026, 11]:.2f}")
