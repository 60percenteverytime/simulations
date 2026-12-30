# The simulations behind 60% Every Time

Every simulation from the channel, with its complete code, its results and the guesses behind it. Run it, change the assumptions, and see if you still agree with the video.

These are small models built to explain one idea each. They are not forecasts, and the parts that are assumed are marked as assumed.

| Video | What it simulates |
|---|---|
| [Your RAM Costs Nearly 6x More. Here's Why.](#your-ram-costs-nearly-6x-more-heres-why) | 100 buyers compete for 85 memory sticks |
| [We're Re-Running the 1997 El Niño on a Hotter Planet](#were-re-running-the-1997-el-niño-on-a-hotter-planet) | The same El Niño on the planets of 1998 and 2027 |

## How to run the code

1. Install [Python 3](https://www.python.org/downloads/).
2. Click **Code** at the top of this page, then **Download ZIP**, and unzip it.
3. Open a terminal in the video's folder and type `python3` followed by the file name, for example `python3 ram-price-simulation.py`. On Windows, type `python` instead of `python3`.

The El Niño code also needs NumPy, which you install with `pip install numpy`.

---

## Your RAM Costs Nearly 6x More. Here's Why.

**The question:** 100 buyers each want one memory stick, but only 85 are for sale. How high does the price go before 15 of them give up?

**[`ram-price/ram-price-simulation.py`](ram-price/ram-price-simulation.py)**

```python
"""Toy model from "Your RAM Costs Nearly 6x More. Here's Why."

100 buyers want one memory stick each, but fewer sticks are for sale.
The price rises until enough buyers give up.

    e = how strongly buyers react to price
    e = 1.0  flexible: +1% price means about 1% fewer sticks bought
    e = 0.1  stubborn: +10% price means about 1% fewer sticks bought

Both values of e are assumptions, not measurements. Change them and see what happens.
"""

BUYERS = 100


def give_up_price(rank, e):
    """Price (1.0 = the starting price) at which buyer number `rank` walks away.

    Buyer 100 leaves first. When buyer 86 leaves, exactly 85 are left.
    """
    if rank == 1:
        return float("inf")
    return (BUYERS / (rank - 1)) ** (1 / e)


def buyers_left(price, e):
    """How many buyers are still willing to pay this price."""
    return sum(give_up_price(rank, e) > price for rank in range(1, BUYERS + 1))


def simulate(sticks, e, step=0.001):
    """Raise the price in small steps until there are no more buyers than sticks."""
    price = 1.0
    while buyers_left(price, e) > sticks:
        price += step
    return price


def formula(sticks, e):
    """The exact answer for a smooth crowd of buyers."""
    return (sticks / BUYERS) ** (-1 / e)


if __name__ == "__main__":
    print("85 sticks for 100 buyers\n")
    print(f"{'e':>5} {'simulated':>10} {'formula':>9}")
    for e in (1.0, 0.5, 0.2, 0.1):
        print(f"{e:>5} {simulate(85, e):>9.2f}x {formula(85, e):>8.2f}x")

    print("\nStubborn buyers (e = 0.1), different shortages\n")
    for sticks in (95, 90, 85, 80):
        print(f"{100 - sticks:>4}% short: {formula(sticks, 0.1):.1f}x the price")
```

**What it shows:** the shortage is the same, but the buyers decide the price.

| Buyers | Price with 15% fewer sticks |
|---|---|
| Flexible (e = 1.0) | 1.18 times the starting price |
| Stubborn (e = 0.1) | 5.08 times the starting price |

**What is assumed:** both values of `e`. Nobody measured them for this video, so they are the first thing to change. Try `e = 0.2` and the price only reaches 2.25 times the starting price.

---

## We're Re-Running the 1997 El Niño on a Hotter Planet

**The question:** if the 1997 El Niño happened again, unchanged, on the warmer planet of 2027, what would be different?

**The data:** the code reads two files, both included in [`el-nino/data`](el-nino/data).

- `global_temp_monthly.csv`: monthly global temperature. The model uses the NASA GISTEMP v4 rows, from the [Global Temperature data package](https://github.com/datasets/global-temp) by DataHub, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- `roni.csv`: the Relative Oceanic Niño Index, a measure of El Niño strength, from [NOAA](https://www.cpc.ncep.noaa.gov/data/indices/). Each row is a year followed by its 12 three-month values.

**[`el-nino/el-nino-swap-simulation.py`](el-nino/el-nino-swap-simulation.py)**

```python
"""Same El Nino, two planets. A small statistical model, not a climate model.
T(month) = smooth warming trend + b * RONI(lag months earlier) + noise
Data: NASA GISTEMP v4 monthly global anomaly (1951-1980 base); NOAA CPC RONI (three-month values).
Run: python3 el-nino-swap-simulation.py"""
import csv, os, numpy as np
H = os.path.dirname(os.path.abspath(__file__))
T = {(int(r["Year"][:4]), int(r["Year"][5:7])): float(r["Mean"]) for r in csv.DictReader(open(f"{H}/data/global_temp_monthly.csv")) if r["Source"] == "GISTEMP"}
R = {}
for r in csv.reader(open(f"{H}/data/roni.csv")):
    for m, v in enumerate(r[1:], 1):
        if v: R[int(r[0]), m] = float(v)          # season centred on month m (DJF = 1)
def shift(y, m, k): i = y*12+m-1-k; return i//12, i%12+1
keys = [k for k in sorted(T) if k[0] >= 1971 and not (1982 <= k[0] <= 1984 or 1991 <= k[0] <= 1994)]  # skip El Chichon, Pinatubo
yr = lambda k: k[0]+(k[1]-.5)/12
def basis(x, knots): return np.array([1, x-2000]+[max(0, x-c) for c in knots])
def fit(lag, knots=(2010,), ks=keys):
    ks = [k for k in ks if shift(*k, lag) in R]
    A = np.array([np.r_[basis(yr(k), knots), R[shift(*k, lag)]] for k in ks]); y = np.array([T[k] for k in ks])
    c, *_ = np.linalg.lstsq(A, y, rcond=None); e = y-A@c
    return c, e.std(), np.corrcoef(y-A[:, :-1]@c[:-1], A[:, -1])[0, 1]
if __name__ == "__main__":
    for kn in ((), (2010,), (2000, 2013)):
        L = {l: fit(l, kn) for l in range(0, 9)}; l = min(L, key=lambda q: L[q][1]); c, s, r = L[l]
        print("knots", kn, "best lag", l, "b %.3f" % c[-1], "resid %.3f" % s, "r %.2f" % r, "trend/dec now %.2f" % (10*sum(c[1:-1])))
    c, s, _ = fit(3); b = c[-1]; tr = lambda x: float(basis(x, (2010,))@c[:-1])
    print("lag 3: b=%.3f" % b, "trend 1997.9 %.2f, 2026.9 %.2f, diff %.2f" % (tr(1997.9), tr(2026.9), tr(2026.9)-tr(1997.9)))
    for Y in (1997, 1998, 2016, 2024, 2025, 2026):
        v = [T[Y, m] for m in range(1, 13) if (Y, m) in T]; print(Y, "observed mean %.2f (%d months)" % (np.mean(v), len(v)))
    # the swap: 1997-98 RONI month by month, on the 1998 trend and on the 2027 trend
    enso98 = np.mean([b*R[shift(1998, m, 3)] for m in range(1, 13)])
    t98, t27 = (np.mean([tr(Y+(m-.5)/12) for m in range(1, 13)]) for Y in (1998, 2027))
    print("El Nino boost to calendar 1998: %.2f | trend 1998 %.2f, 2027 %.2f" % (enso98, t98, t27))
    print("1998 modelled %.2f | same El Nino on 2027 planet %.2f | 2027 with no El Nino %.2f" % (t98+enso98, t27+enso98, t27))
    # held-out check: fit without 2015-2026 El Nino peaks and predict Nov 2026
    print("peak month boost %.2f" % (b*2.28))
    rng = np.random.default_rng(1); ks = [k for k in keys]; bs = []
    blocks = sorted({k[0] for k in ks})
    for _ in range(1000):
        pick = rng.choice(blocks, len(blocks)); bs.append(fit(3, ks=[k for p in pick for k in ks if k[0] == p])[0][-1])
    print("b 90%% range %.3f-%.3f" % tuple(np.percentile(bs, [5, 95])))
```

**What it shows:** almost all of the difference comes from the warmer planet, not from El Niño.

| Year in the model | Above the 1951–1980 average |
|---|---|
| 1998, with the 1997 El Niño | 0.54 °C |
| 2027, with the same El Niño | 1.34 °C |
| 2027, with no El Niño | 1.27 °C |

**What is assumed:**

- Warming speeds up in 2010.
- El Niño reaches global temperature three months later, the delay that fits the data best.
- The years around two large volcanic eruptions, 1982 to 1984 and 1991 to 1994, are left out.

This is a small statistical model, not a climate model. It knows one number for the whole planet and nothing about your town.

### Trying to break it

These are the three tests from the "Where the model fails" chapter. The code below was rewritten after the video, and it gives the same numbers.

**[`el-nino/el-nino-extra-checks.py`](el-nino/el-nino-extra-checks.py)**

```python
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
```

| Test | Result |
|---|---|
| Assume warming never sped up | Warming from 1998 to 2027 falls from 0.79 to 0.61 °C |
| Hide everything after 2014, predict 2015 | Model 0.86 °C, measured 0.90 °C |
| Hide everything after 2014, predict 2024 | Model 0.98 °C, measured 1.28 °C |
| Compare with November 2026 | Model 1.41 °C, measured 1.72 °C |

**One detail the video leaves out:** the hidden-years test uses steady warming. With warming that speeds up in 2010, as in the main model, the predictions are colder still: 0.81 °C for 2015 and 0.83 °C for 2024. Something else is adding heat, and this model can't say what.

---

Found a mistake, or a better assumption? Leave a comment under the video.
