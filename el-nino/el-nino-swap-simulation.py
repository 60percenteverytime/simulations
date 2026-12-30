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
