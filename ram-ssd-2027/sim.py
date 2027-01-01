"""Toy model: when does a fall in memory CONTRACT prices reach the SHOP?
Shops chase the contract price. Each month they close 1/lag of the gap."""
import json, numpy as np
RUNS = 10_000; rng = np.random.default_rng(60)
def draw(*ranges): return np.stack([rng.uniform(a, b, RUNS) for a, b in ranges], 1)
def shop(contract, down, up, lag):        # quarterly % changes in, monthly shop price out
    step = np.repeat(np.log1p(contract/100)/3, 3, axis=1)
    pull = np.where(step < 0, down[:, None], up[:, None])
    target = np.cumsum(pull*step, axis=1)
    price, x = [], np.zeros(RUNS)
    for goal in target.T:
        x = x+(goal-x)/lag; price.append(x)
    return np.exp(np.stack(price, 1))
one = np.ones(RUNS)
# TEST: the last flash glut, 3Q22 to 2Q23. Five 2TB drives fell 41% (median), January to June 2023.
past = draw((-13, -8), (-25, -20), (-15, -10), (-13, -5)); REAL = -41
fall = lambda s: 100*(s[:, 11]/s[:, 5]-1)
first = fall(shop(past, one, one, one))                              # version 1: shops copy contracts
down, lag = rng.uniform(.5, 2.5, RUNS), rng.uniform(1, 8, RUNS)
second = fall(shop(past, down, one, lag)); keep = np.abs(second-REAL) < 6   # version 2: keep what fits 2023
pick = rng.choice(np.where(keep)[0], RUNS); down, lag = down[pick], lag[pick]
# FORECAST: contract changes for 2027. Q1 is TrendForce's range. Later quarters are my assumptions.
ssd = draw((-8, -3), (-16, -4), (-20, -4), (-20, -4)); ram = draw((3, 8), (0, 6), (-4, 4), (-10, 3))
out = {}
for name, c in (("ssd", ssd), ("ram", ram)):
    p = shop(c, down, rng.uniform(.5, 1, RUNS), lag); p = np.c_[one, p]
    out[name] = dict(pct=np.percentile(p, [5, 25, 50, 75, 95], axis=0).round(3).tolist(), hit=[float((p[:, 1:m+1].min(1) <= .9).mean()) for m in range(1, 13)], paths=p[:60].round(3).tolist())
    out[name+"_p"] = p
print("version 1 says", np.median(first).round(0), "| reality", REAL)
print("version 2: down x", np.percentile(down, [5,50,95]).round(2), "lag", np.percentile(lag, [5,50,95]).round(1), "kept", keep.sum())
a, b = out.pop("ssd_p"), out.pop("ram_p"); mon = lambda p: np.where((p <= .9).any(1), (p <= .9).argmax(1), 99)
out["first"] = dict(ssd=float((mon(a) < mon(b)).mean()), tie=float((mon(a) == mon(b)).mean()), med=float(np.median(mon(a))), v1=float(np.median(first)), v2=np.percentile(fall(shop(past[pick], down, one, lag)), [5,50,95]).round(1).tolist())
print(out["first"]); [print(n, np.array(out[n]["pct"])[[0,2,4]].round(2), np.round(out[n]["hit"], 2)) for n in ("ssd", "ram")]
json.dump(out, open("work/sim.json", "w"))
