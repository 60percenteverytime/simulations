"""The gentler case: flash contracts fall 0 to 8% a quarter after March. Run next to sim.py."""
exec(open("sim.py").read().split("out = {}")[0])
p = shop(draw((-8, -3), *[(-8, 0)]*3), down, rng.uniform(.5, 1, RUNS), lag)[:, 11]
print("$280 drive in December 2027:", (280*np.percentile(p, [5, 50, 95])).round())
