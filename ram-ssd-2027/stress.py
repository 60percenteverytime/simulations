import io, contextlib
src = open("sim.py").read().split("out = {}")[0]; exec(src)
import numpy as np
for start in (2, 1):
  for q in (-5,-10,-15,-20,-25,-30):
    c = draw((3,8),*[((q-2,q+2) if i>=start-1 else (0,6)) for i in range(3)]) if start==1 else draw((3,8),(0,6),*[(q-2,q+2)]*2)
    p = shop(c, down, rng.uniform(.5,1,RUNS), lag); print("falls from Q%d"%(start+1), q, "median Dec", np.median(p[:,11]).round(2), "P(-10% in 2027)", (p.min(1)<=.9).mean().round(2))
# saved for the video: what it takes for RAM to fall within 2027
import json
c = draw((3,8),(0,6),(-12,-8),(-12,-8)); p = np.c_[one, shop(c, down, rng.uniform(.5,1,RUNS), lag)]
json.dump(dict(pct=np.percentile(p,[5,25,50,75,95],axis=0).round(3).tolist(), hit=float((p.min(1)<=.9).mean())), open("work/stress.json","w")); print("video case", np.percentile(p,50,axis=0).round(2), (p.min(1)<=.9).mean())
