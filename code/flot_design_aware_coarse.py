"""Mode-aware designs at the coarser plant scale (short 4 h, long and fixed 16 h): long mode (k = 16 h) 0.677, short
mode (k = 4 h) 0.530 (ratio 0.78). Same search, budget, h and ARL0 as flot_design.py.
Output: plant_design_aware16.json"""
import json, numpy as np
src = open("flot_design.py").read()
src = src.replace('e[:, 0] += delta', 'e[:, 0] += delta * np.where(m[k] == 1, NS, NL)')
src = src.replace('for _ in range(30):', 'for _ in range(0):')
src = src.replace('h = (lo + hi) / 2; print("h", h, rl_iid(h, 200000, 2))', 'h = json.load(open("plant_design.json"))["h"]; NL, NS = 0.677, 0.530')
src = src.replace('"plant_design.json", "w"', '"plant_design_aware16.json", "w"')
exec(src)
