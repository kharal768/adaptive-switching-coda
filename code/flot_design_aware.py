"""Mode-aware designs for the flotation plant at 1 h / 4 h: per-sample noncentrality at delta = 1 from the Phase I
VAR(1), long mode (k = 4 h) 0.530, short mode (k = 1 h) 0.290. Same search, budget, h and ARL0 as flot_design.py.
Output: plant_design_aware.json"""
import json, numpy as np
src = open("flot_design.py").read()
src = src.replace('e[:, 0] += delta', 'e[:, 0] += delta * np.where(m[k] == 1, NS, NL)')
src = src.replace('lo, hi = 4.0, 12.0\nfor _ in range(30):', 'lo, hi = 4.0, 12.0\nfor _ in range(0):')
src = src.replace('h = (lo + hi) / 2; print("h", h, rl_iid(h, 200000, 2))', 'h = json.load(open("plant_design.json"))["h"]; NL, NS = 0.530, 0.290')
src = src.replace('"plant_design.json", "w"', '"plant_design_aware.json", "w"')
exec(src)
