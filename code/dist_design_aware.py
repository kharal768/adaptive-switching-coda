"""Mode-aware design for the distillation stream with the noncentralities of bd_model.json (long mode 4 min, short
mode 1 min); same search, budget, d_S and h as flot_design.py. Output: bd_design_aware.json"""
import json, numpy as np
M = json.load(open("bd_model.json"))
src = open("flot_design.py").read()
src = src.replace('e[:, 0] += delta', 'e[:, 0] += delta * np.where(m[k] == 1, NS, NL)')
src = src.replace('lo, hi = 4.0, 12.0\nfor _ in range(30):', 'lo, hi = 4.0, 12.0\nfor _ in range(0):')
src = src.replace('h = (lo + hi) / 2; print("h", h, rl_iid(h, 200000, 2))', f'h = json.load(open("plant_design.json"))["h"]; NL, NS = {M["NL"]!r}, {M["NS"]!r}')
src = src.replace('"plant_design.json", "w"', '"bd_design_aware.json", "w"')
assert src.count("NL, NS =") == 1 and "bd_design_aware.json" in src
exec(src)
