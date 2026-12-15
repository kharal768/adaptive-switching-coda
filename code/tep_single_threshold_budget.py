"""Single-threshold law within the switching budget on the process: smallest w (0.25 grid from 8.0) whose in-control
switching rate is at most 0.05 on every chart, with h and d_L calibrated on in-control runs 1-50 and switching measured
on runs 1-50 and 51-100.
Usage: python3 tep_single_threshold_budget.py tep_vsib_retune.json   (Section 5, w = 8.5)"""
import json, sys, numpy as np
from tep_charts import SPEC, Model, ilr, ic, calibrate
P = np.load("../data/tep/phaseI.npz")["X"].astype(float); IC = np.load("../data/tep/incontrol.npz")["X"].astype(float)
M = {cn: Model(ilr(P, sp["cols"]), sp["upd"]) for cn, sp in SPEC.items()}; Yic = {cn: ilr(IC, sp["cols"]) for cn, sp in SPEC.items()}
out = {}
for w in np.arange(8.0, 10.01, 0.25):
    r = {}
    for cn, sp in SPEC.items():
        h, s = calibrate(Yic[cn][:50], M[cn], dict(wd=w, wu=w, l=1, dL=24, dS=sp["upd"]))
        r[cn] = dict(h=h, dL=s["dL"], sw_cal=ic(Yic[cn][:50], M[cn], h, s)[2], sw_held=ic(Yic[cn][50:], M[cn], h, s)[2])
    out[f"{w:.2f}"] = r; ok = all(v["sw_cal"] <= 0.05 for v in r.values())
    print(f"w={w:.2f}", {c: (round(v["sw_cal"], 3), round(v["sw_held"], 3)) for c, v in r.items()}, "within budget" if ok else "", flush=True)
    if ok and all(v["sw_held"] <= 0.05 for v in r.values()): out["selected"] = float(w); break
json.dump(out, open(sys.argv[1], "w"), indent=1, default=float)
