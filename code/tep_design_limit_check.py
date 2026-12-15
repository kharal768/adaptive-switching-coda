"""Charts run with the simulation design limit and design intervals, without recalibration on in-control process data
(budgeted designs, lambda = 0.2, delta* = 1): plant false alarms on in-control runs 1-100 with Poisson intervals.
Needs ssats2_results.json (sim_table2.py).
Usage: python3 tep_design_limit_check.py tep_phaseI_only.json   (Section 6, RQ3)"""
import json, sys, numpy as np
from scipy.stats import chi2
from tep_charts import SPEC, Model, ilr, run
P = np.load("../data/tep/phaseI.npz")["X"].astype(float); IC = np.load("../data/tep/incontrol.npz")["X"].astype(float)
M = {cn: Model(ilr(P, sp["cols"]), sp["upd"]) for cn, sp in SPEC.items()}; Yic = {cn: ilr(IC, sp["cols"]) for cn, sp in SPEC.items()}
H = 11.91549689911874
S = [r for r in json.load(open("ssats2_results.json")) if r["lam"] == 0.2 and r["dstar"] == 1.0]
g = lambda n: [r for r in S if r["scheme"] == n][0]["design"]
LAWS = {"fixed": (1e9, 1e9, 0, 1.0), "VSI": (2.5, 2.5, 0, 1.7549)}
for n, k in (("Hysteresis, budget", "hyst"), ("Runs rule, budget", "runs"), ("VSI, budget", "VSI_b")):
    d = g(n); LAWS[k] = (d["wd"], d["wu"], d["l"], d["d_L"])
out = {}
for name, (wd, wu, l, dL) in LAWS.items():
    cnt = 0; n_ = sw = 0
    for j in range(100):
        ts = set()
        for cn, sp in SPEC.items():
            s = dict(wd=wd, wu=wu, l=l, dS=20 if name == "fixed" else sp["upd"], dL=20 if name == "fixed" else max(sp["upd"] + 1, int(round(dL * 20))))
            a, k, w = run(Yic[cn][j], M[cn], H, **s); ts |= {t // 20 for t in a}; n_ += k; sw += w
        cnt += len(ts)
    out[name] = dict(plant_FA_per_200h=cnt / 100, ci=[chi2.ppf(.025, 2 * cnt) / 200, chi2.ppf(.975, 2 * cnt + 2) / 200], switch_rate=sw / n_)
    print(name, out[name], flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1, default=float)
