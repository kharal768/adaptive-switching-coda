"""Tennessee Eastman charts with h and d_L calibrated on all 100 in-control runs (one false alarm per 600 h per chart
in sample, mean interval 1 h); delays on fault runs 51-100. Input of tep_diagnostics.py.
Usage: python3 tep_matched_calibration.py tep_famatch.json"""
import json, sys, numpy as np
import os
import tep_charts
from tep_charts import Model, ilr, run, ic, calibrate, ONSET, STEP_H
SPEC = tep_charts.SPEC
if os.environ.get("ALT"):  # alternative four-part amalgamations (columns are XMEAS-21)
    SPEC = {"feed": dict(cols=[[2, 3], [4], [5, 6], [7]], upd=2),       # {A+B, C, D+E, F}
            "purge": dict(cols=[[8], [9, 10], [11, 12, 13], [14, 15]], upd=2),  # {A, B+C, D+E+F, G+H}
            "product": dict(cols=[[17], [16, 18], [19], [20]], upd=5)}  # {E, D+F, G, H}
DET = [1, 2, 5, 6, 7, 8, 12, 13, 18]; RUNS = range(50, 100)
P = np.load("../data/tep/phaseI.npz")["X"].astype(float); IC = np.load("../data/tep/incontrol.npz")["X"].astype(float)
F = {f: np.load(f"../data/tep/fault{f:02d}.npz")["X"].astype(float) for f in DET}
M = {cn: Model(ilr(P, sp["cols"]), sp["upd"]) for cn, sp in SPEC.items()}
Yic = {cn: ilr(IC, sp["cols"]) for cn, sp in SPEC.items()}
Yf = {cn: {f: ilr(X, sp["cols"]) for f, X in F.items()} for cn, sp in SPEC.items()}
SCH = {"fixed": dict(wd=1e9, wu=1e9, l=0, fixed=True), "VSI": dict(wd=2.5, wu=2.5, l=0),
       "hyst_sim": dict(wd=2.0, wu=7.5, l=0), "runs_sim": dict(wd=7.5, wu=7.5, l=4),
       "hyst_tuned": dict(wd=7.0, wu=9.5, l=0), "runs_tuned": dict(wd=9.5, wu=9.5, l=2)}
out = {}
for name, g in SCH.items():
    per = {}; dl = {f: np.full((3, len(RUNS)), np.inf) for f in DET}; fa = 0
    for ci, (cn, sp) in enumerate(SPEC.items()):
        s = dict(wd=g["wd"], wu=g["wu"], dL=20 if g.get("fixed") else 24, dS=20 if g.get("fixed") else sp["upd"], l=g["l"])
        h, s = calibrate(Yic[cn], M[cn], s); r = ic(Yic[cn], M[cn], h, s)
        per[cn] = dict(h=h, dL=s["dL"], FA_per_600h=r[0] * 600, mean_int=r[1], sw=r[2])
        for f in DET:
            for jj, j in enumerate(RUNS):
                p = [t for t in run(Yf[cn][f][j], M[cn], h, **s)[0] if t >= ONSET]
                if p: dl[f][ci, jj] = (p[0] - ONSET) * STEP_H
    # plant false alarms: union of chart alarms on in-control runs
    tot = 0
    for j in range(100):
        ts = set()
        for cn, sp in SPEC.items():
            s = dict(wd=g["wd"], wu=g["wu"], dL=per[cn]["dL"], dS=20 if g.get("fixed") else sp["upd"], l=g["l"])
            ts |= {t // 20 for t in run(Yic[cn][j], M[cn], per[cn]["h"], **s)[0]}
        tot += len(ts)
    out[name] = dict(per_chart=per, plant_FA_per_200h=tot / 100.0,
                     delays={f: dl[f].min(0).tolist() for f in DET})
    print(name, {k: round(v["h"], 2) for k, v in per.items()}, "plantFA/200h", out[name]["plant_FA_per_200h"],
          "mean med", np.mean([np.median(out[name]["delays"][f]) for f in DET]), flush=True)
rng = np.random.default_rng(5); B = 5000; idx = rng.integers(0, len(RUNS), (B, len(RUNS)))
def cmp(a, b):
    res = {}
    for f in DET:
        x = np.array(out[a]["delays"][f]); y = np.array(out[b]["delays"][f])
        bd = np.median(x[idx], 1) - np.median(y[idx], 1); d0 = np.median(x) - np.median(y)
        lo, hi = np.percentile(bd, [100 * 0.025 / 9, 100 - 100 * 0.025 / 9])
        lo95, hi95 = np.percentile(bd, [2.5, 97.5])
        res[f] = dict(diff=float(d0), ci_bonf=[float(lo), float(hi)], ci95=[float(lo95), float(hi95)])
    return res
out["compare"] = {k: cmp(*k.split("|")) for k in ["hyst_sim|runs_sim", "hyst_tuned|runs_tuned", "hyst_sim|VSI", "hyst_sim|fixed"]}
for k, v in out["compare"].items():
    cnt = lambda key: (sum(r[key][0] > 0 for r in v.values()), sum(r[key][1] < 0 for r in v.values()))
    print(k, "slower/faster 95%", cnt("ci95"), "Bonferroni", cnt("ci_bonf"))
json.dump(out, open(sys.argv[1], "w"), indent=1)
