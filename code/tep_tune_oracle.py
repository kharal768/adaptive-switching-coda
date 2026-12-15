"""Oracle threshold tuning with labelled fault runs 1-50 (an upper bound a plant cannot reproduce): for each admissible
setting (in-control switching at most 0.05 on every chart; h and d_L calibrated on in-control runs 1-50), the objective
is the mean (default) or, with OBJ=max, the maximum over the nine detected faults of the median plant delay, with the
onset at a random phase of the sampling grid.
Usage: python3 tep_tune_oracle.py hyst|runs <out.json>   (Table 5, oracle settings)"""
import json, sys, os, itertools, numpy as np
from tep_charts import SPEC, Model, ilr, run, ic, calibrate, ONSET, STEP_H

law, outf = sys.argv[1], sys.argv[2]
DET = [1, 2, 5, 6, 7, 8, 12, 13, 18]
P = np.load("../data/tep/phaseI.npz")["X"].astype(float); IC = np.load("../data/tep/incontrol.npz")["X"].astype(float)
F = {f: np.load(f"../data/tep/fault{f:02d}.npz")["X"].astype(float) for f in DET}
models = {cn: Model(ilr(P, sp["cols"]), sp["upd"]) for cn, sp in SPEC.items()}
Yic = {cn: ilr(IC, sp["cols"]) for cn, sp in SPEC.items()}
Yf = {cn: {f: ilr(X, sp["cols"]) for f, X in F.items()} for cn, sp in SPEC.items()}
if law == "hyst":
    grid = [dict(wd=wd, wu=wu) for wu in (6.5, 8.0, 9.5, 11.0, 12.5) for wd in (1.0, 3.0, 5.0, 7.0, 9.0, 11.0) if wd <= wu]
else:
    grid = [dict(w=w, l=l) for w in (6.5, 8.0, 9.5, 11.0, 12.5) for l in (1, 2, 3, 4)]

def configure(g):
    per = {}
    for cn, sp in SPEC.items():
        base = (dict(wd=g["wd"], wu=g["wu"], dL=24, dS=sp["upd"]) if law == "hyst"
                else dict(wd=g["w"], wu=g["w"], dL=24, dS=sp["upd"], l=g["l"]))
        h, s = calibrate(Yic[cn][:50], models[cn], base)
        r = ic(Yic[cn][:50], models[cn], h, s)
        per[cn] = dict(h=h, s=s, sw=r[2])
    return per

U = np.random.default_rng(2026).integers(0, 20, 100)  # random sampling phase at onset (paired across settings)
def delays(per, runs):
    out = {}
    for f in DET:
        d = np.full((3, len(runs)), np.inf)
        for ci, cn in enumerate(SPEC):
            for jj, j in enumerate(runs):
                p = [t for t in run(Yf[cn][f][j][U[j]:], models[cn], per[cn]["h"], **per[cn]["s"])[0] if t >= ONSET - U[j]]
                if p: d[ci, jj] = (p[0] - (ONSET - U[j])) * STEP_H
        out[f] = d.min(0)
    return out

res = {"law": law, "grid": []}
SKIP = json.loads(os.environ.get("SKIP","[]"))
best = None
for g in grid:
    per = configure(g)
    maxsw = max(v["sw"] for v in per.values())
    row = dict(g, max_sw=maxsw)
    if maxsw <= 0.05:
        dl = delays(per, range(50))
        meds = [float(np.median(dl[f])) for f in DET]; row["meds"] = meds
        row["obj"] = float(np.max(meds)) if os.environ.get("OBJ") == "max" else float(np.mean(meds))
        if best is None or row["obj"] < best[0]["obj"]: best = (row, per)
    res["grid"].append(row); print(law, row, flush=True)
row, per = best
res["selected"] = row
res["calibration"] = {cn: dict(h=v["h"], **{k: (float(x) if not isinstance(x, int) else x) for k, x in v["s"].items()}) for cn, v in per.items()}
test = delays(per, range(50, 100))
res["test_delays"] = {f"IDV{f}": [None if not np.isfinite(x) else float(x) for x in test[f]] for f in DET}
icA = [];  sw = []
for cn in SPEC:
    icA.append([run(Y, models[cn], per[cn]["h"], **per[cn]["s"])[0] for Y in Yic[cn][50:]])
    sw.append(ic(Yic[cn][50:], models[cn], per[cn]["h"], per[cn]["s"])[2])
fa = sum(len(set(a) | set(b) | set(c)) for a, b, c in zip(*icA))
res["test_plant_FA_per_200h"] = fa / (50 * IC.shape[1] * STEP_H) * 200
res["test_switch_rate_per_chart"] = sw
print("selected", row, "test FA/200h", round(res["test_plant_FA_per_200h"], 2), "sw", [round(x, 3) for x in sw], flush=True)
json.dump(res, open(outf, "w"), indent=1, default=float)
