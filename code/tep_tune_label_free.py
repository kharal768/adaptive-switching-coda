"""Label-free threshold tuning (no fault data): objective = median plant delay for synthetic step shifts of
noncentrality 1 (Phase I whitened units, random direction) added to in-control runs 1-50 at a random phase; h and d_L
calibrated on in-control runs 1-50; settings with in-control switching above 0.05 on any chart discarded.
Usage: python3 tep_tune_label_free.py hyst|runs <out.json>   (tune_lf_hyst.json, tune_lf_runs.json; Section 5)"""
import json, sys, os, itertools, numpy as np
from tep_charts import SPEC, Model, ilr, run, ic, calibrate, ONSET, STEP_H

law, outf = sys.argv[1], sys.argv[2]
DET = [1, 2, 5, 6, 7, 8, 12, 13, 18]
P = np.load("../data/tep/phaseI.npz")["X"].astype(float); IC = np.load("../data/tep/incontrol.npz")["X"].astype(float)
models = {cn: Model(ilr(P, sp["cols"]), sp["upd"]) for cn, sp in SPEC.items()}
Yic = {cn: ilr(IC, sp["cols"]) for cn, sp in SPEC.items()}
if law == "hyst":
    grid = [dict(wd=wd, wu=wu) for wu in (5.0, 6.5, 8.0, 9.5, 11.0) for wd in (0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 9.0) if wd <= wu]
else:
    grid = [dict(w=w, l=l) for w in (5.0, 6.5, 8.0, 9.5, 11.0) for l in (1, 2, 3, 4, 6, 8)]

def configure(g):
    per = {}
    for cn, sp in SPEC.items():
        base = (dict(wd=g["wd"], wu=g["wu"], dL=24, dS=sp["upd"]) if law == "hyst"
                else dict(wd=g["w"], wu=g["w"], dL=24, dS=sp["upd"], l=g["l"]))
        h, s = calibrate(Yic[cn][:50], models[cn], base)
        r = ic(Yic[cn][:50], models[cn], h, s)
        per[cn] = dict(h=h, s=s, sw=r[2])
    return per

U = np.random.default_rng(2026).integers(0, 60, 100)  # random sampling phase at onset, uniform over 0-3 h (paired across settings)
def delays(per, runs):
    """Label-free objective: synthetic step shifts of noncentrality DELTA (whitened Phase I units) in a random
    direction per run and chart, added from step 160 to the first 48 h of in-control runs, onset at a random phase."""
    rng = np.random.default_rng(7); out = {"synthetic": np.full((3, len(runs)), np.inf)}
    for jj, j in enumerate(runs):
        for ci, cn in enumerate(SPEC):
            Lc = np.linalg.cholesky(models[cn].S); u = rng.standard_normal(3); u /= np.linalg.norm(u)
            Y = Yic[cn][j][:960].copy(); Y[ONSET:] += DELTA * (Lc @ u)
            p = [t for t in run(Y[U[j]:], models[cn], per[cn]["h"], **per[cn]["s"])[0] if t >= ONSET - U[j]]
            if p: out["synthetic"][ci, jj] = (p[0] - (ONSET - U[j])) * STEP_H
    out["synthetic"] = out["synthetic"].min(0)
    return out
DELTA = float(os.environ.get("DELTA", "1.0"))
res = {"law": law, "grid": []}
SKIP = json.loads(os.environ.get("SKIP","[]"))
best = None
for g in grid:
    per = configure(g)
    maxsw = max(v["sw"] for v in per.values())
    row = dict(g, max_sw=maxsw)
    if maxsw <= 0.05:
        dl = delays(per, range(50))
        meds = [float(np.median(dl["synthetic"]))]; row["meds"] = meds
        row["obj"] = float(np.max(meds)) if os.environ.get("OBJ") == "max" else float(np.mean(meds))
        if best is None or row["obj"] < best[0]["obj"]: best = (row, per)
    res["grid"].append(row); print(law, row, flush=True)
row, per = best
res["selected"] = row
res["calibration"] = {cn: dict(h=v["h"], **{k: (float(x) if not isinstance(x, int) else x) for k, x in v["s"].items()}) for cn, v in per.items()}
print("selected", row, flush=True)
json.dump(res, open(outf, "w"), indent=1, default=float)
