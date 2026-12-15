"""Residual-scale noncentrality of the injected shifts of tep_injected_shifts.py per mode and at plant level, and a
censoring-aware summary of their delays (Kaplan-Meier median with bootstrap interval, detected fraction).
Usage: python3 tep_injected_shifts_summary.py tep_smallshift2.json tep_final3.json tep_smallshift_extra.json"""
import json, sys, numpy as np
from tep_charts import SPEC, Model, ilr
SS = json.load(open(sys.argv[1])); FM = json.load(open(sys.argv[2]))
P = np.load("../data/tep/phaseI.npz")["X"].astype(float); M = {cn: Model(ilr(P, sp["cols"]), sp["upd"]) for cn, sp in SPEC.items()}
rng = np.random.default_rng(99); U = rng.integers(0, 60, 200); DIR = {cn: rng.standard_normal((200, 3)) for cn in SPEC}
nc = {}
for cn, sp in SPEC.items():
    Lc = np.linalg.cholesky(M[cn].S); kL = max(1, round(FM["hyst_sim"]["per_chart"][cn]["dL"] / sp["upd"]))
    u = DIR[cn] / np.linalg.norm(DIR[cn], axis=1, keepdims=True); D = (Lc @ u.T).T
    f = lambda k: np.linalg.norm((M[cn].Wk(k)[1] @ (np.eye(3) - M[cn].Wk(k)[0]) @ D.T).T, axis=1)
    nc[cn] = dict(k_long=kL, short=f(1), long=f(kL))
out = {"noncentrality_per_unit_delta": {}}
for cn in SPEC:
    out["noncentrality_per_unit_delta"][cn] = {m: [float(np.mean(nc[cn][m])), float(np.min(nc[cn][m])), float(np.max(nc[cn][m]))] for m in ("short", "long")}
    out["noncentrality_per_unit_delta"][cn]["k_long"] = nc[cn]["k_long"]
pl = {m: np.sqrt(sum(nc[cn][m] ** 2 for cn in SPEC)) for m in ("short", "long")}
out["plant_per_unit_delta"] = {"iid": float(np.sqrt(3)), **{m: [float(np.mean(v)), float(np.min(v)), float(np.max(v))] for m, v in pl.items()}}
print(json.dumps(out, default=lambda o: round(float(o), 3)))
def km_median(t, cap=40.0):
    t = np.asarray(t); ev = np.isfinite(t) & (t <= cap); tt = np.where(ev, t, cap)
    times = np.unique(tt[ev]); S = 1.0; n = len(tt)
    for x in times:
        d = np.sum(ev & (tt == x)); r = np.sum(tt >= x); S *= 1 - d / r
        if S <= 0.5: return float(x)
    return float("inf")
b = np.random.default_rng(5); idx = b.integers(0, 200, (2000, 200)); out["km"] = {}
for d, sch in SS["delays"].items():
    out["km"][d] = {}
    for name, t in sch.items():
        t = np.array(t, float); med = km_median(t); bs = np.array([km_median(t[i]) for i in idx])
        out["km"][d][name] = dict(km_median=med, ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], detected=float(np.mean(np.isfinite(t) & (t <= 40))), rmst40=float(np.minimum(t, 40).mean()))
    print(d, {n: (v["km_median"], [round(x, 2) for x in v["ci"]], round(v["detected"], 3), round(v["rmst40"], 2)) for n, v in out["km"][d].items()})
json.dump(out, open(sys.argv[3], "w"), indent=1, default=float)
