"""Sustained step shifts added to held-out process data (Table 6): in-control runs 51-100 cut into 200 segments of 48 h;
from 8 h a shift of noncentrality delta in {0.5, 1, 2} (Phase I whitened units, random direction per segment and
chart) is added to the balances of all three analysers; monitoring starts at a random 0-3 h offset; calibrations
from tep_evaluate.py; delays capped at 40 h; paired sign-flip permutation tests with Holm adjustment.
Usage: python3 tep_injected_shifts.py tep_final3.json tep_smallshift2.json"""
import json, sys, numpy as np
from tep_charts import SPEC, Model, ilr, run, ONSET, STEP_H
FM = json.load(open(sys.argv[1])); P = np.load("../data/tep/phaseI.npz")["X"].astype(float); IC = np.load("../data/tep/incontrol.npz")["X"].astype(float)
M = {cn: Model(ilr(P, sp["cols"]), sp["upd"]) for cn, sp in SPEC.items()}; Yic = {cn: ilr(IC, sp["cols"]) for cn, sp in SPEC.items()}
SEG = [(j, k * 960) for j in range(50, 100) for k in range(4)]  # 200 segments of 48 h
rng = np.random.default_rng(99); U = rng.integers(0, 60, len(SEG)); DIR = {cn: rng.standard_normal((len(SEG), 3)) for cn in SPEC}
SCH = ["fixed", "VSI", "VSI_b", "VSI_b2", "runs_sim", "hyst_sim", "runs_lf", "hyst_lf"]
def sdict(name, cn):
    g = FM["settings"][name]; pc = FM[name]["per_chart"][cn]
    return pc["h"], dict(wd=g["wd"], wu=g["wu"], l=g["l"], dL=pc["dL"], dS=20 if g.get("fixed") else SPEC[cn]["upd"])
out = {}
for delta in (0.5, 1.0, 2.0):
    out[str(delta)] = {}
    for name in SCH:
        dl = []
        for i, (j, o) in enumerate(SEG):
            first = np.inf
            for cn in SPEC:
                Lc = np.linalg.cholesky(M[cn].S); u = DIR[cn][i] / np.linalg.norm(DIR[cn][i])
                Y = Yic[cn][j][o:o + 960].copy(); Y[ONSET:] += delta * (Lc @ u)
                h, s = sdict(name, cn)
                al = [t for t in run(Y[U[i]:], M[cn], h, **s)[0] if t >= ONSET - U[i]]
                if al: first = min(first, (al[0] - (ONSET - U[i])) * STEP_H)
            dl.append(first if first <= 40 else np.inf)
        out[str(delta)][name] = dl
        x = np.array(dl); print(delta, name, "median", round(float(np.median(x)), 3), "mean(cap40)", round(float(np.minimum(x, 40).mean()), 3), "det", round(float(np.isfinite(x).mean()), 3), flush=True)
B, NP = 5000, 20000; idx = rng.integers(0, len(SEG), (B, len(SEG))); res = {}
for delta in out:
    res[delta] = {}
    for a, b in [("hyst_sim", "runs_sim"), ("hyst_sim", "VSI_b"), ("hyst_sim", "VSI_b2"), ("hyst_lf", "runs_lf"), ("hyst_sim", "fixed"), ("runs_sim", "fixed"), ("VSI_b", "fixed"), ("VSI_b2", "fixed"), ("VSI", "fixed"), ("hyst_lf", "fixed")]:
        x = np.minimum(np.array(out[delta][a]), 40); y = np.minimum(np.array(out[delta][b]), 40)
        bm = np.median(x[idx], 1) - np.median(y[idx], 1); ba = x[idx].mean(1) - y[idx].mean(1)
        S = rng.random((NP, len(x))) < .5; d = np.where(S, y - x, x - y).mean(1); ta = (x - y).mean()
        res[delta][f"{a}|{b}"] = dict(diff_median=float(np.median(x) - np.median(y)), ci_median=np.percentile(bm, [2.5, 97.5]).tolist(),
                                       diff_mean=float(ta), ci_mean=np.percentile(ba, [2.5, 97.5]).tolist(), pct_mean=float(100 * ta / y.mean()),
                                       p_perm_mean=float((np.sum(np.abs(d) >= abs(ta) - 1e-12) + 1) / (NP + 1)))
        r = res[delta][f"{a}|{b}"]; print(delta, a, b, "mean diff %.3f h (%.1f%%) CI [%.3f, %.3f] p=%.4f | median diff %.3f CI [%.3f, %.3f]" % (r["diff_mean"], r["pct_mean"], *r["ci_mean"], r["p_perm_mean"], r["diff_median"], *r["ci_median"]), flush=True)
def holm(p):
    o = np.argsort(p); m = len(p); adj = np.empty(m); r_ = 0
    for r, i in enumerate(o): r_ = max(r_, min(1, (m - r) * p[i])); adj[i] = r_
    return adj
for d in res:
    ks = list(res[d]); h = holm(np.array([res[d][k]["p_perm_mean"] for k in ks]))
    for k, a in zip(ks, h): res[d][k]["p_holm"] = float(a)
json.dump(dict(delays=out, compare=res), open(sys.argv[2], "w"), indent=1, default=float)
