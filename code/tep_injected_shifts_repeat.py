"""Repeat of tep_injected_shifts.py at delta = 1 with four independent shift directions per segment and chart (800 cases)
on the same 200 segments and calibrations. Uncertainty: cluster bootstrap over segments (5,000) and sign-flip
permutation of segment-mean differences (20,000); Holm over the comparisons.
Usage: python3 tep_injected_shifts_repeat.py tep_final3.json p2_power.json   (Section 6)"""
import json, sys, numpy as np
sys.path.insert(0, ".")
from tep_charts import SPEC, Model, ilr, run, ONSET, STEP_H
FM = json.load(open(sys.argv[1])); P = np.load("../data/tep/phaseI.npz")["X"].astype(float); IC = np.load("../data/tep/incontrol.npz")["X"].astype(float)
M = {cn: Model(ilr(P, sp["cols"]), sp["upd"]) for cn, sp in SPEC.items()}; Yic = {cn: ilr(IC, sp["cols"]) for cn, sp in SPEC.items()}
SEG = [(j, k * 960) for j in range(50, 100) for k in range(4)]; ND = 4; delta = 1.0
rng = np.random.default_rng(2026); U = rng.integers(0, 60, (len(SEG), ND)); DIR = {cn: rng.standard_normal((len(SEG), ND, 3)) for cn in SPEC}
SCH = ["fixed", "VSI", "VSI_b2", "runs_sim", "hyst_sim", "runs_lf", "hyst_lf"]
def sdict(name, cn):
    g = FM["settings"][name]; pc = FM[name]["per_chart"][cn]
    return pc["h"], dict(wd=g["wd"], wu=g["wu"], l=g["l"], dL=pc["dL"], dS=20 if g.get("fixed") else SPEC[cn]["upd"])
D = {}
for name in SCH:
    dl = np.full((len(SEG), ND), np.inf)
    for i, (j, o) in enumerate(SEG):
        for r in range(ND):
            first = np.inf; u0 = U[i, r]
            for cn in SPEC:
                Lc = np.linalg.cholesky(M[cn].S); u = DIR[cn][i, r] / np.linalg.norm(DIR[cn][i, r])
                Y = Yic[cn][j][o:o + 960].copy(); Y[ONSET:] += delta * (Lc @ u)
                h, s = sdict(name, cn)
                al = [t for t in run(Y[u0:], M[cn], h, **s)[0] if t >= ONSET - u0]
                if al: first = min(first, (al[0] - (ONSET - u0)) * STEP_H)
            dl[i, r] = first if first <= 40 else np.inf
    D[name] = dl; x = np.minimum(dl, 40)
    print(name, "mean(cap40) %.3f median %.3f det %.3f" % (x.mean(), np.median(x), np.isfinite(dl).mean()), flush=True)
B, NP = 5000, 20000; idx = rng.integers(0, len(SEG), (B, len(SEG))); res = {}
pairs = [("hyst_sim", "fixed"), ("runs_sim", "fixed"), ("VSI_b2", "fixed"), ("VSI", "fixed"), ("hyst_lf", "fixed"), ("runs_lf", "fixed"),
         ("hyst_sim", "VSI_b2"), ("hyst_sim", "runs_sim"), ("hyst_lf", "runs_lf")]
for a, b in pairs:
    x = np.minimum(D[a], 40).mean(1); y = np.minimum(D[b], 40).mean(1); ta = (x - y).mean()
    ba = x[idx].mean(1) - y[idx].mean(1); S = rng.random((NP, len(x))) < .5; d = np.where(S, y - x, x - y).mean(1)
    res[f"{a}|{b}"] = dict(diff_mean=float(ta), pct_mean=float(100 * ta / y.mean()), ci_mean=np.percentile(ba, [2.5, 97.5]).tolist(),
                           ci_pct=(100 * np.percentile(ba / y[idx].mean(1), [2.5, 97.5])).tolist(),
                           p_perm=float((np.sum(np.abs(d) >= abs(ta) - 1e-12) + 1) / (NP + 1)))
ks = list(res); p = np.array([res[k]["p_perm"] for k in ks]); o = np.argsort(p); adj = np.empty(len(p)); r_ = 0
for r, i in enumerate(o): r_ = max(r_, min(1, (len(p) - r) * p[i])); adj[i] = r_
for k, v in zip(ks, adj):
    res[k]["p_holm"] = float(v); q = res[k]
    print(k, "%.1f%% CI [%.1f, %.1f] p=%.4f holm=%.4f" % (q["pct_mean"], *q["ci_pct"], q["p_perm"], q["p_holm"]), flush=True)
json.dump(dict(delays={k: v.tolist() for k, v in D.items()}, compare=res, n_segments=len(SEG), n_dirs=ND), open(sys.argv[2], "w"), default=float)
