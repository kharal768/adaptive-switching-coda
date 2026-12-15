"""Unadjusted sign-flip permutation p-values (difference of mean delays, 20,000 permutations) for every per-fault
comparison of tep_evaluate.py, regenerated from its stored delays with the same random stream, together with the
within-comparison Holm values (identical to those in tep_final3.json). Input of global_holm.py.
Input: tep_final3.json. Output: tep_perm_current.json"""
import json, numpy as np
t = json.load(open("tep_final3.json")); DET = [1, 2, 5, 6, 7, 8, 12, 13, 18]
SCH = [k for k in t if k not in ("settings", "compare")]
rng = np.random.default_rng(5); B, NP = 5000, 20000; idx = rng.integers(0, 50, (B, 50))
pairs = [("hyst_sim", "runs_sim"), ("hyst_or_mean", "runs_or_mean"), ("hyst_or_worst", "runs_or_worst"), ("hyst_lf", "runs_lf"),
         ("hyst_sim", "VSI_b"), ("hyst_sim", "VSI_b2"), ("hyst_sim", "VSI")] + [(a, "fixed") for a in SCH if a != "fixed"]
def holm(p):
    o = np.argsort(p); m = len(p); adj = np.empty(m); r_ = 0
    for r, i in enumerate(o): r_ = max(r_, min(1, (m - r) * p[i])); adj[i] = r_
    return adj
out = {}; same = True
for a, b in pairs:
    pa = []
    for f in map(str, DET):
        x, y = np.array(t[a]["delays"][f]), np.array(t[b]["delays"][f])
        S = rng.random((NP, 50)) < .5; X = np.where(S, y, x); Y = np.where(S, x, y); ta = x.mean() - y.mean()
        pa.append((np.sum(np.abs(X.mean(1) - Y.mean(1)) >= abs(ta) - 1e-12) + 1) / (NP + 1))
    for f, p, hh in zip(map(str, DET), pa, holm(np.array(pa))):
        same &= abs(hh - t["compare"][f"{a}|{b}"][f]["p_mean_holm"]) < 1e-12
        out.setdefault(f"{a}|{b}", {})[f] = dict(p_mean=float(p), p_mean_holm=float(hh))
print("Holm values identical to tep_final3.json:", same)
json.dump(out, open("tep_perm_current.json", "w"), indent=1)
