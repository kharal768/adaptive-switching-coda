"""Holm adjustment over every permutation p-value behind a process-data comparison (Tennessee Eastman faults,
injected shifts and their repeat, flotation plant at both scales and both design sets, distillation column). Reports
per family the comparisons significant within the family and after global adjustment.
Inputs: tep_perm_current.json, tep_smallshift2.json, p2_power.json, plant_eval*.json, plant_eval16_block.json,
bd_eval.json, bd_eval_cal.json. Output: global_holm.json   (Section 7)"""
import json, numpy as np
P = []
T = json.load(open("tep_perm_current.json"))
for comp, d in T.items():
    for f, v in d.items(): P.append(("TEP faults", f"{comp} IDV{f}", v["p_mean"], v["p_mean_holm"]))
S = json.load(open("tep_smallshift2.json"))["compare"]
for de, d in S.items():
    for comp, v in d.items(): P.append(("TEP injected", f"d{de} {comp}", v["p_perm_mean"], v.get("p_holm")))
for comp, v in json.load(open("p2_power.json"))["compare"].items(): P.append(("TEP powered", comp, v["p_perm"], v["p_holm"]))
for fam, fn, key in (("plant 1h/4h naive", "plant_eval.json", None), ("plant 1h/4h aware", "plant_eval_aware.json", None)):
    d = json.load(open(fn))["injected"]
    for de, x in d.items():
        for comp, v in x["compare"].items(): P.append((fam, f"d{de} {comp}", v["p"], v["p_holm"]))
d = json.load(open("plant_eval16_block.json"))
for tag in ("naive", "aware"):
    for de in ("1.0", "2.0"):
        for comp, v in d[tag][de]["compare"].items(): P.append((f"plant 4h/16h {tag}", f"d{de} {comp}", v["p"], v["p_holm"]))
for fam, fn in (("distillation model-based limit", "bd_eval.json"), ("distillation recalibrated", "bd_eval_cal.json")):
    d = json.load(open(fn)); cmp = d["events"]["compare_vs_fixed"] if "events" in d else d["compare"]
    for comp, v in cmp.items(): P.append((fam, comp, v["p"], v["p_holm"]))
p = np.array([x[2] for x in P]); m = len(p); o = np.argsort(p); adj = np.empty(m); r_ = 0
for k, i in enumerate(o): r_ = max(r_, min(1, (m - k) * p[i])); adj[i] = r_
out = dict(n_tests=m, families={})
for (fam, name, pv, ph), a in zip(P, adj):
    f = out["families"].setdefault(fam, dict(n=0, sig_family=0, sig_global=0, survivors=[]))
    f["n"] += 1; f["sig_family"] += int(ph is not None and ph < 0.05); f["sig_global"] += int(a < 0.05)
    if a < 0.05: f["survivors"].append([name, float(pv), float(a)])
for fam, f in out["families"].items(): print(fam, f["n"], "family-sig", f["sig_family"], "global-sig", f["sig_global"], [s[0] for s in f["survivors"]])
print("total tests", m)
json.dump(out, open("global_holm.json", "w"), indent=1)
