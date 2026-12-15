"""Tennessee Eastman evaluation of all schemes (Figure 3, Tables 4 and 5):
- h (one false alarm per 600 h per chart) and d_L (mean interval 1 h) calibrated on in-control runs 1-50;
- plant false-alarm rates on held-out in-control runs 51-100 (Poisson 95% CI);
- delays on fault runs 51-100, monitoring started at a random offset of 0-3 h (random onset phase);
- bootstrap intervals, Bonferroni intervals and sign-flip permutation tests (Holm) for paired per-fault differences;
  equivalence margin 0.25 h. Thresholds: simulation designs, single threshold within the budget (w = 8.5, from
  tep_single_threshold_budget.py), label-free and oracle settings (tep_tune_label_free*.py, tep_tune_oracle.py).
Environment: ALT=1 alternative grouping; CAL100=1 calibration on all 100 in-control runs.
Usage: python3 tep_evaluate.py tep_final3.json   (ALT=1 ... tep_final2_alt.json; CAL100=1 ... tep_final3_cal100.json)"""
import json, sys, os, numpy as np
from scipy.stats import chi2
import tep_charts
from tep_charts import Model, ilr, run, ic, calibrate, ONSET, STEP_H
SPEC = tep_charts.SPEC
if os.environ.get("ALT"):
    SPEC = {"feed": dict(cols=[[2, 3], [4], [5, 6], [7]], upd=2), "purge": dict(cols=[[8], [9, 10], [11, 12, 13], [14, 15]], upd=2),
            "product": dict(cols=[[17], [16, 18], [19], [20]], upd=5)}
DET = [1, 2, 5, 6, 7, 8, 12, 13, 18]; RUNS = range(50, 100)
U = np.random.default_rng(2027).integers(0, 60, 100)
P = np.load("../data/tep/phaseI.npz")["X"].astype(float); IC = np.load("../data/tep/incontrol.npz")["X"].astype(float)
M = {cn: Model(ilr(P, sp["cols"]), sp["upd"]) for cn, sp in SPEC.items()}
Yic = {cn: ilr(IC, sp["cols"]) for cn, sp in SPEC.items()}
Yf = {f: {cn: ilr(np.load(f"../data/tep/fault{f:02d}.npz")["X"].astype(float), sp["cols"]) for cn, sp in SPEC.items()} for f in DET}
lf = {law: json.load(open(f"tune_lf_{law}.json"))["selected"] for law in ("hyst", "runs")}
SCH = {"fixed": dict(wd=1e9, wu=1e9, l=0, fixed=True), "VSI": dict(wd=2.5, wu=2.5, l=0),
       "VSI_b": dict(wd=8.0, wu=8.0, l=1), "VSI_b2": dict(wd=8.5, wu=8.5, l=1), "runs_sim": dict(wd=7.5, wu=7.5, l=5), "hyst_sim": dict(wd=2.0, wu=7.5, l=0),
       "hyst_or_mean": dict(wd=9.0, wu=9.5, l=0), "runs_or_mean": dict(wd=9.5, wu=9.5, l=1),
       "hyst_or_worst": dict(wd=1.0, wu=8.0, l=0), "runs_or_worst": dict(wd=8.0, wu=8.0, l=2),
       "hyst_lf": dict(wd=lf["hyst"]["wd"], wu=lf["hyst"]["wu"], l=0), "runs_lf": dict(wd=lf["runs"]["w"], wu=lf["runs"]["w"], l=lf["runs"]["l"])}
out = {"settings": SCH}
for name, g in SCH.items():
    per = {}
    for cn, sp in SPEC.items():
        s = dict(wd=g["wd"], wu=g["wu"], l=g["l"], dL=20 if g.get("fixed") else 24, dS=20 if g.get("fixed") else sp["upd"])
        CAL = Yic[cn] if os.environ.get("CAL100") else Yic[cn][:50]
        h, s = calibrate(CAL, M[cn], s); r = ic(Yic[cn][50:], M[cn], h, s)
        per[cn] = dict(h=h, s=s, sw=r[2], mean_int=r[1])
    cnt = 0
    for j in range(50, 100):
        ts = set()
        for cn in SPEC: ts |= {t // 20 for t in run(Yic[cn][j], M[cn], per[cn]["h"], **per[cn]["s"])[0]}
        cnt += len(ts)
    fa = cnt / 50; ci = [chi2.ppf(.025, 2 * cnt) / 2 / 50, chi2.ppf(.975, 2 * cnt + 2) / 2 / 50]
    d = {}
    for f in DET:
        dl = []
        for j in RUNS:
            first = np.inf
            for cn in SPEC:
                al = [t for t in run(Yf[f][cn][j][U[j]:], M[cn], per[cn]["h"], **per[cn]["s"])[0] if t >= ONSET - U[j]]
                if al: first = min(first, (al[0] - (ONSET - U[j])) * STEP_H)
            dl.append(first)
        d[str(f)] = dl
    part = {}
    if name in ("fixed", "VSI", "VSI_b", "VSI_b2", "runs_sim", "hyst_sim") and not os.environ.get("CAL100"):
        Pr = (1 - np.exp(-fa * 40 / 200)); rngp = np.random.default_rng(13)
        for f in (10, 16, 17, 20):
            Yp = {cn: ilr(np.load(f"../data/tep/fault{f:02d}.npz")["X"].astype(float), sp["cols"]) for cn, sp in SPEC.items()}; det = []
            for j in RUNS:
                first = np.inf
                for cn in SPEC:
                    al = [t for t in run(Yp[cn][j][U[j]:], M[cn], per[cn]["h"], **per[cn]["s"])[0] if t >= ONSET - U[j]]
                    if al: first = min(first, (al[0] - (ONSET - U[j])) * STEP_H)
                det.append(first <= 40)
            det = np.array(det, float); bs = det[rngp.integers(0, 50, (5000, 50))].mean(1)
            part[f"IDV{f}"] = dict(rate=float(det.mean()), ci=np.percentile(bs, [2.5, 97.5]).tolist(), P_FA_40h=float(Pr))
    out[name] = dict(partial=part, per_chart={cn: dict(h=v["h"], dL=v["s"]["dL"], sw=v["sw"], mean_int=v["mean_int"]) for cn, v in per.items()},
                     heldout_FA_per_200h=fa, FA_ci=ci, delays=d)
    print(name, "FA", round(fa, 2), [round(x, 2) for x in ci], "sw", [round(v["sw"], 3) for v in per.values()], "mean med",
          round(np.mean([np.median(v) for v in d.values()]), 3), flush=True)
rng = np.random.default_rng(5); B, NP = 5000, 20000; idx = rng.integers(0, 50, (B, 50))
def holm(p):
    o = np.argsort(p); m = len(p); adj = np.empty(m); r_ = 0
    for r, i in enumerate(o): r_ = max(r_, min(1, (m - r) * p[i])); adj[i] = r_
    return adj
pairs = [("hyst_sim", "runs_sim"), ("hyst_or_mean", "runs_or_mean"), ("hyst_or_worst", "runs_or_worst"), ("hyst_lf", "runs_lf"),
         ("hyst_sim", "VSI_b"), ("hyst_sim", "VSI_b2"), ("hyst_sim", "VSI")] + [(a, "fixed") for a in SCH if a != "fixed"]
out["compare"] = {}
for a, b in pairs:
    res = {}; pm = []; pa = []
    for f in map(str, DET):
        x, y = np.array(out[a]["delays"][f]), np.array(out[b]["delays"][f]); bd = np.median(x[idx], 1) - np.median(y[idx], 1)
        S = rng.random((NP, 50)) < .5; X = np.where(S, y, x); Y = np.where(S, x, y)
        tm, ta = np.median(x) - np.median(y), x.mean() - y.mean()
        pm.append((np.sum(np.abs(np.median(X, 1) - np.median(Y, 1)) >= abs(tm) - 1e-12) + 1) / (NP + 1))
        pa.append((np.sum(np.abs(X.mean(1) - Y.mean(1)) >= abs(ta) - 1e-12) + 1) / (NP + 1))
        c90 = np.percentile(bd, [5, 95])
        res[f] = dict(diff=float(tm), ci95=np.percentile(bd, [2.5, 97.5]).tolist(), ci_bonf=np.percentile(bd, [100 * .025 / 9, 100 - 100 * .025 / 9]).tolist(),
                      ci90=c90.tolist(), equiv=bool(c90[0] > -0.25 and c90[1] < 0.25))
    for f, h1, h2 in zip(map(str, DET), holm(np.array(pm)), holm(np.array(pa))): res[f].update(p_med_holm=float(h1), p_mean_holm=float(h2), diff_mean=float(np.mean(out[a]["delays"][f]) - np.mean(out[b]["delays"][f])))
    sf = lambda key, dk: [sum(1 for r in res.values() if r[key] < .05 and r[dk] > 0), sum(1 for r in res.values() if r[key] < .05 and r[dk] < 0)]
    ci = lambda key: [sum(1 for r in res.values() if r[key][0] > 0), sum(1 for r in res.values() if r[key][1] < 0)]
    res["summary"] = dict(boot95=ci("ci95"), bonf=ci("ci_bonf"), perm_med=sf("p_med_holm", "diff"), perm_mean=sf("p_mean_holm", "diff_mean"),
                          equiv=sum(r["equiv"] for r in res.values() if isinstance(r, dict) and "equiv" in r),
                          mean_median=[float(np.mean([np.median(out[a]["delays"][f]) for f in map(str, DET)])), float(np.mean([np.median(out[b]["delays"][f]) for f in map(str, DET)]))])
    out["compare"][f"{a}|{b}"] = res; print(a, b, res["summary"], flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1, default=float)
