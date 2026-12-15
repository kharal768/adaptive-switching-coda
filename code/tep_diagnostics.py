"""Process diagnostics (Section 6): VAR order selection (AIC, BIC; orders 1-4) and Ljung-Box Q(10) of the VAR(1)
residuals per analyser; mean-shift noncentrality of each detected fault in residual coordinates per mode
(delta_k = ||W_k (I - A^k) Delta||); partly detected faults; plant false alarms with Poisson intervals.
Usage: python3 tep_diagnostics.py tep_famatch.json tep_diag.json"""
import json, sys, numpy as np
from scipy.stats import chi2
from tep_charts import SPEC, Model, ilr, run, ONSET, STEP_H, LAM
FM = json.load(open(sys.argv[1])); out = {}
P = np.load("../data/tep/phaseI.npz")["X"].astype(float); IC = np.load("../data/tep/incontrol.npz")["X"].astype(float)
DET = [1, 2, 5, 6, 7, 8, 12, 13, 18]; PART = [10, 16, 17, 20]
F = {f: np.load(f"../data/tep/fault{f:02d}.npz")["X"].astype(float) for f in DET + PART}
M = {cn: Model(ilr(P, sp["cols"]), sp["upd"]) for cn, sp in SPEC.items()}
SCH = {"fixed": dict(wd=1e9, wu=1e9, l=0, fixed=True), "VSI": dict(wd=2.5, wu=2.5, l=0),
       "hyst_sim": dict(wd=2.0, wu=7.5, l=0), "runs_sim": dict(wd=7.5, wu=7.5, l=4),
       "hyst_tuned": dict(wd=7.0, wu=9.5, l=0), "runs_tuned": dict(wd=9.5, wu=9.5, l=2)}
def sdict(name, cn, dL=None):
    g = SCH[name]; sp = SPEC[cn]
    return dict(wd=g["wd"], wu=g["wu"], l=g["l"], dS=20 if g.get("fixed") else sp["upd"],
                dL=dL if dL is not None else FM[name]["per_chart"][cn]["dL"])
# 1. VAR order and Ljung-Box
o1 = {}
for cn, sp in SPEC.items():
    U = ilr(P, sp["cols"])[:, sp["upd"] - 1::sp["upd"]]; Z = U - U.reshape(-1, 3).mean(0); crit = {}
    for q in range(1, 5):
        Yt = np.concatenate([Z[r, q:] for r in range(len(Z))]); X = np.concatenate([np.hstack([Z[r, q - j:-j] for j in range(1, q + 1)]) for r in range(len(Z))])
        B = np.linalg.lstsq(X, Yt, rcond=None)[0]; E = Yt - X @ B; n = len(Yt); S = E.T @ E / n; ld = np.linalg.slogdet(S)[1]
        crit[q] = dict(AIC=float(ld + 2 * 9 * q / n), BIC=float(ld + np.log(n) * 9 * q / n))
        if q == 1: E1, R1 = E, [len(Z[r]) - 1 for r in range(len(Z))]
    lb = []
    for j in range(3):
        e = E1[:, j] - E1[:, j].mean(); n = len(e); acf = [np.sum(e[k:] * e[:-k]) / np.sum(e * e) for k in range(1, 11)]
        Q = n * (n + 2) * sum(a * a / (n - k) for k, a in enumerate(acf, 1)); lb.append(dict(lag1=float(acf[0]), Q10=float(Q), p=float(chi2.sf(Q, 10))))
    o1[cn] = dict(order_AIC=min(crit, key=lambda q: crit[q]["AIC"]), order_BIC=min(crit, key=lambda q: crit[q]["BIC"]), crit=crit, ljung_box_VAR1=lb, n_updates=int(Z.shape[0] * Z.shape[1]))
    print(cn, "AIC", o1[cn]["order_AIC"], "BIC", o1[cn]["order_BIC"], [(round(x["lag1"], 2), round(x["p"], 3)) for x in lb], flush=True)
out["var_diag"] = o1
# 2. noncentrality per fault and mode
o2 = {}
for f in DET:
    o2[f] = {}
    for cn, sp in SPEC.items():
        md = M[cn]; Y = ilr(F[f], sp["cols"])[:, 400:960:sp["upd"]]  # hours 20-48 on the update grid
        D = Y.reshape(-1, 3).mean(0) - md.mu
        kL = max(1, round(FM["hyst_sim"]["per_chart"][cn]["dL"] / sp["upd"]))
        dk = lambda k: float(np.linalg.norm(md.Wk(k)[1] @ (np.eye(3) - md.Wk(k)[0]) @ D))
        o2[f][cn] = dict(iid=float(np.linalg.norm(md.W0 @ D)), short_k1=dk(1), long_k=kL, long=dk(kL))
    best = max(o2[f], key=lambda c: o2[f][c]["long"])
    print("IDV", f, best, {k: round(v, 2) if isinstance(v, float) else v for k, v in o2[f][best].items()}, flush=True)
out["noncentrality"] = o2
# helpers
def plant_alarms(name, Ys_by_chart, per, j):
    ts = set()
    for cn in SPEC:
        ts |= {t // 20 for t in run(Ys_by_chart[cn][j], M[cn], per[cn]["h"], **per[cn]["s"])[0]}
    return ts
Yic = {cn: ilr(IC, sp["cols"]) for cn, sp in SPEC.items()}
# 3. Phase-I-only (design h and design intervals)
H = 11.91549689911874; dLdes = {"fixed": None, "VSI": 1.7549, "hyst_sim": 1.1353, "runs_sim": 1.1218}
o3 = {}
for name in ["fixed", "VSI", "hyst_sim", "runs_sim"]:
    per = {}; n = sw = 0
    for cn, sp in SPEC.items():
        dL = 20 if name == "fixed" else max(sp["upd"] + 1, int(round(dLdes[name] * 20)))
        per[cn] = dict(h=H, s=sdict(name, cn, dL))
        for Y in Yic[cn]:
            a, k, w = run(Y, M[cn], H, **per[cn]["s"]); n += k; sw += w
    cnt = sum(len(plant_alarms(name, Yic, per, j)) for j in range(100))
    lo, hi = chi2.ppf(0.025, 2 * cnt) / 2, chi2.ppf(0.975, 2 * cnt + 2) / 2
    o3[name] = dict(plant_FA_per_200h=cnt / 100, ci=[lo / 100, hi / 100], switch_rate=sw / n)
    print("PhaseI-only", name, o3[name], flush=True)
out["phaseI_only"] = o3
# 4. fixed vs adaptive permutation
rng = np.random.default_rng(9); NP = 20000; DS = [str(f) for f in DET]
def holm(p):
    o = np.argsort(p); m = len(p); adj = np.empty(m); r_ = 0
    for r, i in enumerate(o): r_ = max(r_, min(1, (m - r) * p[i])); adj[i] = r_
    return adj
o4 = {}
for name in ["VSI", "runs_sim", "hyst_sim", "runs_tuned", "hyst_tuned"]:
    pm, pa, dm, da = [], [], [], []
    for f in DS:
        x = np.array(FM[name]["delays"][f]); y = np.array(FM["fixed"]["delays"][f])
        S = rng.random((NP, len(x))) < .5; X = np.where(S, y, x); Yp = np.where(S, x, y)
        tm, ta = np.median(x) - np.median(y), x.mean() - y.mean(); dm.append(tm); da.append(ta)
        pm.append((np.sum(np.abs(np.median(X, 1) - np.median(Yp, 1)) >= abs(tm) - 1e-12) + 1) / (NP + 1))
        pa.append((np.sum(np.abs(X.mean(1) - Yp.mean(1)) >= abs(ta) - 1e-12) + 1) / (NP + 1))
    hm, ha = holm(np.array(pm)), holm(np.array(pa))
    o4[name] = {f: dict(diff_median=float(a), diff_mean=float(b), p_median_holm=float(c), p_mean_holm=float(d)) for f, a, b, c, d in zip(DS, dm, da, hm, ha)}
    cnt = lambda key, dk: (sum(1 for f in DS if o4[name][f][key] < .05 and o4[name][f][dk] > 0), sum(1 for f in DS if o4[name][f][key] < .05 and o4[name][f][dk] < 0))
    o4[name]["summary"] = dict(median_slower_faster=cnt("p_median_holm", "diff_median"), mean_slower_faster=cnt("p_mean_holm", "diff_mean"))
    print("vs fixed", name, o4[name]["summary"], "slower(median):", [f for f in DS if o4[name][f]["p_median_holm"] < .05 and o4[name][f]["diff_median"] > 0], flush=True)
out["vs_fixed"] = o4
# 5. wait to first sample at/after onset; 6. partial faults
def sample_times(Y, md, h, wd, wu, dL, dS, l=0):
    z = np.zeros(3); m = 0; t = 0; d = (dL, dS); prev = None; safe = l; ts = []
    while True:
        t += d[m]
        if t >= len(Y): break
        y = Y[t] - md.mu; k = 0 if prev is None else t // md.upd - prev[0] // md.upd
        if k >= 1: Ak, W = md.Wk(k); e = W @ (y - Ak @ prev[1])
        else: e = md.W0 @ y
        if prev is None or k >= 1: prev = (t, y)
        z = (1 - LAM) * z + LAM * e; Q = (2 - LAM) / LAM * z @ z; ts.append(t)
        if Q > h: z = np.zeros(3)
        if l: safe = safe + 1 if Q < wu else 0; nm = 0 if safe >= l else 1
        else: nm = 1 if Q > wu else (0 if Q < wd else m)
        m = nm
    return ts
o5, o6 = {}, {}
for name in SCH:
    per = {cn: dict(h=FM[name]["per_chart"][cn]["h"], s=sdict(name, cn)) for cn in SPEC}
    waits = []
    for f in DET:
        for j in range(50, 100):
            w_ = []
            for cn, sp in SPEC.items():
                ts = sample_times(ilr(F[f][j:j + 1], sp["cols"])[0], M[cn], per[cn]["h"], **per[cn]["s"])
                w_.append(min([t for t in ts if t >= ONSET], default=np.inf) - ONSET)
            waits.append(min(w_) * STEP_H)
    o5[name] = dict(mean_wait_h=float(np.mean(waits)), median_wait_h=float(np.median(waits)))
    fa = FM[name]["plant_FA_per_200h"]; pfa = 1 - np.exp(-fa * 40 / 200)
    o6[name] = {"plant_FA_per_200h": fa, "FA_ci": [chi2.ppf(.025, 2 * fa * 100) / 200, chi2.ppf(.975, 2 * fa * 100 + 2) / 200], "P_FA_40h": float(pfa)}
    for f in PART:
        Yf = {cn: ilr(F[f], sp["cols"]) for cn, sp in SPEC.items()}; det = []
        for j in range(100):
            first = np.inf
            for cn in SPEC:
                al = [t for t in run(Yf[cn][j], M[cn], per[cn]["h"], **per[cn]["s"])[0] if t >= ONSET]
                if al: first = min(first, (al[0] - ONSET) * STEP_H)
            det.append(first <= 40)
        det = np.array(det, float); bs = det[rng.integers(0, 100, (5000, 100))].mean(1)
        o6[name][f"IDV{f}"] = dict(rate=float(det.mean()), excess=float(det.mean() - pfa), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    print(name, "wait", {k: round(v, 2) for k, v in o5[name].items()}, "partial", {k: (round(v["rate"], 2), [round(x, 2) for x in v["ci"]]) for k, v in o6[name].items() if k.startswith("IDV")}, "FAci", [round(x, 2) for x in o6[name]["FA_ci"]], flush=True)
out["wait_first_sample"] = o5; out["partial_faults"] = o6
json.dump(out, open(sys.argv[2], "w"), indent=1, default=float)
