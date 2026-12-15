"""Budgeted laws under multivariate t5 innovations: with the t5 limit from sim_common_paths.py, thresholds are
re-searched on common paths, d_L recalibrated so that E0[d] = 1, candidates above the switching budget discarded,
and each optimum confirmed with 40,000 runs.
Usage: python3 sim_t5_retune.py sim_t5_retune.json   (Section 6, robustness checks)"""
import json, sys, numpy as np
from sim_common_paths import path_eval, calib_dL
X = json.load(open("sim_extra.json")); res = {}
for lam in (0.2, 0.1):
    for ds in (0.5, 1.0):
        k = f"lam{lam}_d{ds}"; h5 = X[k]["t5"]["h"]
        cand = {}
        for w in np.arange(6.0, 12.01, 0.25): cand[f"vsi_{w:.2f}"] = (w, w, 1)
        for w in np.arange(5.0, 12.01, 0.5):
            for l in (2, 3, 4, 5, 6, 8, 10, 12): cand[f"runs_{w:.1f}_{l}"] = (w, w, l)
        for wu in np.arange(5.0, 12.01, 0.5):
            for wd in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0):
                if wd <= wu: cand[f"hyst_{wd}_{wu:.1f}"] = (wd, wu, 0)
        cal, _ = calib_dL(lam, h5, cand, 61, tdf=5)
        feas = {c: v for c, v in cal.items() if v["rho"] <= 0.05 and np.isfinite(v["dL"])}
        laws = {c: (*cand[c], feas[c]["dL"]) for c in feas}
        _, st = path_eval(lam, h5, laws, ds, 62, tdf=5, R=20000)
        best = {}
        for law in ("hyst", "runs", "vsi"):
            cs = [c for c in laws if c.startswith(law)]; best[law] = min(cs, key=lambda c: st[c]["ts"].mean())
        L = {law: laws[c] for law, c in best.items()}
        rl0, s0 = path_eval(lam, h5, L, 0.0, 63, tdf=5); rl1, s1 = path_eval(lam, h5, L, ds, 64, tdf=5)
        r = {"h": h5, "ARL0": rl0.mean()}
        for law in L:
            r[law] = dict(design=dict(zip(("wd", "wu", "l", "dL"), L[law])), ATS=s1[law]["ts"].mean(), rho=s0[law]["sw"].sum() / rl0.sum())
        for law in ("runs", "vsi"):
            d = s1[law]["ts"] - s1["hyst"]["ts"]; r[f"{law}_minus_hyst"] = dict(pct=100 * d.mean() / s1["hyst"]["ts"].mean(), z=d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))
        res[k] = r; print(k, json.dumps(r, default=lambda o: round(float(o), 4)), flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1, default=float)
