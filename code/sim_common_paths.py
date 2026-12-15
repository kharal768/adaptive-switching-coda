"""Common-path Monte Carlo for the budgeted laws. With a common lambda the mode never affects the statistic, so all
laws share one statistic path per replicate (exact common random numbers) and their differences have paired
standard errors. Also gives the single-threshold law on a 0.1 grid of w, the shift-size dependence and the limits
recalibrated for multivariate t5 innovations.
Usage: python3 sim_common_paths.py sim_extra.json   (Section 6, RQ2 and robustness)"""
import json, sys, numpy as np
P, DS, R = 3, 0.1, 40000

def path_eval(lam, h, laws, delta, seed, tdf=None, R=R, need_frac=False):
    """laws: dict name -> (wd, wu, l, dL). Returns per-law arrays of time to signal, samples, switches, short-mode samples."""
    rng = np.random.default_rng(seed); c = (2 - lam) / lam
    z = np.zeros((R, P)); act = np.ones(R, bool); rl = np.zeros(R); sh = np.zeros(P); sh[0] = delta
    st = {k: dict(m=np.zeros(R, int), safe=np.full(R, v[2]), ts=np.zeros(R), sw=np.zeros(R), nS=np.zeros(R)) for k, v in laws.items()}
    while act.any():
        k = np.where(act)[0]; n = len(k); e = rng.standard_normal((n, P))
        if tdf: e = e / np.sqrt(rng.chisquare(tdf, (n, 1)) / tdf) * np.sqrt((tdf - 2) / tdf)
        z[k] = (1 - lam) * z[k] + lam * (e + sh); Q = c * (z[k] ** 2).sum(1); rl[k] += 1
        for name, (wd, wu, l, dL) in laws.items():
            s = st[name]; s["ts"][k] += np.where(s["m"][k] == 0, dL, DS); s["nS"][k] += s["m"][k] == 1
            if l:
                s["safe"][k] = np.where(Q < wu, s["safe"][k] + 1, 0); nm = np.where(s["safe"][k] >= l, 0, 1)
            else:
                nm = np.where(Q > wu, 1, np.where(Q < wd, 0, s["m"][k]))
            s["sw"][k] += nm != s["m"][k]; s["m"][k] = nm
        act[k[Q > h]] = False
    return rl, st

def calib_dL(lam, h, laws, seed, tdf=None):
    """Set d_L so that E0[d] = 1 on a shared in-control path (laws given with dL=1)."""
    rl, st = path_eval(lam, h, {k: (v[0], v[1], v[2], 1.0) for k, v in laws.items()}, 0.0, seed, tdf, R=20000)
    out = {}
    for k, v in laws.items():
        nS = st[k]["nS"].sum(); N = rl.sum(); piL = 1 - nS / N
        out[k] = dict(dL=(1 - DS * (1 - piL)) / piL if piL > 0.05 else np.nan, rho=st[k]["sw"].sum() / N)
    return out, rl.mean()

res = {}
for lam in (0.2, 0.1):
    h = json.load(open(f"robust_lam{lam}.json"))["h_chain"]
    for ds in (0.5, 1.0):
        key = f"lam{lam}_d{ds}"; S = json.load(open("ssats2_results.json"))
        get = lambda sch: [r for r in S if r["lam"] == lam and r["dstar"] == ds and r["scheme"] == sch][0]["design"]
        H, Rr = get("Hysteresis, budget"), get("Runs rule, budget")
        # 1. fine VSI grid
        cand = {f"v{w:.1f}": (w, w, 1, 1.0) for w in np.arange(6.0, 9.01, 0.1)}
        cal, _ = calib_dL(lam, h, cand, 41)
        feas = {k: v for k, v in cal.items() if v["rho"] <= 0.05 and np.isfinite(v["dL"])}
        laws = {k: (cand[k][0], cand[k][1], 1, feas[k]["dL"]) for k in feas}
        rl, st = path_eval(lam, h, laws, ds, 42, R=20000)
        bestv = min(laws, key=lambda k: st[k]["ts"].mean()); wv = laws[bestv][0]
        # 2. paired zero-state comparison (fresh seed, 40,000)
        L = {"hyst": (H["wd"], H["wu"], 0, H["d_L"]), "runs": (Rr["wd"], Rr["wu"], Rr["l"], Rr["d_L"]), "vsi": (wv, wv, 1, feas[bestv]["dL"])}
        rl0, st0 = path_eval(lam, h, L, 0.0, 43)
        rl1, st1 = path_eval(lam, h, L, ds, 44)
        r = {"vsi_w": wv, "vsi_dL": feas[bestv]["dL"], "vsi_rho": feas[bestv]["rho"], "ARL0": rl0.mean()}
        for k in L:
            r[k] = dict(ATS=st1[k]["ts"].mean(), se=st1[k]["ts"].std(ddof=1) / np.sqrt(R), rho=st0[k]["sw"].sum() / rl0.sum(), ATS0=st0[k]["ts"].mean())
        for a in ("runs", "vsi"):
            d = st1[a]["ts"] - st1["hyst"]["ts"]
            r[f"{a}_minus_hyst"] = dict(diff=d.mean(), paired_se=d.std(ddof=1) / np.sqrt(R), pct=100 * d.mean() / st1["hyst"]["ts"].mean())
        # 3. t5 with recalibrated h
        lo, hi = 0.5 * h, 2.5 * h; target = rl0.mean()
        for _ in range(14):
            mid = (lo + hi) / 2; rlm, _ = path_eval(lam, mid, {}, 0.0, 45, tdf=5, R=20000)
            lo, hi = (mid, hi) if rlm.mean() < target else (lo, mid)
        h5 = (lo + hi) / 2; cal5, arl5 = calib_dL(lam, h5, {k: v for k, v in L.items()}, 46, tdf=5)
        L5 = {k: (v[0], v[1], v[2], cal5[k]["dL"]) for k, v in L.items()}
        rl5a, st5a = path_eval(lam, h5, L5, 0.0, 47, tdf=5); rl5, st5 = path_eval(lam, h5, L5, ds, 48, tdf=5)
        r["t5"] = dict(h=h5, ARL0=rl5a.mean(), **{k: dict(ATS=st5[k]["ts"].mean(), rho=st5a[k]["sw"].sum() / rl5a.sum(), ATS0=st5a[k]["ts"].mean()) for k in L})
        for a in ("runs", "vsi"):
            d = st5[a]["ts"] - st5["hyst"]["ts"]; r["t5"][f"{a}_minus_hyst"] = dict(pct=100 * d.mean() / st5["hyst"]["ts"].mean(), z=d.mean() / (d.std(ddof=1) / np.sqrt(R)))
        # 4. mechanism
        if lam == 0.2 and ds == 1.0:
            r["mech"] = {}
            for delta in (0.5, 1.0, 1.5, 2.0, 3.0):
                rlm, stm = path_eval(lam, h, L, delta, 50)
                d = stm["runs"]["ts"] - stm["hyst"]["ts"]
                r["mech"][str(delta)] = dict(runs_minus_hyst_pct=100 * d.mean() / stm["hyst"]["ts"].mean(), z=d.mean() / (d.std(ddof=1) / np.sqrt(R)),
                                             fracS_hyst=stm["hyst"]["nS"].sum() / rlm.sum(), fracS_runs=stm["runs"]["nS"].sum() / rlm.sum())
        res[key] = r
        print(key, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ("t5", "mech")}, default=lambda o: round(float(o), 4)), flush=True)
        print("  t5", json.dumps(r["t5"], default=lambda o: round(float(o), 4)), flush=True)
        if "mech" in r: print("  mech", json.dumps(r["mech"], default=lambda o: round(float(o), 4)), flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1, default=float)
