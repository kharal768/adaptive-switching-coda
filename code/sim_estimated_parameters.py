"""Effect of Phase I estimation for the budgeted designs (lambda = 0.2, delta* = 1, p = 3, h from the known-parameter
design). For each Phase I size m, B Phase I data sets of m i.i.d. N(0, I) vectors are drawn, mean and covariance
estimated, and R in-control charts run with the estimates; conditional ARL0, switching rate and mean interval are
recorded per law.
Usage: python3 sim_estimated_parameters.py estim2_results.json   (Section 6)"""
import json, sys, numpy as np
P, LAM, B, R, DS = 3, 0.2, 300, 2000, 0.1
rb = json.load(open("robust_lam0.2.json")); h = rb["h_chain"]
S = [r for r in json.load(open("ssats2_results.json")) if r["lam"] == 0.2 and r["dstar"] == 1.0]
g = lambda n: [r for r in S if r["scheme"] == n][0]["design"]
hy, rr, vb = g("Hysteresis, budget"), g("Runs rule, budget"), g("VSI, budget")
LAWS = {"Hysteresis": (hy["wd"], hy["wu"], hy["d_L"], 0), "Runs rule": (rr["wd"], rr["wu"], rr["d_L"], rr["l"]),
        "VSI, budget": (vb["wd"], vb["wu"], vb["d_L"], 1)}
c = (2 - LAM) / LAM
def one(rng, m):
    X = rng.standard_normal((m, P)) if m else None
    if m:
        mu = X.mean(0); S = np.cov(X.T); W = np.linalg.cholesky(np.linalg.inv(S)).T
    else:
        mu = np.zeros(P); W = np.eye(P)
    z = np.zeros((R, P)); act = np.ones(R, bool); rl = np.zeros(R)
    st = {k: dict(m=np.zeros(R, int), safe=np.full(R, v[3]), sw=np.zeros(R), tt=np.zeros(R)) for k, v in LAWS.items()}
    while act.any():
        k = np.where(act)[0]
        e = (rng.standard_normal((len(k), P)) - mu) @ W.T
        z[k] = (1 - LAM) * z[k] + LAM * e; Q = c * (z[k] ** 2).sum(1); rl[k] += 1
        for name, (wd, wu, dL, l) in LAWS.items():
            s = st[name]; d = np.array([dL, DS]); s["tt"][k] += d[s["m"][k]]
            if l:
                s["safe"][k] = np.where(Q < wu, s["safe"][k] + 1, 0); nm = np.where(s["safe"][k] >= l, 0, 1)
            else:
                nm = np.where(Q > wu, 1, np.where(Q < wd, 0, s["m"][k]))
            s["sw"][k] += nm != s["m"][k]; s["m"][k] = nm
        act[k[Q > h]] = False
    o = {"ARL0": rl.mean()}
    for name, s in st.items():
        o[name] = dict(sw=s["sw"].sum() / rl.sum(), Ed=s["tt"].sum() / rl.sum())
    return o
out = {}
for m in (0, 50, 100, 250, 500):
    rng = np.random.default_rng(100 + m); res = [one(rng, m) for _ in range(B if m else 20)]
    a = np.array([r["ARL0"] for r in res]); q = lambda v: [float(np.percentile(v, x)) for x in (10, 50, 90)]
    out[m] = {"ARL0_q10_50_90": q(a), "ARL0_mean": float(a.mean()), "P_ARL0_below_100": float((a < 100).mean())}
    for name in LAWS:
        out[m][name] = {"sw_q10_50_90": q([r[name]["sw"] for r in res]), "Ed_q10_50_90": q([r[name]["Ed"] for r in res])}
    print(m, json.dumps(out[m]), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
