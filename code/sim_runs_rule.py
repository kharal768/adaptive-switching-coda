"""Unconstrained runs-rule law (Bai-Lee type) for the ILR-MEWMA chart, p = 3: mode S whenever Q >= w; back to mode L only
after l consecutive samples with Q < w. h from chain_limits.py; d_L set by Monte Carlo so that E0[d] = 1 (d_S = 0.1).
Usage: python3 sim_runs_rule.py <lambda> <delta*>   Output: runsrule_lam<lambda>_d<delta*>.json (Table 2, Figure 2)"""
import json, sys, numpy as np
lam = float(sys.argv[1]); dstar = float(sys.argv[2])
rob = json.load(open(f"robust_lam{lam}.json")); h = rob["h_chain"]; p = 3; dS = 0.1


def sim(w, l, delta, dL, R=20000, seed=5):
    rng = np.random.default_rng(seed); c = (2 - lam) / lam
    z = np.zeros((R, p)); safe = np.full(R, l); al = np.ones(R, bool)
    rl = np.zeros(R); ts = np.zeros(R); sw = np.zeros(R); sh = np.zeros(p); sh[0] = delta
    m = np.zeros(R, int)
    while al.any():
        k = np.where(al)[0]
        z[k] = (1 - lam) * z[k] + lam * (rng.standard_normal((len(k), p)) + sh)
        ts[k] += np.where(m[k] == 0, dL, dS); rl[k] += 1
        Q = c * (z[k] ** 2).sum(1)
        safe[k] = np.where(Q < w, safe[k] + 1, 0)
        nm = np.where(safe[k] >= l, 0, 1); sw[k] += nm != m[k]; m[k] = nm
        al[k[Q > h]] = False
    return dict(ARL=rl.mean(), ATS=ts.mean(), ATS_se=ts.std(ddof=1) / np.sqrt(R),
                fracL=None, sw=sw.sum() / rl.sum(), mean_d_per_dL=None, rl=rl, ts=ts)


rows = []
for l in (2, 3, 4):
    for w in np.arange(1.0, 8.01, 0.5):
        r0 = sim(w, l, 0.0, 1.0)  # with dL=1: ts = nL*1 + nS*0.1
        nS = (r0["rl"].sum() - r0["ts"].sum()) / 0.9; nL = r0["rl"].sum() - nS
        piL = nL / r0["rl"].sum()
        if piL <= 0.05: continue
        dL = (1 - dS * (1 - piL)) / piL
        r1 = sim(w, l, dstar, dL, seed=6)
        rows.append(dict(l=l, w=float(w), d_L=dL, sw_IC=r0["sw"], ATS=r1["ATS"], ATS_se=r1["ATS_se"]))
        print(l, w, round(dL, 3), round(r0["sw"], 3), round(r1["ATS"], 3), flush=True)
best_all = min(rows, key=lambda r: r["ATS"])
cap = [r for r in rows if r["sw_IC"] <= 0.05]
best_cap = min(cap, key=lambda r: r["ATS"]) if cap else None
# confirm with independent large MC (40k), including in-control ATS
conf = {}
for name, b in (("unconstrained", best_all), ("cap0.05", best_cap)):
    if b is None: conf[name] = None; continue
    r0 = sim(b["w"], b["l"], 0.0, b["d_L"], R=40000, seed=17); r1 = sim(b["w"], b["l"], dstar, b["d_L"], R=40000, seed=18)
    conf[name] = dict(design=b, ARL0=r0["ARL"], ATS0=r0["ATS"], sw_IC=r0["sw"], ATS=r1["ATS"], ATS_se=r1["ATS_se"])
    print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in conf[name].items() if k != "design"}, b, flush=True)
json.dump(dict(lam=lam, dstar=dstar, h=h, grid=rows, confirmed=conf), open(f"runsrule_lam{lam}_d{dstar}.json", "w"), indent=1, default=float)
