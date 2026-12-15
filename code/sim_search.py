"""Monte Carlo search of the budgeted designs (p = 3, d_S = 0.1, E0[d] = 1, switching budget 0.05), limit h from
chain_limits.py. Runs rule: l in 1..8 (l = 1 is the single-threshold law), w in 3.0..12.0 step 0.5. Hysteresis:
w_d in {0.1, 0.25, 0.5, 1.0, ..., 4.0}, w_u in 4.0..10.0 step 0.5. For each candidate d_L is set from a 20,000-run
in-control simulation so that E0[d] = 1; candidates above the budget are discarded; the optimum of each law is
confirmed with 40,000 independent runs.
Usage: python3 sim_search.py <lambda> <delta*> wide_lam<lambda>_d<delta*>.json   (Table 2)"""
import json, sys, numpy as np
lam, dstar = float(sys.argv[1]), float(sys.argv[2]); out = sys.argv[3]
h = json.load(open(f"robust_lam{lam}.json"))["h_chain"]; p, dS, c = 3, 0.1, (2 - lam) / lam

def sim(wd, wu, l, delta, dL, R=20000, seed=5, tdf=None):
    rng = np.random.default_rng(seed); z = np.zeros((R, p)); m = np.zeros(R, int); safe = np.full(R, l)
    act = np.ones(R, bool); rl = np.zeros(R); ts = np.zeros(R); sw = np.zeros(R); sh = np.zeros(p); sh[0] = delta
    while act.any():
        k = np.where(act)[0]; n = len(k)
        e = rng.standard_normal((n, p))
        if tdf: e = e / np.sqrt(rng.chisquare(tdf, (n, 1)) / tdf) * np.sqrt((tdf - 2) / tdf)
        z[k] = (1 - lam) * z[k] + lam * (e + sh)
        ts[k] += np.where(m[k] == 0, dL, dS); rl[k] += 1
        Q = c * (z[k] ** 2).sum(1)
        if l:
            safe[k] = np.where(Q < wu, safe[k] + 1, 0); nm = np.where(safe[k] >= l, 0, 1)
        else:
            nm = np.where(Q > wu, 1, np.where(Q < wd, 0, m[k]))
        sw[k] += nm != m[k]; m[k] = nm; act[k[Q > h]] = False
    se = lambda v: float(v.std(ddof=1) / np.sqrt(R))
    return dict(ARL=float(rl.mean()), ARL_se=se(rl), ATS=float(ts.mean()), ATS_se=se(ts), sw=float(sw.sum() / rl.sum()), rl=rl, ts=ts)

def evaluate(wd, wu, l):
    r0 = sim(wd, wu, l, 0.0, 1.0)
    nS = (r0["rl"].sum() - r0["ts"].sum()) / (1 - dS); piL = 1 - nS / r0["rl"].sum()
    if piL <= 0.05 or r0["sw"] > 0.05: return dict(wd=wd, wu=wu, l=l, sw_IC=r0["sw"], feasible=False)
    dL = (1 - dS * (1 - piL)) / piL; r1 = sim(wd, wu, l, dstar, dL, seed=6)
    return dict(wd=wd, wu=wu, l=l, d_L=dL, sw_IC=r0["sw"], ATS=r1["ATS"], ATS_se=r1["ATS_se"], feasible=True)

grid = {"runs": [(w, w, l) for l in range(1, 9) for w in np.arange(3.0, 12.01, 0.5)],
        "hyst": [(wd, wu, 0) for wu in np.arange(4.0, 10.01, 0.5) for wd in (0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0) if wd <= wu]}
res = {"lam": lam, "dstar": dstar, "h": h}
for law, G in grid.items():
    rows = [evaluate(float(a), float(b), int(l)) for a, b, l in G]
    feas = [r for r in rows if r["feasible"]]
    res[law] = dict(grid=rows)
    def best(rs): return min(rs, key=lambda r: r["ATS"]) if rs else None
    sel = {"overall": best(feas)}
    if law == "runs": sel["l1_VSI"] = best([r for r in feas if r["l"] == 1])
    for name, b in sel.items():
        if b is None: continue
        c0 = sim(b["wd"], b["wu"], b["l"], 0.0, b["d_L"], R=40000, seed=17); c1 = sim(b["wd"], b["wu"], b["l"], dstar, b["d_L"], R=40000, seed=18)
        t0 = sim(b["wd"], b["wu"], b["l"], 0.0, b["d_L"], R=40000, seed=27, tdf=5); t1 = sim(b["wd"], b["wu"], b["l"], dstar, b["d_L"], R=40000, seed=28, tdf=5)
        strip = lambda r: {k: v for k, v in r.items() if k not in ("rl", "ts")}
        res[law][name] = dict(design=b, normal=dict(IC=strip(c0), OC=strip(c1)), t5=dict(IC=strip(t0), OC=strip(t1)))
        print(law, name, b, "MC ATS", round(c1["ATS"], 3), "sw", round(c0["sw"], 4), "ARL0", round(c0["ARL"], 1), "| t5 ARL0", round(t0["ARL"], 1), "ATS", round(t1["ATS"], 3), flush=True)
json.dump(res, open(out, "w"), indent=1)
