"""Budgeted designs for the flotation plant: p = 2 ILR (three-part concentrate composition), lambda = 0.2, delta* = 1,
E0[d] = 1 (one unit = 4 h), d_S = 0.25 (1 h), in-control ARL 125 samples, switching budget 0.05. h from 200,000 i.i.d.
MEWMA runs; laws searched on grids by Monte Carlo; optima confirmed with 40,000 runs.
Output: plant_design.json (naive designs; also used by dist_design_aware.py and dist_replay.py)"""
import json, numpy as np
lam, p, dS, ARL0, dstar, BUD = 0.2, 2, 0.25, 125.0, 1.0, 0.05; c = (2 - lam) / lam
def rl_iid(h, R, seed):
    rng = np.random.default_rng(seed); z = np.zeros((R, p)); rl = np.zeros(R); act = np.ones(R, bool)
    while act.any():
        k = np.where(act)[0]; z[k] = (1 - lam) * z[k] + lam * rng.standard_normal((len(k), p)); rl[k] += 1
        act[k[c * (z[k] ** 2).sum(1) > h]] = False
    return rl.mean()
lo, hi = 4.0, 12.0
for _ in range(30):
    m = (lo + hi) / 2
    if rl_iid(m, 40000, 1) < ARL0: lo = m
    else: hi = m
h = (lo + hi) / 2; print("h", h, rl_iid(h, 200000, 2))
def sim(wd, wu, l, delta, dL, R=10000, seed=5):
    rng = np.random.default_rng(seed); z = np.zeros((R, p)); m = np.zeros(R, int); safe = np.full(R, l)
    act = np.ones(R, bool); rl = np.zeros(R); ts = np.zeros(R); sw = np.zeros(R)
    while act.any():
        k = np.where(act)[0]; e = rng.standard_normal((len(k), p)); e[:, 0] += delta
        z[k] = (1 - lam) * z[k] + lam * e; ts[k] += np.where(m[k] == 0, dL, dS); rl[k] += 1
        Q = c * (z[k] ** 2).sum(1)
        if l: safe[k] = np.where(Q < wu, safe[k] + 1, 0); nm = np.where(safe[k] >= l, 0, 1)
        else: nm = np.where(Q > wu, 1, np.where(Q < wd, 0, m[k]))
        sw[k] += nm != m[k]; m[k] = nm; act[k[Q > h]] = False
    return dict(ARL=rl.mean(), ATS=ts.mean(), sw=sw.sum() / rl.sum(), rl=rl, ts=ts)
def evaluate(wd, wu, l, budget=True, R=10000):
    r0 = sim(wd, wu, l, 0, 1.0, R=R); nS = (r0["rl"].sum() - r0["ts"].sum()) / (1 - dS); piL = 1 - nS / r0["rl"].sum()
    if piL <= 0.05 or (budget and r0["sw"] > BUD): return None
    dL = (1 - dS * (1 - piL)) / piL; r1 = sim(wd, wu, l, dstar, dL, R=R, seed=6)
    return dict(wd=float(wd), wu=float(wu), l=int(l), d_L=float(dL), sw=float(r0["sw"]), ATS=float(r1["ATS"]))
G = {"VSI": ([(w, w, 0) for w in np.arange(0.5, 6.01, 0.25)], False),
     "hyst": ([(wd, wu, 0) for wu in np.arange(3.0, 10.01, 0.5) for wd in [0.25, 0.5, 1, 1.5, 2, 3, 4, 5] if wd <= wu], True),
     "runs": ([(w, w, l) for l in (2, 3, 4, 5, 6, 8, 10, 12) for w in np.arange(2.0, 9.01, 0.5)], True),
     "single": ([(w, w, 1) for w in np.arange(3.0, 10.01, 0.25)], True)}
res = dict(h=h, lam=lam, p=p, dS=dS, ARL0=ARL0, dstar=dstar, budget=BUD)
r = sim(1e9, 1e9, 0, dstar, 1.0, R=40000, seed=18); res["fixed"] = dict(ATS=float(r["ATS"])); print("fixed", r["ATS"])
for law, (g, bud) in G.items():
    rows = [x for x in (evaluate(a, b, l, bud) for a, b, l in g) if x]; b = min(rows, key=lambda x: x["ATS"])
    c0 = sim(b["wd"], b["wu"], b["l"], 0, b["d_L"], R=40000, seed=17); c1 = sim(b["wd"], b["wu"], b["l"], dstar, b["d_L"], R=40000, seed=18)
    res[law] = dict(design=b, sw=float(c0["sw"]), ARL0=float(c0["ARL"]), ATS0=float(c0["ATS"]), ATS=float(c1["ATS"]))
    print(law, b, "MC ATS %.3f sw %.4f ARL0 %.1f" % (c1["ATS"], c0["sw"], c0["ARL"]), flush=True)
json.dump(res, open("plant_design.json", "w"), indent=1)
