"""General budgeted design search for dimension p and attenuation ratio a (a = 1: no attenuation). d_S = 0.1,
E0[d] = 1, in-control ARL about 200 (h from robust_lam<lambda>.json for p = 3, otherwise by bisection on 40,000 runs),
budget 0.05; unconstrained VSI also reported. Search on 10,000 paths; optimum confirmed with 40,000.
Usage: python3 sim_design_general.py <p> <lambda> <delta*> <a> <out.json>
Outputs used: p5_l0.2_d1.json, p5_l0.1_d1.json, p5aw_l0.2_d1.json (p = 5) and aw_*.json (a = 0.82)   (Section 6)"""
import json, sys, numpy as np
p, lam, dstar, a = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]); out = sys.argv[5]
dS, c, BUD, ARL0 = 0.1, (2 - lam) / lam, 0.05, 200.0
def rl_iid(h, R, seed):
    rng = np.random.default_rng(seed); z = np.zeros((R, p)); rl = np.zeros(R); act = np.ones(R, bool)
    while act.any():
        k = np.where(act)[0]; z[k] = (1 - lam) * z[k] + lam * rng.standard_normal((len(k), p)); rl[k] += 1
        act[k[c * (z[k] ** 2).sum(1) > h]] = False
    return rl.mean()
if p == 3: h = json.load(open(f"robust_lam{lam}.json"))["h_chain"]
else:
    lo, hi = p, 4 * p + 10
    for _ in range(28):
        m = (lo + hi) / 2
        if rl_iid(m, 40000, 1) < ARL0: lo = m
        else: hi = m
    h = (lo + hi) / 2
def sim(wd, wu, l, delta, dL, R=10000, seed=5):
    rng = np.random.default_rng(seed); z = np.zeros((R, p)); m = np.zeros(R, int); safe = np.full(R, l)
    act = np.ones(R, bool); rl = np.zeros(R); ts = np.zeros(R); sw = np.zeros(R)
    while act.any():
        k = np.where(act)[0]; e = rng.standard_normal((len(k), p)); e[:, 0] += delta * np.where(m[k] == 1, a, 1.0)
        z[k] = (1 - lam) * z[k] + lam * e; ts[k] += np.where(m[k] == 0, dL, dS); rl[k] += 1
        Q = c * (z[k] ** 2).sum(1)
        if l: safe[k] = np.where(Q < wu, safe[k] + 1, 0); nm = np.where(safe[k] >= l, 0, 1)
        else: nm = np.where(Q > wu, 1, np.where(Q < wd, 0, m[k]))
        sw[k] += nm != m[k]; m[k] = nm; act[k[Q > h]] = False
    return dict(ARL=rl.mean(), ATS=ts.mean(), ATS_se=ts.std(ddof=1) / np.sqrt(R), sw=sw.sum() / rl.sum(), rl=rl, ts=ts)
def evaluate(wd, wu, l, budget=True):
    r0 = sim(wd, wu, l, 0, 1.0); nS = (r0["rl"].sum() - r0["ts"].sum()) / (1 - dS); piL = 1 - nS / r0["rl"].sum()
    if piL <= 0.05 or (budget and r0["sw"] > BUD): return None
    dL = (1 - dS * (1 - piL)) / piL; r1 = sim(wd, wu, l, dstar, dL, seed=6)
    return dict(wd=float(wd), wu=float(wu), l=int(l), d_L=float(dL), sw=float(r0["sw"]), ATS=float(r1["ATS"]))
s0 = p * 1.0; W = np.arange(0.5 * s0, 4.0 * s0 + 4.01, 0.25 * s0 if p > 3 else 0.5)
G = {"VSI": ([(w, w, 0) for w in np.arange(0.25 * s0, 3 * s0, 0.25)], False),
     "hyst": ([(wd, wu, 0) for wu in W for wd in np.r_[0.1, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5] * s0 / 3 if wd <= wu], True),
     "runs": ([(w, w, l) for l in (2, 3, 4, 5, 6, 8, 10, 12) for w in W], True),
     "single": ([(w, w, 1) for w in W], True)}
res = dict(p=p, lam=lam, dstar=dstar, a=a, h=h)
r = sim(1e9, 1e9, 0, dstar, 1.0, R=40000, seed=18); r0 = sim(1e9, 1e9, 0, 0, 1.0, R=40000, seed=17)
res["fixed"] = dict(ATS=float(r["ATS"]), ARL0=float(r0["ARL"])); print("h", h, "fixed", r["ATS"], r0["ARL"], flush=True)
for law, (g, bud) in G.items():
    rows = [x for x in (evaluate(*t, bud) for t in g) if x]; b = min(rows, key=lambda x: x["ATS"])
    edge = dict(wu_max=bool(b["wu"] >= max(t[1] for t in g) - 1e-9), wu_min=bool(b["wu"] <= min(t[1] for t in g) + 1e-9))
    c0 = sim(b["wd"], b["wu"], b["l"], 0, b["d_L"], R=40000, seed=17); c1 = sim(b["wd"], b["wu"], b["l"], dstar, b["d_L"], R=40000, seed=18)
    res[law] = dict(design=b, sw=float(c0["sw"]), ARL0=float(c0["ARL"]), ATS=float(c1["ATS"]), ATS_se=float(c1["ATS_se"]), grid_edge=edge)
    print(law, b, "MC ATS %.3f sw %.4f ARL0 %.1f" % (c1["ATS"], c0["sw"], c0["ARL"]), edge, flush=True)
json.dump(res, open(out, "w"), indent=1)
