"""Mode-aware budgeted design for p = 3: as sim_search.py, but at the design shift the short mode sees noncentrality
a * delta* and the long mode delta* (a = attenuation ratio, eq. (6)).
Usage: python3 sim_mode_aware.py <lambda> <delta*> <a> p2_lam<lambda>_d<delta*>.json   (Section 6, a = 0.82)"""
import json, sys, numpy as np
lam, dstar, a = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]); out = sys.argv[4]
h = json.load(open(f"robust_lam{lam}.json"))["h_chain"]; p, dS, c = 3, 0.1, (2 - lam) / lam
def sim(wd, wu, l, delta, dL, R=10000, seed=5):
    rng = np.random.default_rng(seed); z = np.zeros((R, p)); m = np.zeros(R, int); safe = np.full(R, l)
    act = np.ones(R, bool); rl = np.zeros(R); ts = np.zeros(R); sw = np.zeros(R)
    while act.any():
        k = np.where(act)[0]; n = len(k); e = rng.standard_normal((n, p))
        e[:, 0] += delta * np.where(m[k] == 1, a, 1.0)   # sample taken after interval chosen by current mode
        z[k] = (1 - lam) * z[k] + lam * e
        ts[k] += np.where(m[k] == 0, dL, dS); rl[k] += 1
        Q = c * (z[k] ** 2).sum(1)
        if l: safe[k] = np.where(Q < wu, safe[k] + 1, 0); nm = np.where(safe[k] >= l, 0, 1)
        else: nm = np.where(Q > wu, 1, np.where(Q < wd, 0, m[k]))
        sw[k] += nm != m[k]; m[k] = nm; act[k[Q > h]] = False
    se = lambda v: float(v.std(ddof=1) / np.sqrt(R))
    return dict(ARL=float(rl.mean()), ATS=float(ts.mean()), ATS_se=se(ts), sw=float(sw.sum() / rl.sum()), rl=rl, ts=ts)
def evaluate(wd, wu, l):
    r0 = sim(wd, wu, l, 0.0, 1.0)
    nS = (r0["rl"].sum() - r0["ts"].sum()) / (1 - dS); piL = 1 - nS / r0["rl"].sum()
    if piL <= 0.05 or r0["sw"] > 0.05: return None
    dL = (1 - dS * (1 - piL)) / piL; r1 = sim(wd, wu, l, dstar, dL, seed=6)
    return dict(wd=wd, wu=wu, l=l, d_L=dL, sw=r0["sw"], ATS=r1["ATS"])
G = {"hyst": [(wd, wu, 0) for wu in np.arange(4.0, 11.01, 0.5) for wd in [0.5, 1, 1.5, 2, 3, 4, 5, 6, 7] if wd <= wu],
     "runs": [(w, w, l) for l in (2, 3, 4, 5, 6, 8, 10, 12) for w in np.arange(4.0, 10.01, 0.5)],
     "single": [(w, w, 1) for w in np.arange(6.0, 11.01, 0.5)]}
res = dict(lam=lam, dstar=dstar, a=a, h=h)
for law, g in G.items():
    rows = [r for r in (evaluate(float(x), float(y), int(l)) for x, y, l in g) if r]
    b = min(rows, key=lambda r: r["ATS"])
    c0 = sim(b["wd"], b["wu"], b["l"], 0.0, b["d_L"], R=40000, seed=17); c1 = sim(b["wd"], b["wu"], b["l"], dstar, b["d_L"], R=40000, seed=18)
    res[law] = dict(design=b, sw=c0["sw"], ARL0=c0["ARL"], ATS=c1["ATS"], ATS_se=c1["ATS_se"])
    print(law, b, "MC ATS %.3f sw %.4f ARL0 %.1f" % (c1["ATS"], c0["sw"], c0["ARL"]), flush=True)
json.dump(res, open(out, "w"), indent=1)
