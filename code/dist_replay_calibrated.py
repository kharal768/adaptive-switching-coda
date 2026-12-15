"""As dist_replay.py, with limits calibrated per scheme on the in-control runs (bisection to the design false-alarm
rate). Reports detection, chance-level detection, delays and paired comparisons. Output: bd_eval_cal.json"""
import json, numpy as np
src = open("dist_replay.py").read()
pre = src[:src.index("R = 16; out =")]
exec(pre)
R = 16; NR, AN = D["normal"], D["anom"]
def fa_rate(s, h):
    global H; H = h; A = T = 0
    for i, nr in enumerate(NR):
        for r in range(R):
            al, n, sw = run(nr["Z"], s, np.random.default_rng(1000 * i + r), r % 4); A += len(al); T += len(nr["Z"])
    return 1000 * A / T
target = 1000 / (125 * 4.099)
HS = {}
for k, s in SCH.items():
    lo, hi = 8.0, 30.0
    for _ in range(14):
        mid = (lo + hi) / 2
        if fa_rate(s, mid) > target: lo = mid
        else: hi = mid
    HS[k] = hi; print(k, round(hi, 2), round(fa_rate(s, hi), 2), flush=True)
out = dict(target_fa_per_1000min=target, h=HS, fa={}, det={}, chance={}, delay={}, compare={})
cap = np.array([len(a["Z"]) - a["onset"] for a in AN]); DL = {}
for k, s in SCH.items():
    H = HS[k]; out["fa"][k] = fa_rate(s, HS[k]); d = np.zeros(len(AN)); det = 0
    for i, a in enumerate(AN):
        dd = []
        for r in range(R):
            al, n, sw = run(a["Z"], s, np.random.default_rng(5000 * i + r), r % 4); post = [t for t in al if t >= a["onset"]]
            dd.append(min(post[0] - a["onset"], cap[i]) if post else cap[i]); det += bool(post)
        d[i] = np.mean(dd)
    DL[k] = d; out["det"][k] = det / (R * len(AN)); out["delay"][k] = float(d.mean())
    out["chance"][k] = float(np.mean(1 - np.exp(-out["fa"][k] / 1000 * cap)))
rng = np.random.default_rng(2026); ks = [k for k in SCH if k != "fixed"]; pv = []
for k in ks:
    x, y = DL[k], DL["fixed"]; ta = (x - y).mean(); S = rng.random((20000, len(x))) < .5; dd = np.where(S, y - x, x - y).mean(1)
    p = float((np.sum(np.abs(dd) >= abs(ta) - 1e-12) + 1) / 20001); pv.append(p); out["compare"][k] = dict(pct=float(100 * ta / y.mean()), p=p)
run_ = 0
for rr, i in enumerate(np.argsort(pv)): run_ = max(run_, min(1, (len(pv) - rr) * pv[i])); out["compare"][ks[i]]["p_holm"] = float(run_)
print(json.dumps({k: v for k, v in out.items()}, indent=1)); json.dump(out, open("bd_eval_cal.json", "w"), indent=1)
