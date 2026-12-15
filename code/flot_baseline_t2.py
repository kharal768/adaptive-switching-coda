"""Residual Hotelling T^2 chart (lambda = 1) sampling every 4 h, limit for in-control ARL 125 samples (chi-square, 2 d.f.),
on exactly the windows, directions, onsets and cap of flot_evaluate.py; compared with the fixed MEWMA chart.
Output: plant_t2.json"""
import json, numpy as np, pandas as pd
src = open("flot_evaluate.py").read(); src = src.split("rng = np.random.default_rng(2026)")[0]
exec(src)
import inspect
def run_l(Y, h, rng, lam_):
    global lam, c
    old = (lam, c); lam, c = lam_, (2 - lam_) / lam_ if lam_ < 1 else 1.0
    try: return run(Y, SCH["fixed"], h, rng)
    finally: lam, c = old
hT2 = -2 * np.log(1 / 125.0)
rng = np.random.default_rng(2026); Yh = (Z - mu)[N1:]
WIN, ON, CAP = 120, 48, 72; starts = list(range(0, len(Yh) - WIN, 24)); ND = 4
U = rng.integers(0, 4, (len(starts), ND)); DIR = rng.standard_normal((len(starts), ND, p)); DIR /= np.linalg.norm(DIR, axis=2, keepdims=True)
out = dict(h_T2=hT2)
al, n, sw = run_l(Yh, hT2, np.random.default_rng(11), 1.0); out["heldout_alarms_per_1000h"] = 1000 * len(al) / len(Yh)
PE = json.load(open("plant_eval.json"))
for delta in (1.0, 2.0):
    dl = {"T2": np.full((len(starts), ND), float(CAP)), "MEWMA": np.full((len(starts), ND), float(CAP))}
    for name, lam_, h_ in (("T2", 1.0, hT2), ("MEWMA", 0.2, H)):
        r3 = np.random.default_rng(99)
        for i, st in enumerate(starts):
            for r in range(ND):
                seg = Yh[st + U[i, r]: st + U[i, r] + WIN].copy(); seg[ON:] += delta * (LS @ DIR[i, r])
                a_ = [t for t in run_l(seg, h_, r3, lam_)[0] if t >= ON]
                if a_: dl[name][i, r] = min(a_[0] - ON, CAP)
    x, y = dl["T2"].mean(1), dl["MEWMA"].mean(1); B = 5000; idx = rng.integers(0, len(starts), (B, len(starts)))
    bs = (x[idx].mean(1) - y[idx].mean(1)) / y[idx].mean(1) * 100
    out[str(delta)] = dict(T2=float(x.mean()), MEWMA_fixed=float(y.mean()), MEWMA_check=PE["injected"][str(delta)]["mean_delay_h"]["fixed"],
                           pct=float(100 * (x.mean() / y.mean() - 1)), ci=np.percentile(bs, [2.5, 97.5]).tolist(), det_T2=float((dl["T2"] < CAP).mean()))
    print(delta, out[str(delta)], flush=True)
print("T2 held-out alarms/1000h", out["heldout_alarms_per_1000h"])
json.dump(out, open("plant_t2.json", "w"), indent=1)
