"""Flotation plant evaluation at the coarser scale: fixed chart every 16 h, adaptive d_S = 4 h. Designs: naive
(plant_design.json) and mode-aware (plant_design_aware16.json). Held-out 2,448 h; shifts delta in {1, 2} in eight random
directions added to windows of 304 h starting every 48 h (onset 96 h + 0-15 h; cap 192 h). Intervals from a circular
block bootstrap over blocks of seven consecutive windows; Holm within each delta and design set.
Output: plant_eval16_block.json"""
import json, sys, numpy as np
src = open("flot_evaluate.py").read().split("rng = np.random.default_rng(2026)")[0]; exec(src)
SC = 4
WK = {k: Wk(k) for k in range(1, 80)}
def run4(Y, s, h, rng):
    z = np.zeros(p); m = 0; safe = s["l"]; t = 0; prev = None; al = []; n = sw = 0
    while t < len(Y):
        if prev is not None:
            Ak, W = WK[min(t - prev, 79)]; e = W @ (Y[t] - Ak @ Y[prev]); z = (1 - lam) * z + lam * e; n += 1; Q = c * z @ z
            if s["l"]: safe = safe + 1 if Q < s["wu"] else 0; nm = 0 if safe >= s["l"] else 1
            else: nm = 1 if Q > s["wu"] else (0 if Q < s["wd"] else m)
            sw += nm != m; m = nm
            if Q > h: al.append(t); z[:] = 0; m = 0; safe = s["l"]
        prev = t; dl = 4 * SC * s["dL"]; step = SC if m == 1 else int(np.floor(dl) + (rng.random() < dl - np.floor(dl)))
        t += max(step, 1)
    return al, n, sw
out = {}
for tag, fn in (("naive", "plant_design.json"), ("aware", "plant_design_aware16.json")):
    Dd = json.load(open(fn)); S = {"fixed": dict(wd=1e9, wu=1e9, l=0, dL=1.0)}
    for k in ("VSI", "hyst", "runs", "single"):
        d = Dd[k]["design"]; S[k] = dict(wd=d["wd"], wu=d["wu"], l=d["l"], dL=d["d_L"])
    rng = np.random.default_rng(2026); Yh = (Z - mu)[N1:]; o = {"designs": S, "heldout": {}}
    for k, s in S.items():
        al, n, sw = run4(Yh, s, H, np.random.default_rng(11))
        o["heldout"][k] = dict(alarms_per_1000h=1000 * len(al) / len(Yh), mean_interval_h=len(Yh) / n, sw_per_sample=sw / n)
    WIN, ON, CAP = 304, 96, 192; starts = list(range(0, len(Yh) - WIN - 16, 48)); ND = 8
    U = rng.integers(0, 16, (len(starts), ND)); DIR = rng.standard_normal((len(starts), ND, p)); DIR /= np.linalg.norm(DIR, axis=2, keepdims=True)
    for delta in (1.0, 2.0):
        Dl = {}
        for k, s in S.items():
            dl = np.full((len(starts), ND), float(CAP)); r3 = np.random.default_rng(99)
            for i, st in enumerate(starts):
                for r in range(ND):
                    seg = Yh[st + U[i, r]: st + U[i, r] + WIN].copy(); seg[ON:] += delta * (LS @ DIR[i, r])
                    a = [t for t in run4(seg, s, H, r3)[0] if t >= ON]
                    if a: dl[i, r] = min(a[0] - ON, CAP)
            Dl[k] = dl
        cmp = {}; nW = len(starts); BL = 7; nb = int(np.ceil(nW / BL))
        bst = rng.integers(0, nW, (5000, nb)); idx = ((bst[:, :, None] + np.arange(BL)) % nW).reshape(5000, -1)[:, :nW]
        for a_, b_ in [(k, "fixed") for k in ("VSI", "hyst", "runs", "single")] + [("hyst", "runs"), ("hyst", "single")]:
            x, y = Dl[a_].mean(1), Dl[b_].mean(1); ta = (x - y).mean(); bs = x[idx].mean(1) - y[idx].mean(1)
            dxy = x - y; Sg = rng.random((20000, nb)) < .5; sgn = np.where(np.repeat(Sg, BL, axis=1)[:, :nW], -1, 1); dd = (sgn * dxy).mean(1)
            cmp[f"{a_}|{b_}"] = dict(pct=float(100 * ta / y.mean()), ci_pct=(100 * np.percentile(bs / y[idx].mean(1), [2.5, 97.5])).tolist(),
                                    p=float((np.sum(np.abs(dd) >= abs(ta) - 1e-12) + 1) / 20001))
        ks = list(cmp); pv = np.array([cmp[k]["p"] for k in ks]); oo = np.argsort(pv); run_ = 0
        for rr, i in enumerate(oo): run_ = max(run_, min(1, (len(pv) - rr) * pv[i])); cmp[ks[i]]["p_holm"] = float(run_)
        o[str(delta)] = dict(delays={k: v.tolist() for k, v in Dl.items()}, mean_delay_h={k: float(v.mean()) for k, v in Dl.items()}, compare=cmp, n_windows=len(starts), n_dirs=ND)
        print(tag, delta, {k: round(float(v.mean()), 1) for k, v in Dl.items()}, flush=True)
        for k, v in cmp.items(): print("   ", k, "%.1f%% [%.1f, %.1f] holm %.4f" % (v["pct"], *v["ci_pct"], v["p_holm"]))
    print(tag, {k: {a: round(b, 3) for a, b in v.items()} for k, v in o["heldout"].items()}, flush=True)
    out[tag] = o
json.dump(out, open("plant_eval16_block.json", "w"), indent=1)
