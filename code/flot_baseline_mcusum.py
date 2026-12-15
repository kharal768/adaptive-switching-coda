"""(a) Spread of the short/long noncentrality ratio over random shift directions (plant VAR(1), k = 1 h vs 4 h).
(b) Crosier MCUSUM (k = 0.5) on the k-step residual, fixed 4-h sampling, limit for in-control ARL 125 samples, on the
windows of flot_evaluate.py; compared with the fixed MEWMA chart. Output: plant_mcusum_dirs.json"""
import json, numpy as np
src = open("flot_evaluate.py").read().split("rng = np.random.default_rng(2026)")[0]; exec(src)
r = np.random.default_rng(1); U = r.standard_normal((20000, 2)); U /= np.linalg.norm(U, axis=1, keepdims=True)
def nc(k):
    Ak, W = WK[k]; return np.linalg.norm((W @ (np.eye(2) - Ak) @ (LS @ U.T)).T, axis=1)
ratio = nc(1) / nc(4); out = dict(ratio_mean=float(nc(1).mean() / nc(4).mean()), ratio_q=np.percentile(ratio, [5, 50, 95]).tolist())
print(out)
K = 0.5
def mcusum_rl(hh, R, seed):
    g = np.random.default_rng(seed); s = np.zeros((R, 2)); rl = np.zeros(R); act = np.ones(R, bool)
    while act.any():
        k = np.where(act)[0]; v = s[k] + g.standard_normal((len(k), 2)); C = np.linalg.norm(v, axis=1)
        s[k] = np.where((C > K)[:, None], v * (1 - K / np.maximum(C, 1e-12))[:, None], 0); rl[k] += 1
        act[k[np.linalg.norm(s[k], axis=1) > hh]] = False
    return rl.mean()
lo, hi = 1.0, 10.0
for _ in range(25):
    m = (lo + hi) / 2
    if mcusum_rl(m, 20000, 3) < 125: lo = m
    else: hi = m
hM = (lo + hi) / 2; out["h_mcusum"] = hM; out["ARL0_check"] = mcusum_rl(hM, 100000, 4); print("h", hM, out["ARL0_check"])
def run_mc(Y, rng):
    s = np.zeros(2); t = 4 + 0; prev = 0; al = []
    t = 0; prev = None
    while t < len(Y):
        if prev is not None:
            Ak, W = WK[min(t - prev, 39)]; e = W @ (Y[t] - Ak @ Y[prev]); v = s + e; C = np.linalg.norm(v)
            s = v * (1 - K / C) if C > K else np.zeros(2)
            if np.linalg.norm(s) > hM: al.append(t); s = np.zeros(2)
        prev = t; t += 4
    return al
rng = np.random.default_rng(2026); Yh = (Z - mu)[N1:]; WIN, ON, CAP = 120, 48, 72; starts = list(range(0, len(Yh) - WIN, 24)); ND = 4
Uo = rng.integers(0, 4, (len(starts), ND)); DIR = rng.standard_normal((len(starts), ND, p)); DIR /= np.linalg.norm(DIR, axis=2, keepdims=True)
PE = json.load(open("plant_eval.json")); out["heldout_alarms_per_1000h"] = 1000 * len(run_mc(Yh, rng)) / len(Yh)
for delta in (1.0, 2.0):
    dl = np.full((len(starts), ND), float(CAP)); dm = np.full((len(starts), ND), float(CAP)); r3 = np.random.default_rng(99)
    for i, st in enumerate(starts):
        for j in range(ND):
            seg = Yh[st + Uo[i, j]: st + Uo[i, j] + WIN].copy(); seg[ON:] += delta * (LS @ DIR[i, j])
            a = [t for t in run_mc(seg, r3) if t >= ON]
            if a: dl[i, j] = min(a[0] - ON, CAP)
            b = [t for t in run(seg, SCH["fixed"], H, r3)[0] if t >= ON]
            if b: dm[i, j] = min(b[0] - ON, CAP)
    x, y = dl.mean(1), dm.mean(1); idx = rng.integers(0, len(starts), (5000, len(starts))); bs = 100 * (x[idx].mean(1) / y[idx].mean(1) - 1)
    out[str(delta)] = dict(MCUSUM=float(x.mean()), MEWMA_fixed=float(y.mean()), MEWMA_check=PE["injected"][str(delta)]["mean_delay_h"]["fixed"],
                           pct=float(100 * (x.mean() / y.mean() - 1)), ci=np.percentile(bs, [2.5, 97.5]).tolist())
    print(delta, out[str(delta)], flush=True)
json.dump(out, open("plant_mcusum_dirs.json", "w"), indent=1)
