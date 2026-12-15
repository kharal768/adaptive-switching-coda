"""Flotation plant evaluation at 1 h / 4 h (Section 6): hourly concentrate assays (Fe %, SiO2 %, remainder), 3,948 h;
two ILR balances. Phase I: first 1,500 h (VAR(1) fit, k-step residual). Held out: remaining 2,448 h. Schemes: fixed
(every 4 h), unconstrained VSI, hysteresis, runs rule, single threshold (budget 0.05), designs from plant_design.json.
Shifts of delta in {1, 2} innovation standard deviations added in four random directions to 97 held-out windows of
120 h (onset 48 h + 0-3 h); delays capped at 72 h; paired permutation tests with Holm adjustment.
Input: ../data/flot_hourly.csv (flot_prepare.py). Output: plant_eval.json"""
import json, numpy as np, pandas as pd
D = json.load(open("plant_design.json")); lam, p = D["lam"], 2; c = (2 - lam) / lam; H = D["h"]
g = pd.read_csv("../data/flot_hourly.csv"); fe, si = g["% Iron Concentrate"].values, g["% Silica Concentrate"].values
X = np.c_[fe, si, 100 - fe - si]; Z = np.c_[np.sqrt(.5) * np.log(X[:, 0] / X[:, 1]), np.sqrt(2 / 3) * np.log(np.sqrt(X[:, 0] * X[:, 1]) / X[:, 2])]
N1 = 1500; Y1 = Z[:N1]; mu = Y1.mean(0); Yc = Y1 - mu
A = np.linalg.lstsq(Yc[:-1], Yc[1:], rcond=None)[0].T; E = Yc[1:] - Yc[:-1] @ A.T; S = np.cov(E.T)
def Wk(k):
    Sk = sum(np.linalg.matrix_power(A, j) @ S @ np.linalg.matrix_power(A, j).T for j in range(k)); v, U = np.linalg.eigh(Sk)
    return np.linalg.matrix_power(A, k), U @ np.diag(v ** -.5) @ U.T
WK = {k: Wk(k) for k in range(1, 40)}; LS = np.linalg.cholesky(S)
SCH = {"fixed": dict(wd=1e9, wu=1e9, l=0, dL=1.0)}
for k in ("VSI", "hyst", "runs", "single"):
    d = D[k]["design"]; SCH[k] = dict(wd=d["wd"], wu=d["wu"], l=d["l"], dL=d["d_L"])
def run(Y, s, h, rng, start_alarm_ok=0, restart=True):
    """Y: centred ILR series (hours). Returns alarm hours, n samples, n switches, sampled hours."""
    z = np.zeros(p); m = 0; safe = s["l"]; t = 0; prev = None; al = []; n = sw = 0
    while t < len(Y):
        if prev is None: e = None
        else:
            k = t - prev; Ak, W = WK[min(k, 39)]; e = W @ (Y[t] - Ak @ Y[prev])
        if e is not None:
            z = (1 - lam) * z + lam * e; n += 1; Q = c * z @ z
            if s["l"]: safe = safe + 1 if Q < s["wu"] else 0; nm = 0 if safe >= s["l"] else 1
            else: nm = 1 if Q > s["wu"] else (0 if Q < s["wd"] else m)
            sw += nm != m; m = nm
            if Q > h:
                al.append(t)
                if not restart: return al, n, sw
                z[:] = 0; m = 0; safe = s["l"]
        prev = t; dl = 4 * s["dL"]; step = 1 if m == 1 else int(np.floor(dl) + (rng.random() < dl - np.floor(dl)))
        t += max(step, 1)
    return al, n, sw
rng = np.random.default_rng(2026); Y = Z - mu; Yh = Y[N1:]; out = dict(N_phaseI=N1, N_heldout=len(Yh), A=A.tolist(), S=S.tolist())
# Phase I recalibration of h: moving-block bootstrap of Phase I (block 48 h), target ARL0 125 samples
def arl_boot(s, h, B=60):
    L = []; r2 = np.random.default_rng(7)
    for b in range(B):
        idx = np.concatenate([np.arange(st, st + 48) for st in r2.integers(0, N1 - 48, 400)]); al, n, sw = run(Yc[idx] if False else (Y1 - mu)[idx], s, h, r2)
        L.append(n / max(len(al), 1))
    return float(np.mean(L))
res = {}
for k, s in SCH.items():
    al, n, sw = run(Yh, s, H, np.random.default_rng(11))
    res[k] = dict(alarms_per_1000h=1000 * len(al) / len(Yh), n_alarms=len(al), samples=n, mean_interval_h=len(Yh) / n, sw_per_sample=sw / n)
    print(k, {a: round(b, 4) if isinstance(b, float) else b for a, b in res[k].items()}, flush=True)
out["heldout_design_h"] = res
# injected shifts
WIN = 120; ON = 48; CAP = 72; starts = list(range(0, len(Yh) - WIN, 24)); ND = 4
U = rng.integers(0, 4, (len(starts), ND)); DIR = rng.standard_normal((len(starts), ND, p)); DIR /= np.linalg.norm(DIR, axis=2, keepdims=True)
out["injected"] = {}
for delta in (1.0, 2.0):
    Dl = {}
    for k, s in SCH.items():
        dl = np.full((len(starts), ND), float(CAP)); r3 = np.random.default_rng(99)
        for i, st in enumerate(starts):
            for r in range(ND):
                seg = Yh[st + U[i, r]: st + U[i, r] + WIN].copy(); seg[ON:] += delta * (LS @ DIR[i, r])
                al = [t for t in run(seg, s, H, r3)[0] if t >= ON]
                if al: dl[i, r] = min(al[0] - ON, CAP)
        Dl[k] = dl
    cmp = {}; B = 5000; idx = rng.integers(0, len(starts), (B, len(starts)))
    pairs = [(k, "fixed") for k in ("VSI", "hyst", "runs", "single")] + [("hyst", "runs"), ("hyst", "single")]
    for a, b in pairs:
        x, y = Dl[a].mean(1), Dl[b].mean(1); ta = (x - y).mean(); bs = x[idx].mean(1) - y[idx].mean(1)
        S_ = rng.random((20000, len(x))) < .5; dd = np.where(S_, y - x, x - y).mean(1)
        cmp[f"{a}|{b}"] = dict(pct=float(100 * ta / y.mean()), ci_pct=(100 * np.percentile(bs / y[idx].mean(1), [2.5, 97.5])).tolist(),
                               p=float((np.sum(np.abs(dd) >= abs(ta) - 1e-12) + 1) / 20001))
    ks = list(cmp); pv = np.array([cmp[k]["p"] for k in ks]); o = np.argsort(pv); run_ = 0
    for rr, i in enumerate(o): run_ = max(run_, min(1, (len(pv) - rr) * pv[i])); cmp[ks[i]]["p_holm"] = float(run_)
    out["injected"][str(delta)] = dict(mean_delay_h={k: float(v.mean()) for k, v in Dl.items()},
                                       detected_frac={k: float((v < CAP).mean()) for k, v in Dl.items()}, compare=cmp, n_windows=len(starts), n_dirs=ND)
    print("delta", delta, {k: round(float(v.mean()), 2) for k, v in Dl.items()}, flush=True)
    for k, v in cmp.items(): print("  ", k, "%.1f%% [%.1f, %.1f] holm %.4f" % (v["pct"], *v["ci_pct"], v["p_holm"]))
# residual adequacy on held-out: lag-1 autocorrelation of one-step residuals
W1 = WK[1][1]; R1 = np.array([W1 @ (Yh[t] - A @ Yh[t - 1]) for t in range(1, len(Yh))])
out["heldout_resid"] = dict(mean=R1.mean(0).tolist(), var=R1.var(0).tolist(), acf1=[float(np.corrcoef(R1[:-1, j], R1[1:, j])[0, 1]) for j in range(p)])
out["phaseI_acf1_ilr"] = [float(np.corrcoef(Y1[:-1, j], Y1[1:, j])[0, 1]) for j in range(p)]
print("resid", out["heldout_resid"], "eigA", np.abs(np.linalg.eigvals(A)))
json.dump(out, open("plant_eval.json", "w"), indent=1)
