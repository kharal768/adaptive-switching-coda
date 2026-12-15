"""Component ablation on the purge-gas chart (Table 3): fixed, VSI and hysteresis ILR-MEWMA, with and without the
VAR(1) k-step residual. Calibration on in-control runs 1-50 (h for one false alarm per 200 h, d_L for a mean
interval of about 1 h); held-out in-control runs 51-100. Data: ../data/tep_purge (tep_generate_purge.py).
Output: tep_multirun_results.json"""
import json, numpy as np
from scipy.optimize import brentq

STEP_H = 0.05; ONSET = 160; LAM = 0.2; TARGET_FA_PER_H = 1 / 200


def ilr4(x):
    c = np.stack([x[..., 0:3].sum(-1), x[..., 3:6].sum(-1), x[..., 6], x[..., 7]], -1)
    l = np.log(c / c.sum(-1, keepdims=True))
    return np.stack([np.sqrt(1.0) * (0.5 * (l[..., 0] + l[..., 1]) - 0.5 * (l[..., 2] + l[..., 3])),
                     np.sqrt(.5) * (l[..., 0] - l[..., 1]), np.sqrt(.5) * (l[..., 2] - l[..., 3])], -1)


class Model:
    def __init__(self, Y):  # Y: runs x steps x 3 ; use analyser updates (every 2nd step)
        U = Y[:, ::2]; self.mu = U.reshape(-1, 3).mean(0); Z = U - self.mu
        self.S = np.cov(Z.reshape(-1, 3).T)
        X0 = Z[:, :-1].reshape(-1, 3); X1 = Z[:, 1:].reshape(-1, 3)
        self.A = np.linalg.lstsq(X0, X1, rcond=None)[0].T
        self.Wraw = np.linalg.cholesky(np.linalg.inv(self.S)).T
        self.cache = {}

    def W_resid(self, k):
        if k not in self.cache:
            Ak = np.linalg.matrix_power(self.A, k); Sk = self.S - Ak @ self.S @ Ak.T
            self.cache[k] = (Ak, np.linalg.cholesky(np.linalg.inv(Sk)).T)
        return self.cache[k]


def run(Y, M, h, wd, wu, dL, dS, resid, restart=True, stop_after=None):
    """Return alarm steps, number of samples, number of switches."""
    z = np.zeros(3); m = 0; t = 0; d = (dL, dS); alarms = []; n = 0; sw = 0; prev = None
    T = len(Y)
    while True:
        t += d[m]
        if t >= T: break
        y = Y[t] - M.mu
        if resid and prev is not None:
            k = t // 2 - prev[0] // 2
            if k >= 1:
                Ak, W = M.W_resid(k); e = W @ (y - Ak @ prev[1])
            else:
                e = M.Wraw @ y  # same analyser value; fallback (does not occur when dS >= 2)
        else:
            e = M.Wraw @ y
        prev = (t, y); n += 1
        z = (1 - LAM) * z + LAM * e
        Q = (2 - LAM) / LAM * z @ z
        if Q > h:
            alarms.append(t)
            if stop_after is not None and t >= stop_after: break
            if restart: z = np.zeros(3)
        nm = 1 if Q > wu else (0 if Q < wd else m); sw += nm != m; m = nm
    return alarms, n, sw


def ic_stats(Ys, M, h, s, resid):
    fa = n = sw = 0
    for Y in Ys:
        a, k, w = run(Y, M, h, resid=resid, **s); fa += len(a); n += k; sw += w
    hours = sum(len(Y) for Y in Ys) * STEP_H
    return fa / hours, hours / n, sw / max(n, 1), fa, hours


def calibrate(Ys, M, s, resid):
    s = dict(s)
    for _ in range(4):
        f = lambda h: np.log(max(ic_stats(Ys, M, h, s, resid)[0], 1e-6)) - np.log(TARGET_FA_PER_H)
        h = brentq(f, 6, 40, xtol=0.05)
        if s["dL"] == s["dS"]: break
        cand = {}
        for dL in range(10, 41):
            cand[dL] = abs(ic_stats(Ys, M, h, dict(s, dL=dL), resid)[1] - 1.0)
        nd = min(cand, key=cand.get)
        if nd == s["dL"]: break
        s["dL"] = nd
    return h, s


if __name__ == "__main__":
    des = json.load(open("../design_results.json"))
    b05 = des["optimal_by_switch_cap"]["0.05"]; bvsi = des["optimal_by_switch_cap"]["1.0"]
    base = {"fixed": dict(wd=1e9, wu=1e9, dL=20, dS=20),
            "VSI": dict(wd=bvsi["wd"], wu=bvsi["wu"], dL=31, dS=2),
            "hyst": dict(wd=b05["wd"], wu=b05["wu"], dL=23, dS=2)}
    M = Model(ilr4(np.load("../data/tep_purge/phaseI.npz")["X"].astype(float)))
    IC = ilr4(np.load("../data/tep_purge/incontrol.npz")["X"].astype(float)); cal, test = IC[:50], IC[50:]
    res = {"phaseI_A": M.A.tolist(), "schemes": {}}
    for resid in (False, True):
        for name, s in base.items():
            key = f"{name}{'_VAR' if resid else ''}"
            h, sc = calibrate(cal, M, s, resid)
            fa_rate, mint, swr, fa, hrs = ic_stats(test, M, h, sc, resid)
            entry = dict(h=h, **{k: v for k, v in sc.items()}, test_FA_per_200h=fa_rate * 200,
                         test_mean_interval_h=mint, test_switch_rate=swr, test_FA=fa, test_hours=hrs, faults={})
            for f in range(1, 21):
                Yf = ilr4(np.load(f"../data/tep_purge/fault{f:02d}.npz")["X"].astype(float))
                delays = []; pre = 0
                for Y in Yf:
                    a, _, _ = run(Y, M, h, resid=resid, **sc)
                    pre += sum(1 for t in a if t < ONSET)
                    post = [t for t in a if t >= ONSET]
                    delays.append((post[0] - ONSET) * STEP_H if post else np.nan)
                dl = np.array(delays)
                entry["faults"][f"IDV{f}"] = dict(detect_rate=float(np.mean(~np.isnan(dl))),
                                                  median_delay_h=float(np.nanmedian(dl)) if np.any(~np.isnan(dl)) else None,
                                                  mean_delay_h=float(np.nanmean(dl)) if np.any(~np.isnan(dl)) else None,
                                                  pre_onset_alarms=int(pre))
            res["schemes"][key] = entry
            print(key, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in entry.items() if k != "faults"}, flush=True)
    json.dump(res, open("tep_multirun_results.json", "w"), indent=1)
