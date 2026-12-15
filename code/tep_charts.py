"""Three-analyser Tennessee Eastman monitoring with VAR(1) k-step residual ILR-MEWMA charts (p = 3 per analyser).
Columns of ../data/tep/*.npz are XMEAS 21-41. Amalgamations: feed XMEAS 23-28 -> {A, B, C, D+E+F} (6-min analyser);
purge XMEAS 29-36 -> {A+B+C, D+E+F, G, H} (6 min); product XMEAS 37-41 -> {D+E, F, G, H} (15 min).
Provides SPEC, Model (Phase I VAR(1) fit and k-step standardisation, eq. (5)), ilr, run (one chart over one run),
ic and calibrate (h and d_L on in-control runs). Imported by the tep_*.py scripts."""
import json, numpy as np
from scipy.optimize import brentq

STEP_H = 0.05; ONSET = 160; LAM = 0.2; FA_PER_H = 1 / 600
SPEC = {"feed": dict(cols=[[2], [3], [4], [5, 6, 7]], upd=2),
        "purge": dict(cols=[[8, 9, 10], [11, 12, 13], [14], [15]], upd=2),
        "product": dict(cols=[[16, 17], [18], [19], [20]], upd=5)}


def ilr(X, cols):
    c = np.stack([X[..., cc].sum(-1) for cc in cols], -1)
    l = np.log(c / c.sum(-1, keepdims=True))
    return np.stack([0.5 * (l[..., 0] + l[..., 1]) - 0.5 * (l[..., 2] + l[..., 3]),
                     np.sqrt(.5) * (l[..., 0] - l[..., 1]), np.sqrt(.5) * (l[..., 2] - l[..., 3])], -1)


class Model:
    def __init__(self, Y, upd):
        self.upd = upd
        U = Y[:, upd - 1::upd]; self.mu = U.reshape(-1, 3).mean(0); Z = U - self.mu
        self.S = np.cov(Z.reshape(-1, 3).T)
        self.A = np.linalg.lstsq(Z[:, :-1].reshape(-1, 3), Z[:, 1:].reshape(-1, 3), rcond=None)[0].T
        self.W0 = np.linalg.cholesky(np.linalg.inv(self.S)).T; self.c = {}

    def Wk(self, k):
        if k not in self.c:
            Ak = np.linalg.matrix_power(self.A, k)
            self.c[k] = (Ak, np.linalg.cholesky(np.linalg.inv(self.S - Ak @ self.S @ Ak.T)).T)
        return self.c[k]


def run(Y, M, h, wd, wu, dL, dS, l=0):
    z = np.zeros(3); m = 0; t = 0; d = (dL, dS); al = []; n = sw = 0; prev = None; safe = l
    while True:
        t += d[m]
        if t >= len(Y): break
        y = Y[t] - M.mu
        k = 0 if prev is None else t // M.upd - prev[0] // M.upd
        if k >= 1:
            Ak, W = M.Wk(k); e = W @ (y - Ak @ prev[1])
        else:
            e = M.W0 @ y
        if prev is None or k >= 1: prev = (t, y)
        n += 1; z = (1 - LAM) * z + LAM * e; Q = (2 - LAM) / LAM * z @ z
        if Q > h: al.append(t); z = np.zeros(3)
        if l:  # runs rule (Bai-Lee type): w = wu; back to L after l consecutive Q < w
            safe = safe + 1 if Q < wu else 0; nm = 0 if safe >= l else 1
        else:
            nm = 1 if Q > wu else (0 if Q < wd else m)
        sw += nm != m; m = nm
    return al, n, sw


def ic(Ys, M, h, s):
    fa = n = sw = 0
    for Y in Ys:
        a, k, w = run(Y, M, h, **s); fa += len(a); n += k; sw += w
    hrs = sum(len(Y) for Y in Ys) * STEP_H
    return fa / hrs, hrs / n, sw / max(n, 1), fa, hrs


def calibrate(Ys, M, s):
    s = dict(s)
    for _ in range(4):
        h = brentq(lambda h: np.log(max(ic(Ys, M, h, s)[0], 1e-6)) - np.log(FA_PER_H), 6, 60, xtol=0.05)
        if s["dL"] == s["dS"]: break
        lo = max(s["dS"] + 1, 8)
        cand = {dL: abs(ic(Ys, M, h, dict(s, dL=dL))[1] - 1.0) for dL in range(lo, 61)}
        nd = min(cand, key=cand.get)
        if nd == s["dL"]: break
        s["dL"] = nd
    return h, s


if __name__ == "__main__":
    des = json.load(open("../design_results.json"))
    b05 = des["optimal_by_switch_cap"]["0.05"]; bv = des["optimal_by_switch_cap"]["1.0"]
    P = np.load("../data/tep/phaseI.npz")["X"].astype(float); IC = np.load("../data/tep/incontrol.npz")["X"].astype(float)
    F = {f: np.load(f"../data/tep/fault{f:02d}.npz")["X"].astype(float) for f in range(1, 21)}
    out = {"spec": {k: v for k, v in SPEC.items()}, "schemes": {}}
    rng = np.random.default_rng(11); B = 5000; idx = rng.integers(0, 100, (B, 100))
    import sys
    schemes = sys.argv[1:] or ["fixed", "VSI", "hyst"]
    rr = json.load(open("../runsrule_lam0.2_d1.0.json"))["confirmed"]["cap0.05"]["design"]
    for scheme in schemes:
        per_chart = {}; delays = {f: np.full((3, 100), np.inf) for f in F}
        ic_alarm_times = []
        for ci, (cname, sp) in enumerate(SPEC.items()):
            M = Model(ilr(P, sp["cols"]), sp["upd"])
            dS = sp["upd"]
            base = {"fixed": dict(wd=1e9, wu=1e9, dL=20, dS=20),
                    "VSI": dict(wd=bv["wd"], wu=bv["wu"], dL=30, dS=dS),
                    "hyst": dict(wd=b05["wd"], wu=b05["wu"], dL=24, dS=dS),
                    "runs": dict(wd=rr["w"], wu=rr["w"], dL=24, dS=dS, l=rr["l"])}[scheme]
            Yic = ilr(IC, sp["cols"])
            h, s = calibrate(Yic[:50], M, base)
            r = ic(Yic[50:], M, h, s)
            per_chart[cname] = dict(h=h, **s, FA_per_600h=r[0] * 600, mean_interval_h=r[1], switch_rate=r[2])
            ic_alarm_times.append([run(Y, M, h, **s)[0] for Y in Yic[50:]])
            for f, X in F.items():
                Yf = ilr(X, sp["cols"])
                for j, Y in enumerate(Yf):
                    p = [t for t in run(Y, M, h, **s)[0] if t >= ONSET]
                    if p: delays[f][ci, j] = (p[0] - ONSET) * STEP_H
            print(scheme, cname, {k: round(v, 3) if isinstance(v, float) else v for k, v in per_chart[cname].items()}, flush=True)
        # plant-level in-control false alarms: union of alarm times (distinct samples) per run
        fa = sum(len(set(a) | set(b) | set(c)) for a, b, c in zip(*ic_alarm_times))
        hrs = IC[50:].shape[0] * IC.shape[1] * STEP_H
        ent = dict(per_chart=per_chart, plant_FA_per_200h=fa / hrs * 200, faults={})
        for f in F:
            dplant = delays[f].min(0)
            med = np.median(dplant[idx], 1)
            ent["faults"][f"IDV{f}"] = dict(
                detect=float(np.isfinite(dplant).mean()),
                detect_ci=np.percentile(np.isfinite(dplant)[idx].mean(1), [2.5, 97.5]).tolist(),
                median=float(np.median(dplant)) if np.isfinite(np.median(dplant)) else None,
                median_ci=[float(v) if np.isfinite(v) else None for v in np.percentile(med, [2.5, 97.5])],
                first_chart=[int(np.sum(np.argmin(delays[f], 0)[np.isfinite(dplant)] == i)) for i in range(3)],
                delays=[None if not np.isfinite(v) else float(v) for v in dplant])
        out["schemes"][scheme] = ent
        print(scheme, "plant FA/200h", round(ent["plant_FA_per_200h"], 2), flush=True)
    json.dump(out, open("tep3_results.json" if len(schemes) == 3 else f"tep3_results_{'_'.join(schemes)}.json", "w"), indent=1)
    keys = list(out["schemes"])
    for f in range(1, 21):
        print(f, *[f"{out['schemes'][k]['faults'][f'IDV{f}']['detect']:.2f}/{out['schemes'][k]['faults'][f'IDV{f}']['median']}" for k in keys])
