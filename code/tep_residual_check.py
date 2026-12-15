"""Check of the VAR(1) residual (purge chart): an order-free k-step standardisation from the Phase I empirical
autocovariances (A_k = Gamma_k Gamma_0^-1, Sigma_k = Gamma_0 - A_k Gamma_k^T). For fixed, VSI, hysteresis (2.0, 7.5)
and runs rule (7.5, l = 5): limits calibrated on in-control runs 1-50, held-out false alarms and purge-chart median
delays compared with the VAR(1) residual.
Usage: python3 tep_residual_check.py tep_varcheck.json   (Section 6, RQ3)"""
import json, sys, numpy as np
from tep_charts import SPEC, Model, ilr, run, ic, calibrate, ONSET, STEP_H
sp = SPEC["purge"]; P = np.load("../data/tep/phaseI.npz")["X"].astype(float); IC = np.load("../data/tep/incontrol.npz")["X"].astype(float)
Y0 = ilr(P, sp["cols"]); Yic = ilr(IC, sp["cols"])
class EmpModel(Model):
    def __init__(self, Y, upd):
        super().__init__(Y, upd); U = Y[:, upd - 1::upd] - self.mu; self.U = U
    def Wk(self, k):
        if k not in self.c:
            U = self.U; G0 = np.cov(U.reshape(-1, 3).T)
            X0 = np.concatenate([u[:-k] for u in U]); X1 = np.concatenate([u[k:] for u in U]); Gk = X1.T @ X0 / len(X0)
            Ak = Gk @ np.linalg.inv(G0); Sk = G0 - Ak @ Gk.T
            self.c[k] = (Ak, np.linalg.cholesky(np.linalg.inv(Sk)).T)
        return self.c[k]
U = np.random.default_rng(2027).integers(0, 60, 100)
SCH = {"fixed": dict(wd=1e9, wu=1e9, l=0, dL=20, dS=20), "VSI": dict(wd=2.5, wu=2.5, l=0, dL=24, dS=2),
       "hyst_sim": dict(wd=2.0, wu=7.5, l=0, dL=24, dS=2), "runs_sim": dict(wd=7.5, wu=7.5, l=5, dL=24, dS=2)}
out = {}
for mname, M in (("VAR1", Model(Y0, sp["upd"])), ("empirical", EmpModel(Y0, sp["upd"]))):
    out[mname] = {}
    for name, s0 in SCH.items():
        h, s = calibrate(Yic[:50], M, dict(s0)); r = ic(Yic[50:], M, h, s)
        dl = {}
        for f in (12, 13, 18):
            Yf = ilr(np.load(f"../data/tep/fault{f:02d}.npz")["X"].astype(float), sp["cols"]); dd = []
            for j in range(50, 100):
                al = [t for t in run(Yf[j][U[j]:], M, h, **s)[0] if t >= ONSET - U[j]]
                dd.append((al[0] - (ONSET - U[j])) * STEP_H if al else np.inf)
            dl[f] = float(np.median(dd))
        out[mname][name] = dict(h=h, heldout_FA_per_600h=r[0] * 600, sw=r[2], median_delay=dl)
        print(mname, name, round(h, 2), "FA/600h", round(r[0] * 600, 2), "sw", round(r[2], 3), dl, flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1, default=float)
