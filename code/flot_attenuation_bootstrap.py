"""Uncertainty of the mode noncentralities: moving-block bootstrap (block 48 h, 500 replicates) of the Phase I series,
VAR(1) refitted each time; delta_S, delta_L and their ratio at the 1/4-h and 4/16-h scales. Also translates one
innovation standard deviation into concentrate percentage points. Output: plant_boot_ratio.json"""
import json, numpy as np, pandas as pd
g = pd.read_csv("../data/flot_hourly.csv"); fe, si = g["% Iron Concentrate"].values, g["% Silica Concentrate"].values
X = np.c_[fe, si, 100 - fe - si]
ilr = lambda X: np.c_[np.sqrt(.5) * np.log(X[:, 0] / X[:, 1]), np.sqrt(2 / 3) * np.log(np.sqrt(X[:, 0] * X[:, 1]) / X[:, 2])]
Z = ilr(X); N1 = 1500; Y1 = Z[:N1]
def fit(Y):
    Yc = Y - Y.mean(0); A = np.linalg.lstsq(Yc[:-1], Yc[1:], rcond=None)[0].T; E = Yc[1:] - Yc[:-1] @ A.T; return A, np.cov(E.T)
r = np.random.default_rng(1); U = r.standard_normal((4000, 2)); U /= np.linalg.norm(U, axis=1, keepdims=True)
def ncs(A, S, kS, kL):
    L = np.linalg.cholesky(S); out = []
    for k in (kS, kL):
        Sk = sum(np.linalg.matrix_power(A, j) @ S @ np.linalg.matrix_power(A, j).T for j in range(k)); v, Q = np.linalg.eigh(Sk)
        W = Q @ np.diag(v ** -.5) @ Q.T; out.append(np.linalg.norm((W @ (np.eye(2) - np.linalg.matrix_power(A, k)) @ (L @ U.T)).T, axis=1).mean())
    return out
A0, S0 = fit(Y1); res = dict(point={s: ncs(A0, S0, *k) for s, k in (("1_4", (1, 4)), ("4_16", (4, 16)))})
rng = np.random.default_rng(7); B = {s: [] for s in ("1_4", "4_16")}
for b in range(500):
    st = rng.integers(0, N1 - 48, N1 // 48 + 1); Yb = np.concatenate([Y1[s:s + 48] for s in st])[:N1]
    A, S = fit(Yb)
    if np.max(np.abs(np.linalg.eigvals(A))) >= 1: continue
    for s, k in (("1_4", (1, 4)), ("4_16", (4, 16))): B[s].append(ncs(A, S, *k))
for s in B:
    a = np.array(B[s]); ratio = a[:, 0] / a[:, 1]
    res[s] = dict(dS_ci=np.percentile(a[:, 0], [2.5, 97.5]).tolist(), dL_ci=np.percentile(a[:, 1], [2.5, 97.5]).tolist(),
                  ratio=float(res["point"][s][0] / res["point"][s][1]), ratio_ci=np.percentile(ratio, [2.5, 97.5]).tolist(), n=len(a))
    print(s, res[s])
# units: shift of 1 innovation s.d. along random directions -> change in concentrate Fe and SiO2 (percentage points)
L0 = np.linalg.cholesky(S0); m = Y1.mean(0)
V = np.array([[1 / np.sqrt(2), -1 / np.sqrt(2), 0], [1 / np.sqrt(6), 1 / np.sqrt(6), -2 / np.sqrt(6)]])
def comp(z):
    c = np.exp(z @ V); return 100 * c / c.sum(-1, keepdims=True)
c0 = comp(m); dc = np.array([comp(m + L0 @ u) - c0 for u in U])
res["units"] = dict(mean_comp=c0.tolist(), mean_abs_dFe=float(np.abs(dc[:, 0]).mean()), mean_abs_dSi=float(np.abs(dc[:, 1]).mean()),
                    phaseI_sd_Fe=float(fe[:N1].std()), phaseI_sd_Si=float(si[:N1].std()))
print(res["units"])
json.dump(res, open("plant_boot_ratio.json", "w"), indent=1)
