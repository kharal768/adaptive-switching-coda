"""Scaling of h, w_d and w_u by a factor f fixed at the design stage to keep the switching budget with estimated
parameters (hysteresis (2.0, 7.5), lambda = 0.2, delta* = 1). Factors f in {1.0, ..., 1.6}; the fixed chart with h
scaled by the same f is run on the same Phase I sets, so the comparison is paired. Reports median and 90th
percentile of switching, ARL0 and ATS at delta = 1. Output: estim_remedy2.json   (Section 6)"""
import json, numpy as np
P, LAM, DS, B, R = 3, 0.2, 0.1, 200, 1000; c = (2 - LAM) / LAM
h0 = json.load(open("robust_lam0.2.json"))["h_chain"]; WD, WU, DL = 2.0, 7.5, 1.132221155209474
def chart(rng, mu, W, f, delta, fixed):
    z = np.zeros((R, P)); m = np.zeros(R, int); act = np.ones(R, bool); rl = np.zeros(R); ts = np.zeros(R); sw = np.zeros(R)
    u = rng.standard_normal((R, P)); u /= np.linalg.norm(u, axis=1, keepdims=True)
    while act.any():
        k = np.where(act)[0]; e = (rng.standard_normal((len(k), P)) + delta * u[k] - mu) @ W.T
        z[k] = (1 - LAM) * z[k] + LAM * e; rl[k] += 1; Q = c * (z[k] ** 2).sum(1)
        if fixed: ts[k] += 1.0
        else:
            ts[k] += np.where(m[k] == 0, DL, DS); nm = np.where(Q > f * WU, 1, np.where(Q < f * WD, 0, m[k])); sw[k] += nm != m[k]; m[k] = nm
        act[k[(Q > f * h0) | (rl[k] > 20000)]] = False
    return rl.mean(), sw.sum() / rl.sum(), ts.mean()
q = lambda v: [float(np.percentile(v, x)) for x in (10, 50, 90)]
out = {}
for mm in (50, 100):
    out[mm] = {}
    for f in (1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6):
        rng = np.random.default_rng(500 + mm); A = []
        for b in range(B):
            X = rng.standard_normal((mm, P)); mu = X.mean(0); W = np.linalg.cholesky(np.linalg.inv(np.cov(X.T))).T
            s = rng.integers(1 << 30)
            a0 = chart(np.random.default_rng(s), mu, W, f, 0.0, False); a1 = chart(np.random.default_rng(s + 1), mu, W, f, 1.0, False)
            f1 = chart(np.random.default_rng(s + 1), mu, W, f, 1.0, True); f0 = chart(np.random.default_rng(s), mu, W, f, 0.0, True)
            A.append((a0[0], a0[1], a1[2], f1[2], f0[0]))
        A = np.array(A); rel = 100 * (1 - A[:, 2] / A[:, 3])
        out[mm][f] = dict(ARL0_hyst=q(A[:, 0]), sw=q(A[:, 1]), ATS_hyst=q(A[:, 2]), ATS_fixed=q(A[:, 3]), ARL0_fixed=q(A[:, 4]), gain_vs_fixed_pct=q(rel))
        print(mm, f, {k: [round(x, 3) for x in v] for k, v in out[mm][f].items()}, flush=True)
json.dump(out, open("estim_remedy2.json", "w"), indent=1)
