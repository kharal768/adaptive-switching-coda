"""Markov-chain design of the adaptive ILR-MEWMA chart with a mode state.

The chart state is approximated by the two-dimensional chain of Runger and Prabhu (component along the shift and
squared norm of the orthogonal part), augmented with the sampling mode. Functions: kernels, solve (expected samples
in each mode, ARL and expected switches), calibrate_h (limit for a target in-control ARL), mc_check (Monte Carlo
confirmation). Imported by chain_limits.py.
Run as a script: hysteresis grid for lambda = 0.2, delta* = 1, p = 3 on the 61 x 40 grid.
Output: design_results.json (input to figure2_frontier.py; Figure 2)."""
import json, numpy as np
from scipy.stats import norm, chi2, ncx2
from scipy.optimize import brentq


def kernels(p, lam, h, delta, n1, n2):
    c = (2 - lam) / lam; R2 = h / c; R = np.sqrt(R2)
    g1 = 2 * R / n1; a_c = -R + g1 * (np.arange(n1) + .5); a_e = -R + g1 * np.arange(n1 + 1)
    g2 = R2 / n2; w_c = g2 * (np.arange(n2) + .5); w_e = g2 * np.arange(n2 + 1)
    Ka = np.diff(norm.cdf((a_e[None] - ((1 - lam) * a_c[:, None] + lam * delta)) / lam), axis=1)
    nc = (1 - lam) ** 2 * w_c / lam ** 2
    Kw = np.diff(ncx2.cdf(w_e[None] / lam ** 2, p - 1, nc[:, None]), axis=1)
    Qd = c * (a_c[:, None] ** 2 + w_c[None])          # destination Q
    T = np.einsum('ik,jl->ijkl', Ka, Kw) * (Qd <= h)[None, None]
    n = n1 * n2
    T = T.reshape(n, n)
    i0 = int(np.argmin(np.abs(a_c)))
    return T, Qd.ravel(), i0 * n2  # start index (a~0, w smallest)


def solve(p, lam, h, wd, wu, delta, n1, n2, K=None):
    T, Q, s0 = K if K is not None else kernels(p, lam, h, delta, n1, n2)
    n = T.shape[0]
    toS = Q > wu; toL = Q < wd; stay = ~(toS | toL)
    P = np.zeros((2 * n, 2 * n))
    # from L (block 0): dest L if not toS
    P[:n, :n] = T * (~toS)[None]; P[:n, n:] = T * toS[None]
    P[n:, n:] = T * (~toL)[None]; P[n:, :n] = T * toL[None]
    A = np.eye(2 * n) - P
    rhs = np.zeros((2 * n, 3))
    rhs[:n, 0] = 1; rhs[n:, 1] = 1                     # samples in L / S
    rhs[:n, 2] = (T * toS[None]).sum(1); rhs[n:, 2] = (T * toL[None]).sum(1)  # switch prob
    x = np.linalg.solve(A, rhs)[s0]
    return dict(TL=x[0], TS=x[1], ARL=x[0] + x[1], SW=x[2])


def calibrate_h(p, lam, target, n1, n2):
    f = lambda h: solve(p, lam, h, h, h, 0.0, n1, n2)["ARL"] - target
    return brentq(f, 5, 25, xtol=1e-4)


def mc_check(p, lam, h, wd, wu, dL, dS, delta, R=40000, seed=7):
    rng = np.random.default_rng(seed); c = (2 - lam) / lam
    z = np.zeros((R, p)); m = np.zeros(R, int); al = np.ones(R, bool)
    rl = np.zeros(R); ts = np.zeros(R); sw = np.zeros(R); d = np.array([dL, dS])
    sh = np.zeros(p); sh[0] = delta
    while al.any():
        k = np.where(al)[0]
        z[k] = (1 - lam) * z[k] + lam * (rng.standard_normal((len(k), p)) + sh)
        ts[k] += d[m[k]]; rl[k] += 1
        Q = c * (z[k] ** 2).sum(1)
        nm = np.where(Q > wu, 1, np.where(Q < wd, 0, m[k])); sw[k] += nm != m[k]; m[k] = nm
        al[k[Q > h]] = False
    se = lambda v: v.std(ddof=1) / np.sqrt(R)
    return dict(ARL=rl.mean(), ARL_se=se(rl), ATS=ts.mean(), ATS_se=se(ts), sw_rate=sw.sum() / rl.sum())


if __name__ == "__main__":
    p, lam, dS, target, dstar = 3, 0.2, 0.1, 200.0, 1.0
    out = {"settings": dict(p=p, lam=lam, d_S=dS, ARL0=target, delta_star=dstar)}
    # grid convergence of h
    hs = {}
    # precomputed calibrate_h values on each grid (about 9 min to recompute)
    hs = {"41x27": 11.91549689911874, "61x40": 11.887040558673798, "81x54": 11.898215076631871}
    out["h_by_grid"] = hs
    n1, n2 = 61, 40; h = hs["61x40"]
    mch = mc_check(p, lam, h, h, h, 1, 1, 0.0)
    out["h_mc_check"] = mch; print("MC ARL0 at h:", mch, flush=True)
    K0 = kernels(p, lam, h, 0.0, n1, n2); K1 = kernels(p, lam, h, dstar, n1, n2)
    rows = []
    for wu in np.arange(3.0, 9.01, 0.5):
        for wd in np.arange(1.0, wu + 1e-9, 0.5):
            r0 = solve(p, lam, h, wd, wu, 0.0, n1, n2, K0); r1 = solve(p, lam, h, wd, wu, dstar, n1, n2, K1)
            piL = r0["TL"] / r0["ARL"]
            if piL >= 1 - 1e-9: continue
            dL = (1 - dS * (1 - piL)) / piL
            rows.append(dict(wd=float(wd), wu=float(wu), d_L=dL, ARL0=r0["ARL"], sw_rate_IC=r0["SW"] / r0["ARL"],
                             ATS1=dL * r1["TL"] + dS * r1["TS"], ARL1=r1["ARL"]))
    out["grid"] = rows
    fixed_ats = solve(p, lam, h, h, h, dstar, n1, n2, K1)["ARL"]
    out["fixed_MEWMA_ATS1"] = fixed_ats
    best = {}
    for rho in [0.02, 0.05, 0.08, 0.12, 1.0]:
        feas = [r for r in rows if r["sw_rate_IC"] <= rho]
        if not feas:
            best[str(rho)] = None; print("rho", rho, "infeasible; min switch rate =", min(r["sw_rate_IC"] for r in rows)); continue
        b = min(feas, key=lambda r: r["ATS1"])
        best[str(rho)] = b; print("rho", rho, {k: round(v, 3) for k, v in b.items()}, flush=True)
    out["optimal_by_switch_cap"] = best
    # MC check of two optima
    for rho in ["0.05", "1.0"]:
        b = best[rho]
        out[f"mc_check_rho{rho}"] = {f"delta{dl}": mc_check(p, lam, h, b["wd"], b["wu"], b["d_L"], dS, dl) for dl in (0.0, dstar)}
        print("MC", rho, out[f"mc_check_rho{rho}"], flush=True)
    json.dump(out, open("design_results.json", "w"), indent=1)
