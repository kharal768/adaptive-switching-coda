"""Chain-based limits and designs for lambda in {0.1, 0.2} (p = 3, d_S = 0.1, in-control ARL 200, 41 x 27 grid).
Usage: python3 chain_limits.py <lambda>
Output: robust_lam<lambda>.json; its h_chain is the control limit used by every simulation script (Section 5)."""
import json, sys, numpy as np
from chain_design import kernels, solve, calibrate_h, mc_check
p, dS, target, n1, n2 = 3, 0.1, 200.0, 41, 27
lam = float(sys.argv[1]); out = {"lambda": lam}
h = calibrate_h(p, lam, target, n1, n2); out["h_chain"] = h; print("h", h, flush=True)
K = {d: kernels(p, lam, h, d, n1, n2) for d in (0.0, 0.5, 1.0)}
rows = []
for wu in np.arange(2.0, 9.01, 0.5):
    for wd in np.arange(0.5, wu + 1e-9, 0.5):
        r = {d: solve(p, lam, h, wd, wu, d, n1, n2, K[d]) for d in K}
        piL = r[0.0]["TL"] / r[0.0]["ARL"]
        if piL >= 1 - 1e-9 or piL <= 0.05: continue
        dL = (1 - dS * (1 - piL)) / piL
        rows.append(dict(wd=float(wd), wu=float(wu), d_L=dL, sw=r[0.0]["SW"] / r[0.0]["ARL"],
                         **{f"ATS{d}": dL * r[d]["TL"] + dS * r[d]["TS"] for d in (0.5, 1.0)}))
out["grid"] = rows
out["fixed_chain"] = {f"ATS{d}": solve(p, lam, h, h, h, d, n1, n2, K[d])["ARL"] for d in (0.5, 1.0)}
out["designs"] = {}
for ds in (0.5, 1.0):
    for cap in (1.0, 0.05):
        feas = [r for r in rows if r["sw"] <= cap]
        b = min(feas, key=lambda r: r[f"ATS{ds}"])
        mc = {f"delta{d}": mc_check(p, lam, h, b["wd"], b["wu"], b["d_L"], dS, d, R=40000, seed=17) for d in (0.0, ds)}
        out["designs"][f"dstar{ds}_cap{cap}"] = dict(chain=b, mc=mc)
        print(ds, cap, {k: round(v, 3) for k, v in b.items()}, {k: round(float(v['ATS']), 3) for k, v in mc.items()}, flush=True)
    mcf = mc_check(p, lam, h, h, h, 1.0, 1.0, ds, R=40000, seed=17)
    out["designs"][f"dstar{ds}_fixed"] = dict(chain_ATS=out["fixed_chain"][f"ATS{ds}"], mc=mcf)
    print(ds, "fixed", round(float(mcf["ATS"]), 3), flush=True)
out["mc_ARL0_fixed"] = mc_check(p, lam, h, h, h, 1.0, 1.0, 0.0, R=40000, seed=17)
json.dump(out, open(f"robust_lam{lam}.json", "w"), indent=1, default=float)
