"""Design summary of Table 2: for each law the budgeted design with the lowest Monte Carlo ATS in the searched grids
(sim_search.py, sim_search_extended.py), with zero-state ATS, switching rate, in-control ATS and steady-state ATS.
Usage: python3 sim_table2.py ssats2_results.json"""
import json, sys, os, numpy as np
from sim_steady_state import sim
out = []
for lam in ("0.2", "0.1"):
    h = json.load(open(f"robust_lam{lam}.json"))["h_chain"]
    for ds in ("0.5", "1.0"):
        W = json.load(open(f"wide_lam{lam}_d{ds}.json")); f2 = f"wide2_lam{lam}_d{ds}.json"; W2 = json.load(open(f2)) if os.path.exists(f2) else {}
        cand = {"Hysteresis, budget": [W["hyst"].get("overall")] + ([W2["hyst"]["overall"]] if "hyst" in W2 else []),
                "Runs rule, budget": [W["runs"].get("overall")] + ([W2["runs"]["overall"]] if "runs" in W2 else []),
                "VSI, budget": [W["runs"].get("l1_VSI")]}
        for name, cs in cand.items():
            c = min([x for x in cs if x], key=lambda x: x["normal"]["OC"]["ATS"]); d = c["design"]
            a, se = sim(float(lam), h, d["wd"], d["wu"], d["d_L"], d["l"], float(ds), 11)
            out.append(dict(lam=float(lam), dstar=float(ds), scheme=name, design=d, rho0=c["normal"]["IC"]["sw"], ARL0=c["normal"]["IC"]["ARL"],
                            ATS0=c["normal"]["IC"]["ATS"], ATS=c["normal"]["OC"]["ATS"], ATS_se=c["normal"]["OC"]["ATS_se"], SSATS=a, SSATS_se=se,
                            t5_ARL0=c["t5"]["IC"]["ARL"], t5_ATS=c["t5"]["OC"]["ATS"], t5_sw=c["t5"]["IC"]["sw"]))
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[-1].items() if k != "design"}, d["wd"], d["wu"], d["l"], flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1, default=float)
