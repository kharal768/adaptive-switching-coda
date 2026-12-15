"""Steady-state ATS by Monte Carlo: in-control operation until tau = 100 (false alarms reset z and mode), then a
sustained shift starts inside a sampling interval; SSATS is the mean time from tau to the first alarm.
Function sim() is imported by sim_table2.py."""
import json, sys, numpy as np
P, DS, TAU, R = 3, 0.1, 100.0, 40000

def sim(lam, h, wd, wu, dL, l, delta, seed, dS=DS):
    rng = np.random.default_rng(seed); c = (2 - lam) / lam; d = np.array([dL, dS])
    z = np.zeros((R, P)); m = np.zeros(R, int); safe = np.full(R, l); t = np.zeros(R)
    act = np.ones(R, bool); ts = np.full(R, np.nan); sh = np.zeros(P); sh[0] = delta
    while act.any():
        k = np.where(act)[0]
        t[k] += d[m[k]]; post = t[k] > TAU
        e = rng.standard_normal((len(k), P)); e[post] += sh
        z[k] = (1 - lam) * z[k] + lam * e; Q = c * (z[k] ** 2).sum(1)
        if l:
            safe[k] = np.where(Q < wu, safe[k] + 1, 0); m[k] = np.where(safe[k] >= l, 0, 1)
        else:
            m[k] = np.where(Q > wu, 1, np.where(Q < wd, 0, m[k]))
        al = Q > h
        warm = k[al & ~post]; z[warm] = 0; m[warm] = 0; safe[warm] = l
        done = k[al & post]; ts[done] = t[done] - TAU; act[done] = False
    return ts.mean(), ts.std(ddof=1) / np.sqrt(R)

if __name__ == "__main__":
    out = []
    for lam in ("0.2", "0.1"):
        rb = json.load(open(f"robust_lam{lam}.json")); h = rb["h_chain"]
        for ds in ("0.5", "1.0"):
            rr = json.load(open(f"runsrule_lam{lam}_d{ds}.json"))["confirmed"]
            vsi = rb["designs"][f"dstar{ds}_cap1.0"]["chain"]; hy = rb["designs"][f"dstar{ds}_cap0.05"]["chain"]
            sch = {"Fixed": (1e9, 1e9, 1.0, 0), "VSI": (vsi["wd"], vsi["wu"], vsi["d_L"], 0),
                   "Runs rule": (rr["unconstrained"]["design"]["w"],) * 2 + (rr["unconstrained"]["design"]["d_L"], rr["unconstrained"]["design"]["l"]),
                   "Runs rule, budget": (rr["cap0.05"]["design"]["w"],) * 2 + (rr["cap0.05"]["design"]["d_L"], rr["cap0.05"]["design"]["l"]),
                   "Hysteresis, budget": (hy["wd"], hy["wu"], hy["d_L"], 0)}
            for name, (wd, wu, dL, l) in sch.items():
                a, se = sim(float(lam), h, wd, wu, dL, l, float(ds), 11, dS=1.0 if name == "Fixed" else DS)
                out.append(dict(lam=float(lam), dstar=float(ds), scheme=name, wd=wd, wu=wu, dL=dL, l=l, SSATS=a, se=se))
                print(out[-1], flush=True)
    json.dump(out, open(sys.argv[1], "w"), indent=1)
