"""Replay of the logged upsets (Section 6): sampling emulated by subsampling the one-minute NMR stream (short 1 min,
long 4 min; fixed chart every 4 min); schemes fixed, naive designs (plant_design.json) and mode-aware designs
(bd_design_aware.json) with the model-based limit. Each run replayed with 16 random phases; alarms before the onset
counted as false alarms; delay from onset to the first later alarm, capped at the end of the run; paired sign-flip
permutation against the fixed chart with Holm adjustment. Output: bd_eval.json"""
import json, pickle, numpy as np
D = pickle.load(open("bd_runs.pkl", "rb")); M = pickle.load(open("bd_model.pkl", "rb")); WK, mdr = M["WK"], M["m"]
PN, PA = json.load(open("plant_design.json")), json.load(open("bd_design_aware.json")); lam = PN["lam"]; c = (2 - lam) / lam; H = PN["h"]
SCH = {"fixed": dict(wd=1e9, wu=1e9, l=0, dL=1.0)}
for k in ("VSI", "hyst", "runs", "single"):
    d = PN[k]["design"]; SCH[k] = dict(wd=d["wd"], wu=d["wu"], l=d["l"], dL=d["d_L"])
for k in ("hyst", "runs", "single"):
    d = PA[k]["design"]; SCH["aware_" + k] = dict(wd=d["wd"], wu=d["wu"], l=d["l"], dL=d["d_L"])
def run(Z, s, rng, off):
    z = np.zeros(2); m = 0; safe = s["l"]; t = off; prev = None; al = []; n = sw = 0; ts = []
    while t < len(Z):
        if prev is not None:
            k = min(t - prev, 39); e = WK[k] @ (Z[t] - Z[prev] - (t - prev) * mdr)
            z = (1 - lam) * z + lam * e; n += 1; Q = c * z @ z
            if s["l"]: safe = safe + 1 if Q < s["wu"] else 0; nm = 0 if safe >= s["l"] else 1
            else: nm = 1 if Q > s["wu"] else (0 if Q < s["wd"] else m)
            sw += nm != m; m = nm
            if Q > H: al.append(t); z[:] = 0; m = 0; safe = s["l"]
        prev = t; dl = 4 * s["dL"]; step = 1 if m == 1 else int(np.floor(dl) + (rng.random() < dl - np.floor(dl))); t += max(step, 1)
    return al, n, sw
R = 16; out = dict(n_runs=len(D["anom"]), n_normal=len(D["normal"]), R=R, h=H, schemes=SCH)
fa = {}
for k, s in SCH.items():
    A = N = S = T = 0
    for i, nr in enumerate(D["normal"]):
        for r in range(R):
            al, n, sw = run(nr["Z"], s, np.random.default_rng(1000 * i + r), r % 4); A += len(al); N += n; S += sw; T += len(nr["Z"])
    fa[k] = dict(false_alarms_per_1000min=1000 * A / T, sw_per_sample=S / N, mean_interval_min=T / N)
out["normal_runs"] = fa
DL = {k: np.zeros(len(D["anom"])) for k in SCH}; DET = {k: np.zeros(len(D["anom"])) for k in SCH}; PRE = {k: 0 for k in SCH}; SW = {k: [0, 0] for k in SCH}
for i, a in enumerate(D["anom"]):
    cap = len(a["Z"]) - a["onset"]
    for k, s in SCH.items():
        d = []
        for r in range(R):
            al, n, sw = run(a["Z"], s, np.random.default_rng(5000 * i + r), r % 4); post = [t for t in al if t >= a["onset"]]
            PRE[k] += sum(t < a["onset"] for t in al); SW[k][0] += sw; SW[k][1] += n
            d.append(min(post[0] - a["onset"], cap) if post else cap); DET[k][i] += bool(post) / R
        DL[k][i] = np.mean(d)
rng = np.random.default_rng(2026); cmp = {}
for k in SCH:
    if k == "fixed": continue
    x, y = DL[k], DL["fixed"]; ta = (x - y).mean(); Sg = rng.random((20000, len(x))) < .5; dd = np.where(Sg, y - x, x - y).mean(1)
    bi = rng.integers(0, len(x), (5000, len(x))); bs = (x[bi].mean(1) - y[bi].mean(1)) / y[bi].mean(1)
    cmp[k] = dict(pct=float(100 * ta / y.mean()), ci_pct=(100 * np.percentile(bs, [2.5, 97.5])).tolist(), p=float((np.sum(np.abs(dd) >= abs(ta) - 1e-12) + 1) / 20001),
                  faster_runs=int((x < y - 1e-9).sum()), slower_runs=int((x > y + 1e-9).sum()))
ks = list(cmp); pv = np.array([cmp[k]["p"] for k in ks]); run_ = 0
for rr, i in enumerate(np.argsort(pv)): run_ = max(run_, min(1, (len(pv) - rr) * pv[i])); cmp[ks[i]]["p_holm"] = float(run_)
out["events"] = dict(mean_delay_min={k: float(v.mean()) for k, v in DL.items()}, detected_frac={k: float(v.mean()) for k, v in DET.items()},
                     pre_onset_alarms_per_run={k: PRE[k] / (R * len(D["anom"])) for k in SCH}, sw_per_sample={k: SW[k][0] / SW[k][1] for k in SCH},
                     compare_vs_fixed=cmp, per_run=[dict(id=a["id"], cause=a["cause"], onset_idx=a["onset"], cap=len(a["Z"]) - a["onset"],
                     **{k: float(DL[k][i]) for k in SCH}) for i, a in enumerate(D["anom"])])
print(json.dumps({k: v for k, v in out.items() if k not in ("schemes",)} | {"events": {k: v for k, v in out["events"].items() if k != "per_run"}}, indent=1))
json.dump(out, open("bd_eval.json", "w"), indent=1)
