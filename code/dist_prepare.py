"""Batch distillation replay data: online benchtop NMR mole fractions of butan-1-ol, propan-2-ol and water, one
spectrum per minute; spectra with a missing value or a fitted fraction outside (0.005, 0.995) (failed peak fits)
dropped; closure and ILR balances. In-control runs: 'train_normal' runs without any logged event. Anomalous runs:
runs with a logged confirmed-anomaly onset and at least 20 spectra before and 10 after it.
Input: inventory.pkl. Output: bd_runs.pkl"""
import pandas as pd, numpy as np, pickle
R = pd.read_pickle("inventory.pkl"); R = R[R.sys == "butan-1-ol+propan-2-ol+water"]
base = "../data/Batch_Distillation_Plant_M-202210/"
def load(f):
    d = pd.read_csv(base + f).rename(columns={"x_Butanol":"x_butan-1-ol","x_Propanol":"x_propan-2-ol","x_Water":"x_water"}); t = pd.to_datetime(d.File.str.extract(r"(\d{8}-\d{6})")[0], format="%Y%m%d-%H%M%S")
    X = d[["x_butan-1-ol", "x_propan-2-ol", "x_water"]].values.astype(float)
    ok = np.isfinite(X).all(1) & (X > 0.005).all(1) & (X < 0.995).all(1); t = t[ok].reset_index(drop=True); X = X[ok]; X /= X.sum(1, keepdims=True)
    Z = np.c_[np.sqrt(.5) * np.log(X[:, 0] / X[:, 1]), np.sqrt(2 / 3) * np.log(np.sqrt(X[:, 0] * X[:, 1]) / X[:, 2])]
    m = (t.diff().dt.total_seconds().fillna(60) > 0); return t[m].reset_index(drop=True), Z[m.values], X[m.values]
normal, anom = [], []
for _, r in R.iterrows():
    t, Z, X = load(r.file)
    if r.ex.startswith("train_normal") and r.events == 0 and len(Z) >= 60: normal.append(dict(id=f"{r.op}/{r.ex}", t=t, Z=Z, X=X))
    elif r.events > 0 and r.pre is not None and int((t < r.onset).sum()) >= 20 and int((t >= r.onset).sum()) >= 10:
        anom.append(dict(id=f"{r.op}/{r.ex}", t=t, Z=Z, X=X, onset=int((t < r.onset).sum()), cause=r.cause, cat=r["cat"]))
print(len(normal), "normal runs,", sum(len(n["Z"]) for n in normal), "spectra;", len(anom), "anomalous runs")
gap = np.concatenate([n["t"].diff().dt.total_seconds().values[1:] for n in normal + anom]) / 60; print("spacing min quantiles", np.percentile(gap, [50, 95, 99]).round(2))
pickle.dump(dict(normal=normal, anom=anom), open("bd_runs.pkl", "wb"))
