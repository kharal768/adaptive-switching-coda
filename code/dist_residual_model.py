"""Residual model for the distillation NMR stream: drift-corrected k-minute ILR increment
e_k(t) = W_k (y_t - y_{t-k} - k m), m the mean one-minute increment, W_k = Sigma_k^{-1/2} (pooled over the in-control
runs). Reports increment-covariance growth, residual autocorrelation and the mode noncentralities for a sustained
drift change of one innovation standard deviation per long interval.
Input: bd_runs.pkl. Outputs: bd_model.json, bd_model.pkl"""
import pickle, json, numpy as np
D = pickle.load(open("bd_runs.pkl", "rb")); NR = D["normal"]
m = np.concatenate([np.diff(n["Z"], axis=0) for n in NR]).mean(0)
def Sig(k): return np.cov(np.concatenate([n["Z"][k:] - n["Z"][:-k] - k * m for n in NR]).T)
WK = {}
for k in range(1, 40):
    v, U = np.linalg.eigh(Sig(k)); WK[k] = U @ np.diag(v ** -.5) @ U.T
S1 = Sig(1); L = np.linalg.cholesky(S1)
rng = np.random.default_rng(1); u = rng.standard_normal((4000, 2)); u /= np.linalg.norm(u, axis=1, keepdims=True); r = (L @ u.T).T / 4
N = {k: float(np.linalg.norm((k * (WK[k] @ r.T)).T, axis=1).mean()) for k in (1, 4, 16)}
# lag-1 autocorrelation of one-minute and four-minute residuals in normal runs
def acf(k):
    R = [np.array([WK[k] @ (n["Z"][t] - n["Z"][t - k] - k * m) for t in range(k, len(n["Z"]), k)]) for n in NR]
    return [float(np.mean([np.corrcoef(x[:-1, j], x[1:, j])[0, 1] for x in R if len(x) > 5])) for j in range(2)]
out = dict(m=m.tolist(), trace_ratio={k: float(np.trace(Sig(k)) / np.trace(S1)) for k in (1, 2, 4, 8, 16)},
           NS=N[1], NL=N[4], NL16=N[16], atten_S_over_L=N[1] / N[4], acf1_k1=acf(1), acf1_k4=acf(4),
           n_normal=len(NR), n_spectra=int(sum(len(n["Z"]) for n in NR)))
print(json.dumps(out, indent=1)); json.dump(out, open("bd_model.json", "w"), indent=1)
pickle.dump(dict(m=m, WK=WK, L=L), open("bd_model.pkl", "wb"))
