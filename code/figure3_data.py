"""Data for Figure 3: plant-level median delay of each scheme for the nine faults detected in all runs, with 95%
percentile bootstrap intervals (5,000 resamples of the 50 held-out fault runs).
Input: tep_final3.json (tep_evaluate.py). Output: fig3_data.json
The medians reproduce the published figure exactly. The resampling stream used for the published intervals was not
recorded; with the seed below the interval ends agree with the figure or differ by one 3-min sampling step."""
import json, numpy as np
T = json.load(open("tep_final3.json")); DET = ["1", "2", "5", "6", "7", "8", "12", "13", "18"]
idx = np.random.default_rng(5).integers(0, 50, (5000, 50)); out = {}
for k in ("fixed", "VSI", "VSI_b2", "runs_sim", "hyst_sim"):
    out[k] = {}
    for f in DET:
        x = np.array(T[k]["delays"][f]); m = np.median(x[idx], 1)
        out[k][f] = [float(np.median(x))] + np.percentile(m, [2.5, 97.5]).tolist()
json.dump(out, open("fig3_data.json", "w"), indent=1)
