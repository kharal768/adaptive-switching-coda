"""Data for Figure 2 (detection speed against switching, lambda = 0.2, delta* = 1).
Frontier: for each in-control switching rate in the chain grid of chain_design.py, the lowest hysteresis ATS attainable
at or below that rate. Markers: Monte Carlo zero-state ATS of the fixed chart, unconstrained VSI and runs rule
(robust_lam0.2.json, runsrule_lam0.2_d1.0.json) and of the budgeted designs (ssats2_results.json, sim_extra.json).
Inputs: design_results.json, robust_lam0.2.json, runsrule_lam0.2_d1.0.json, ssats2_results.json, sim_extra.json. Output: fig2_data.json"""
import json
G = json.load(open("design_results.json"))["grid"]
front, best = [], float("inf")
for r in sorted(G, key=lambda r: r["sw_rate_IC"]):
    if r["ATS1"] < best:
        best = r["ATS1"]; front.append([r["sw_rate_IC"], best])
rb = json.load(open("robust_lam0.2.json"))["designs"]; rr = json.load(open("runsrule_lam0.2_d1.0.json"))["confirmed"]["unconstrained"]
S = {r["scheme"]: r for r in json.load(open("ssats2_results.json")) if r["lam"] == 0.2 and r["dstar"] == 1.0}
mc = {"Fixed": [0.0, rb["dstar1.0_fixed"]["mc"]["ATS"]],
      "VSI": [rb["dstar1.0_cap1.0"]["mc"]["delta0.0"]["sw_rate"], rb["dstar1.0_cap1.0"]["mc"]["delta1.0"]["ATS"]],
      "Runs": [rr["sw_IC"], rr["ATS"]]}
mc.update({k: [v["rho0"], v["ATS"]] for k, v in S.items()})
# the single-threshold marker uses the switching rate of its common-path run (sim_common_paths.py)
mc["VSI, budget"][0] = json.load(open("sim_extra.json"))["lam0.2_d1.0"]["vsi_rho"]
json.dump(dict(front=front, mc=mc), open("fig2_data.json", "w"), indent=1)
print(len(front), "frontier points;", {k: [round(x, 4) for x in v] for k, v in mc.items()})
