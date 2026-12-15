# Switching-Constrained Adaptive Sampling for Compositional Process Monitoring under Serial Correlation

Code for the paper "Switching-Constrained Adaptive Sampling for Compositional Process Monitoring under Serial Correlation" by M. Imran, Z. He and F. S. Zaidi.

The code covers four parts of the paper:
- designing adaptive ILR-MEWMA charts under a switching budget (Markov chain and Monte Carlo);
- the Tennessee Eastman evaluation;
- the flotation-plant case;
- the replay of logged upsets in a pilot batch distillation column.

## Layout

```
code/            Python scripts. Run them from inside this folder; outputs (JSON, PKL) are written here.
data/            Input data, obtained or generated as described below (see data/README.md).
tep_simulator/   Modified main program of the Tennessee Eastman simulator (temain_run.f).
requirements.txt Python packages.
```

## Installation

Python 3.13 was used.

```
pip install -r requirements.txt
```

For the Tennessee Eastman data you also need a Fortran compiler (gfortran 13 was used). You also need `teprob.f` from the closed-loop Tennessee Eastman code of Russell, Chiang and Braatz, which is distributed with the data sets of Chiang et al. (2000). `tep_simulator/temain_run.f` is that distribution's main program. The only change is that it reads the random seed, fault index, run length and fault onset time from standard input. Its original copyright notice is kept.

```
cd tep_simulator
gfortran -O2 temain_run.f teprob.f -o tesim
```

## Data

| Data | How to obtain | Used by |
|---|---|---|
| Tennessee Eastman, three analysers | `python3 tep_generate.py` → `data/tep/` | `tep_*.py` except `tep_ablation.py` |
| Tennessee Eastman, purge analyser | `python3 tep_generate_purge.py` → `data/tep_purge/` | `tep_ablation.py` |
| Flotation plant | Download the record of Pu (2020), Mendeley Data, doi:10.17632/2vsrjbtfp5.1, extract the CSV, then `python3 flot_prepare.py <csv>` → `data/flot_hourly.csv` | `flot_*.py` |
| Batch distillation | Download Arweiler et al. (2025), Zenodo, doi:10.5281/zenodo.17395544 (CC BY 4.0). Extract `00_Timeseries_Label_Anomaly_Metadata/` and `08_NMR_Composition/tabular/` into `data/Batch_Distillation_Plant_M-202210/` | `dist_*.py` |

The simulation scripts need no external data.

## Scripts and the paper content they produce

Run the scripts in the order listed. The files named in the "Inputs" column must already be in `code/`.

### Simulation (Sections 3–6)

| Script | Command | Produces | Paper |
|---|---|---|---|
| `chain_design.py` | `python3 chain_design.py` | `design_results.json` | Figure 2 frontier (via `figure2_frontier.py`) |
| `chain_limits.py` | `python3 chain_limits.py 0.2` and `python3 chain_limits.py 0.1` | `robust_lam<λ>.json` (control limit h) | Section 5; input of all simulation scripts |
| `sim_runs_rule.py` | `python3 sim_runs_rule.py <λ> <δ*>` for λ ∈ {0.1, 0.2}, δ* ∈ {0.5, 1} | `runsrule_lam<λ>_d<δ*>.json` | Table 2 (unconstrained runs rule), Figure 2 |
| `sim_search.py` | `python3 sim_search.py <λ> <δ*> wide_lam<λ>_d<δ*>.json` | budgeted designs | Table 2 |
| `sim_search_extended.py` | `python3 sim_search_extended.py <λ> <δ*> wide2_lam<λ>_d<δ*>.json runs\|hyst` | grid extensions | Table 2 |
| `sim_steady_state.py` | `python3 sim_steady_state.py ssats_results.json` | steady-state ATS (unconstrained schemes) | Table 2 |
| `sim_table2.py` | `python3 sim_table2.py ssats2_results.json` | Table 2 summary | Table 2 |
| `sim_common_paths.py` | `python3 sim_common_paths.py sim_extra.json` | common-path comparisons, shift-size dependence, t5 limits | Section 6 (RQ2, robustness) |
| `sim_t5_retune.py` | `python3 sim_t5_retune.py sim_t5_retune.json` | t5 designs | Section 6 (robustness) |
| `sim_search_sensitivity.py` | `python3 sim_search_sensitivity.py 0.2 1.0 sens_wide_dS0.05.json 0.05`; `… sens_wide_dS0.2.json 0.2`; `… sens_wide_ARL378.json 0.1 13.390822266844324` | sensitivity designs | Section 6 (robustness) |
| `sim_estimated_parameters.py` | `python3 sim_estimated_parameters.py estim2_results.json` | Phase I estimation effects | Section 6 |
| `sim_phase1_scaling.py` | `python3 sim_phase1_scaling.py` | `estim_remedy2.json` | Section 6 |
| `sim_mode_aware.py` | `python3 sim_mode_aware.py 0.2 1 0.82 p2_lam0.2_d1.json` | mode-aware design, p = 3 | Section 6 |
| `sim_design_general.py` | `python3 sim_design_general.py 5 0.2 1 1 p5_l0.2_d1.json`; `… 5 0.1 1 1 p5_l0.1_d1.json`; `… 5 0.2 1 0.82 p5aw_l0.2_d1.json`; `… 3 <λ> <δ*> 0.82 aw_l<λ>_d<δ*>.json` | p = 5 and mode-aware designs | Section 6 |
| `figure2_frontier.py` | `python3 figure2_frontier.py` | `fig2_data.json` | Figure 2 |

The limit h = 13.390822266844324 for the in-control-ARL sensitivity case is the value of `chain_design.calibrate_h` for a target ARL of 370 on the 41 × 27 grid. With this limit the simulated in-control ARL is about 378.

### Tennessee Eastman (Sections 5–6)

| Script | Command | Produces | Paper |
|---|---|---|---|
| `tep_ablation.py` | `python3 tep_ablation.py` | `tep_multirun_results.json` | Table 3 |
| `tep_single_threshold_budget.py` | `python3 tep_single_threshold_budget.py tep_vsib_retune.json` | single threshold within the budget (w = 8.5) | Section 5 |
| `tep_tune_label_free.py` | `python3 tep_tune_label_free.py hyst tune_lf_hyst.json`; `… runs tune_lf_runs.json` | label-free settings | Section 5, Table 5 |
| `tep_tune_label_free_ext.py` | `python3 tep_tune_label_free_ext.py hyst tune_lf_hyst_ext.json` | grid extension | Section 5 |
| `tep_tune_oracle.py` | `python3 tep_tune_oracle.py hyst retune_phase_hyst.json`; `OBJ=max python3 tep_tune_oracle.py hyst retune_max_hyst.json` (likewise `runs`) | oracle settings | Table 5 |
| `tep_evaluate.py` | `python3 tep_evaluate.py tep_final3.json`; `ALT=1 … tep_final2_alt.json`; `CAL100=1 … tep_final3_cal100.json` | delays, calibration, comparisons | Figure 3, Tables 4–5, Section 6 |
| `figure3_data.py` | `python3 figure3_data.py` | `fig3_data.json` | Figure 3 |
| `tep_design_limit_check.py` | `python3 tep_design_limit_check.py tep_phaseI_only.json` | design limit without recalibration | Section 6 (RQ3) |
| `tep_residual_check.py` | `python3 tep_residual_check.py tep_varcheck.json` | order-free residual check | Section 6 (RQ3) |
| `tep_matched_calibration.py` | `python3 tep_matched_calibration.py tep_famatch.json` | calibration on all in-control runs | input of `tep_diagnostics.py` |
| `tep_diagnostics.py` | `python3 tep_diagnostics.py tep_famatch.json tep_diag.json` | VAR order, Ljung–Box, fault noncentralities | Section 6 |
| `tep_injected_shifts.py` | `python3 tep_injected_shifts.py tep_final3.json tep_smallshift2.json` | injected shifts | Table 6 |
| `tep_injected_shifts_summary.py` | `python3 tep_injected_shifts_summary.py tep_smallshift2.json tep_final3.json tep_smallshift_extra.json` | residual noncentralities, Kaplan–Meier summary | Section 6 |
| `tep_injected_shifts_repeat.py` | `python3 tep_injected_shifts_repeat.py tep_final3.json p2_power.json` | repeat with four directions | Section 6, Abstract |
| `tep_permutation_pvalues.py` | `python3 tep_permutation_pvalues.py` | `tep_perm_current.json` | input of `global_holm.py` |

`tep_charts.py` is the shared module for the three-analyser scripts.

### Flotation plant (Sections 5–6)

| Script | Produces | Paper |
|---|---|---|
| `flot_prepare.py` | `../data/flot_hourly.csv` | Section 5 |
| `flot_design.py` | `plant_design.json` (naive designs) | Section 6 |
| `flot_design_aware.py` | `plant_design_aware.json` | Section 6 |
| `flot_design_aware_coarse.py` | `plant_design_aware16.json` | Section 6 |
| `flot_evaluate.py` | `plant_eval.json` | Section 6 |
| `flot_evaluate_aware.py` | `plant_eval_aware.json` | Section 6 |
| `flot_evaluate_coarse.py` | `plant_eval16_block.json` | Section 6 |
| `flot_baseline_t2.py` | `plant_t2.json` | Section 6 |
| `flot_baseline_mcusum.py` | `plant_mcusum_dirs.json` | Section 6 |
| `flot_attenuation_bootstrap.py` | `plant_boot_ratio.json` | Section 6 |

### Batch distillation (Sections 5–6)

Run in this order: `dist_inventory.py` → `dist_prepare.py` → `dist_residual_model.py` → `dist_design_aware.py` → `dist_replay.py` → `dist_replay_calibrated.py`.

- `dist_design_aware.py` and `dist_replay.py` need `flot_design.py` and `plant_design.json`.
- The outputs are `inventory.pkl`, `bd_runs.pkl`, `bd_model.json`, `bd_design_aware.json`, `bd_eval.json` and `bd_eval_cal.json`.

### Multiplicity (Section 7)

`python3 global_holm.py` writes `global_holm.json`: Holm's adjustment over all 263 process comparisons.

## Reproducibility

Random seeds are fixed inside each script.

Figure 3 intervals: the medians are reproduced exactly. The bootstrap interval ends agree with the published figure or differ by at most one 3-min sampling step (0.05 h), because the resampling stream used for the figure was not recorded.

## Licence

The Python code is released under the MIT licence (see `LICENSE`). `tep_simulator/temain_run.f` is a modified version of third-party code and keeps its original copyright notice and terms.

## Citation

Please cite the paper (reference to be added on publication) and the data sources:
- Pu (2020), doi:10.17632/2vsrjbtfp5.1;
- Arweiler et al. (2025), doi:10.5281/zenodo.17395544;
- Chiang, Russell and Braatz (2000) and Downs and Vogel (1993), for the Tennessee Eastman simulator.
