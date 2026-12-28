# revision_round3_R2 — analyses added in revision round 3 (JOEME)

Scripts and results for the analyses requested by Reviewer 2 in round 3 (December 2026). Each script
writes one or two CSV files; the CSV files in this folder are the results quoted in the revised manuscript
and Supplementary Tables S3–S7 (run on Windows, Python packages in `requirements_r3_pc.txt`).

| Script | Reviewer point | Output |
|---|---|---|
| `r3_00_check_baseline.py` | — | reproduces the incident detection of the previous version (`r3_00_check_baseline.csv`) |
| `r3_01_episodes.py` | 1 | detection per weather episode (3-day rule) and for the wave-dominated subset (`r3_01_episodes*.csv`) |
| `r3_02_timing.py` | 2 | detection on the first reported day, ±1 day, ≥2 consecutive hours, lags (`r3_02_timing*.csv`) |
| `r3_03_index_form.py` | 3 | multiplicative and gated index forms at matched warning frequency; behaviour at thresholds (`r3_03_*.csv`) |
| `r3_04_direct_classifier.py` | 4 | persistence, climatology, logistic regression and XGBoost classifiers of DANGEROUS+ (`r3_04_*.csv`) |
| `r3_05_tails_dm.py` | 5 | errors above P95/P99; Holm-corrected Diebold–Mariano tests (`r3_05_*.csv`) |
| `r3_05b_paired_s2_s0.py` | 5 | paired moving-block bootstrap of scenarios S2 vs S0 (`r3_05b_paired_s2_s0.csv`) |
| `r3_fig_threshold_sweep.py` | 3, 4 | Fig. S2 (`r3_fig_threshold_sweep.png`) |
| `r3_common.py` | — | shared HERI functions, parameters and incident list |

## Run
From the repository root (needs `data/era5_processed/era5_titik1_tengah_selat_2010_2025.csv` or `.csv.gz`,
and for r3_05/r3_05b the rolling-origin outputs in `data/rolling_origin` and `data/predictive_heri`):

    pip install -r revision_round3_R2/requirements_r3_pc.txt
    python revision_round3_R2/run_all_r3.py

New results go to `revision_round3_R2/pc_run/` and are compared with the CSV files in this folder
(`pc_run/pc_vs_cloud.csv`). With other XGBoost or scikit-learn versions, the classifier F1 values in
`r3_04_*.csv` can differ by about 0.01; all other results are identical.
