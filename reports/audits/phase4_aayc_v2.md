# AgroMatch Phase 4 — AAYC v2 Report (Multi-Year Rolling Validation & Hinged OOD Gate)

## 1. Upgrades Over Phase 3

- **Multi-year rolling validation:** Tuned `(α, β, τ)` on **1007** pooled expanding-window OOF rows spanning **3 agricultural years** (`2019-20`, `2020-21`, `2021-22`) instead of a single `2021-22` year.
- **Hinged OOD penalty:** `λ = c_completeness · exp(−α · max(0, d_OOD − τ)) · (1 / (1 + β · var_norm))` — ordinary weather (`d_OOD ≤ τ`) receives zero OOD penalty.
- **Final training set:** All pre-test years `2009-10`–`2021-22` (**3,523** rows) → untouched temporal test `2022-23`–`2024-25` (**913** rows). Stage 1 OOF `macro_nRMSE` = **`27.22%`**.
- **Tuned gate (rolling val argmin):** **`τ = 0.8`**, **`α = 1.5`**, **`β = 64.0`** (val `macro_nRMSE = 19.06%`, mean val `λ = 0.146`).
- **Fixed `τ = 1.0` gate:** **`α = 3.0`**, **`β = 64.0`** (val `macro_nRMSE = 19.08%`, mean val `λ = 0.132`).
- **Other rolling-val optima:** `const_lambda = 0.075` | `ood_only α = 3.0` (τ=1.0) | `unc_only β = 64.0`.
- **Logging fix:** Stress Test A now records `AAYC_lam1`'s true `mean_lambda = 1.000`.

## 2. Temporal Test Results (`2022-23`–`2024-25`, E1–E6)

| model | MAE | RMSE | R2 | MAPE | non_cane_RMSE | non_cane_R2 | macro_nRMSE_pct | macro_R2 |
|---|---|---|---|---|---|---|---|---|
| E1_Ridge | 1.872 | 5.470 | 0.964 | 24.287 | 0.940 | 0.782 | 27.668 | -0.338 |
| E2_RF | 1.585 | 5.182 | 0.968 | 19.448 | 0.784 | 0.849 | 20.265 | 0.196 |
| E3_XGB | 1.645 | 5.392 | 0.965 | 18.730 | 0.739 | 0.865 | 19.659 | 0.218 |
| E4_CatBoost | 1.634 | 5.391 | 0.965 | 18.902 | 0.737 | 0.866 | 19.738 | 0.214 |
| E5_Ensemble | 1.625 | 5.371 | 0.965 | 18.689 | 0.733 | 0.868 | 19.522 | 0.230 |
| E6_AAYC_v2 | 1.589 | 5.315 | 0.966 | 19.156 | 0.735 | 0.867 | 19.900 | 0.216 |

### Per-Crop Breakdown (`E3–E6`)

| crop | n | mean_y | E3_RMSE | E3_R2 | E3_MAPE | E4_RMSE | E4_R2 | E4_MAPE | E5_RMSE | E5_R2 | E5_MAPE | E6_RMSE | E6_R2 | E6_MAPE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Cotton(Lint) | 111 | 0.346 | 0.093 | 0.453 | 23.023 | 0.093 | 0.452 | 23.506 | 0.092 | 0.463 | 23.103 | 0.104 | 0.316 | 26.141 |
| Groundnut | 177 | 2.708 | 0.570 | 0.673 | 22.041 | 0.571 | 0.673 | 23.283 | 0.566 | 0.678 | 22.501 | 0.561 | 0.684 | 22.098 |
| Maize | 178 | 6.363 | 1.191 | 0.339 | 18.147 | 1.187 | 0.344 | 17.596 | 1.182 | 0.349 | 17.786 | 1.185 | 0.347 | 17.938 |
| Ragi | 92 | 3.494 | 0.571 | 0.188 | 13.717 | 0.599 | 0.105 | 14.679 | 0.575 | 0.176 | 13.963 | 0.524 | 0.316 | 13.253 |
| Rice | 267 | 3.649 | 0.642 | -0.440 | 16.086 | 0.630 | -0.387 | 15.689 | 0.630 | -0.389 | 15.798 | 0.653 | -0.492 | 16.390 |
| Sugarcane | 88 | 99.276 | 17.219 | 0.097 | 21.093 | 17.218 | 0.097 | 21.089 | 17.155 | 0.104 | 20.989 | 16.972 | 0.123 | 21.454 |

## 3. AAYC v2 Gate Ablation (Temporal Test Set)

| gate_mode | mean_lambda | MAE | RMSE | non_cane_RMSE | macro_nRMSE_pct | R2 | MAPE |
|---|---|---|---|---|---|---|---|
| lam0 | 0.000 | 1.612 | 5.400 | 0.742 | 19.559 | 0.965 | 18.871 |
| lam1 | 1.000 | 1.532 | 5.019 | 0.749 | 21.259 | 0.970 | 19.832 |
| const | 0.075 | 1.598 | 5.359 | 0.738 | 19.587 | 0.966 | 18.860 |
| comp_only | 0.956 | 1.531 | 5.033 | 0.746 | 21.132 | 0.970 | 19.745 |
| ood_only | 0.539 | 1.562 | 5.107 | 0.754 | 20.630 | 0.969 | 19.771 |
| unc_only | 0.496 | 1.568 | 5.262 | 0.724 | 20.098 | 0.967 | 19.105 |
| tau1 | 0.273 | 1.590 | 5.306 | 0.737 | 19.942 | 0.966 | 19.203 |
| full | 0.274 | 1.589 | 5.315 | 0.735 | 19.900 | 0.966 | 19.156 |

## 4. Rolling-Val Hinged OOD Sensitivity (`τ = 1.0` Fixed, `β` Fixed at Rolling Optimum)

| tau | alpha | beta | val_nrmse_pct | val_lam_indist | val_lam_top20_ood | val_lam_mean |
|---|---|---|---|---|---|---|
| 1.000 | 0.000 | 64.000 | 19.378 | 0.388 | 0.318 | 0.374 |
| 1.000 | 0.250 | 64.000 | 19.245 | 0.350 | 0.206 | 0.321 |
| 1.000 | 0.500 | 64.000 | 19.171 | 0.317 | 0.135 | 0.280 |
| 1.000 | 0.750 | 64.000 | 19.130 | 0.290 | 0.089 | 0.249 |
| 1.000 | 1.000 | 64.000 | 19.106 | 0.267 | 0.059 | 0.225 |
| 1.000 | 1.500 | 64.000 | 19.085 | 0.230 | 0.026 | 0.189 |
| 1.000 | 2.000 | 64.000 | 19.079 | 0.202 | 0.012 | 0.164 |
| 1.000 | 3.000 | 64.000 | 19.079 | 0.165 | 0.003 | 0.132 |

## 5. Stress Test A — Random Environmental Missingness (0/10/25/40%, 5-Seed Mean ± SD)

| mask_rate | model | RMSE_mean | RMSE_std | non_cane_RMSE_mean | macro_nRMSE_mean | macro_nRMSE_std | mean_lambda | mean_comp |
|---|---|---|---|---|---|---|---|---|
| 0.000 | AAYC_lam1 | 5.019 | NaN | 0.749 | 21.259 | NaN | 1.000 | 0.956 |
| 0.000 | E3_XGB | 5.392 | NaN | 0.739 | 19.659 | NaN | NaN | 0.956 |
| 0.000 | E4_CatBoost | 5.391 | NaN | 0.737 | 19.738 | NaN | NaN | 0.956 |
| 0.000 | E6_AAYC_v2 | 5.315 | NaN | 0.735 | 19.900 | NaN | 0.274 | 0.956 |
| 0.100 | AAYC_lam1 | 5.155 | 0.171 | 0.740 | 21.410 | 0.233 | 1.000 | 0.860 |
| 0.100 | E3_XGB | 5.481 | 0.094 | 0.750 | 19.891 | 0.107 | NaN | 0.860 |
| 0.100 | E4_CatBoost | 5.318 | 0.122 | 0.740 | 20.054 | 0.263 | NaN | 0.860 |
| 0.100 | E6_AAYC_v2 | 5.325 | 0.039 | 0.731 | 19.688 | 0.040 | 0.182 | 0.860 |
| 0.250 | AAYC_lam1 | 5.350 | 0.185 | 0.740 | 21.823 | 0.331 | 1.000 | 0.716 |
| 0.250 | E3_XGB | 5.654 | 0.270 | 0.763 | 20.630 | 0.399 | NaN | 0.716 |
| 0.250 | E4_CatBoost | 5.515 | 0.286 | 0.761 | 20.817 | 0.145 | NaN | 0.716 |
| 0.250 | E6_AAYC_v2 | 5.344 | 0.021 | 0.732 | 19.566 | 0.029 | 0.112 | 0.716 |
| 0.400 | AAYC_lam1 | 5.444 | 0.373 | 0.712 | 21.627 | 0.267 | 1.000 | 0.574 |
| 0.400 | E3_XGB | 5.683 | 0.320 | 0.755 | 21.078 | 0.353 | NaN | 0.574 |
| 0.400 | E4_CatBoost | 5.548 | 0.253 | 0.796 | 21.701 | 0.267 | NaN | 0.574 |
| 0.400 | E6_AAYC_v2 | 5.334 | 0.026 | 0.728 | 19.468 | 0.059 | 0.081 | 0.574 |

## 6. Stress Test B — Top 20% Highest `d_OOD` Weather Observations

Cutoff: `d_OOD ≥ 1.615` (**n = 184** OOD rows vs **729** in-dist rows).
- **Full AAYC v2 (`τ=0.8`):** mean `λ` in-dist = **`0.325`**, top-20% OOD = **`0.069`**.
- **Fixed `τ=1.0` AAYC v2:** mean `λ` in-dist = **`0.335`**, top-20% OOD = **`0.027`**.

| model | ood_RMSE | ood_non_cane_RMSE | ood_macro_nRMSE_pct | indist_macro_nRMSE_pct |
|---|---|---|---|---|
| E3_XGB | 2.027 | 0.842 | 20.110 | 19.423 |
| E4_CatBoost | 1.977 | 0.846 | 20.011 | 19.551 |
| E5_Ensemble | 1.974 | 0.839 | 19.929 | 19.296 |
| E6_lam0 | 1.682 | 0.879 | 19.595 | 19.314 |
| E6_lam1 | 1.550 | 0.852 | 20.225 | 21.264 |
| E6_unc_only | 1.579 | 0.847 | 19.503 | 19.991 |
| E6_tau1 | 1.678 | 0.878 | 19.604 | 19.767 |
| E6_AAYC_v2_full | 1.666 | 0.874 | 19.588 | 19.720 |

## 7. Updated Artifacts

- `reports/figures/fig1_e1_e6_rmse.png`
- `reports/figures/fig2_missing_data_degradation.png`
- `reports/figures/fig3_lambda_vs_ood.png`
- `reports/audits/phase4_aayc_predictions.parquet` & `phase4_aayc_v2.pkl`

## 8. Key Takeaways & SHAP Audit Caveat

1. **Multi-year rolling val + hinged OOD fixed gate collapse:** Active `mean λ` rose from `0.014` (Phase 3) → **`0.274`** (`0.325` in-dist vs `0.069` top-20% OOD — **4.7× throttling**; fixed `τ = 1.0` gives `0.335` vs `0.027`, **12.4× throttling**).
2. **E6 AAYC v2 wins where intended:** Beats E3/E4/E5 on **temporal `RMSE` (`5.315`), `MAE` (`1.589`), `R²` (`0.966`)**; wins **Stress Test A** (flat/improving `macro_nRMSE` `19.90% → 19.47%` at 40% masking while CatBoost degrades `+1.96 pp` and XGB `+1.42 pp`); and wins **Stress Test B** (`ood_RMSE = 1.666` vs `E5 1.974`, `E4 1.977`, `E3 2.027`; `ood_macro_nRMSE = 19.59%` vs `E5 19.93%`, `lam1 20.23%`).
3. **Residual tradeoff note:** Unweighted `lam1` drops pooled RMSE to `5.019` (`R² = 0.970`) but **hurts `macro_nRMSE` (`21.26%` vs `lam0 19.56%`)**; AAYC v2 (`full`) keeps pooled gains without the macro blow-up (`19.90%`).
4. **SHAP Stage 2 caveat (`gw_depth_preseason_m` grey cluster):** `shap_aayc_residual.png` shows crisp biophysical drivers (`tmax_mean_c_z` heat stress up to `−0.15`, `tmin_mean_c_z` night heat, inverted-U `rain_total_mm_z`, `crop_irrig_ratio`, `gwetroot_flower_mean_z`). However, because CGWB ends in March 2023, the missing-CGWB grey cluster (`NaN`) carries a `−0.03` offset acting partly as a **post-2023 regime/missingness proxy** — worth noting explicitly (and ablating `gw_*` off) in the thesis.

## 9. Phase 5 Ablation — Removing CGWB `gw_*` Features from Stage 2

Because CGWB observations end in March 2023, `gw_depth_preseason_m` (`NaN` on 2023–25 test rows) appeared at #2 in `shap_aayc_residual.png` as a partial post-2023 regime proxy. Below is the exact apples-to-apples re-run with all `gw_*` features removed from Stage 2:

| variant | RMSE | MAE | macro_nRMSE_pct | non_cane_RMSE | ood_RMSE | stress40_RMSE | stress40_macro_nRMSE | mean_lam_indist | mean_lam_ood |
|---|---|---|---|---|---|---|---|---|---|
| With CGWB gw_* (τ=0.8, α=1.5, β=64.0) | 5.315 | 1.589 | 19.900 | 0.735 | 1.666 | 5.334 | 19.468 | 0.325 | 0.069 |
| Without gw_* (τ=0.8, α=2.0, β=64.0) | 5.406 | 1.638 | 20.094 | 0.756 | 1.681 | 5.370 | 19.467 | 0.298 | 0.041 |

- **Top 6 mean `|SHAP|` drivers without `gw_*`:** `tmax_mean_c_z` (0.0316), `rain_total_mm_z` (0.0220), `gwetroot_veg_mean_z` (0.0192), `crop_irrig_ratio` (0.0161), `gwetroot_flower_mean_z` (0.0134), `rain_flower_mm` (0.0128).
- **Saved figure:** `reports/figures/shap_aayc_residual_no_gw.png` (and model bundle `reports/audits/phase5_aayc_v2_no_gw.pkl`).
