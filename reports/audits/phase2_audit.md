# AgroMatch Phase 2 — Weather, Soil, Groundwater & Master Dataset Audit

Generated reproducibly by `fetch_phase2_weather.py` and `build_phase2.py` (Tamil Nadu only, **31 agricultural districts**, urban Chennai `568` excluded). **No ML models trained.**

## 1. Deliverable Inventory & Row Counts

| Deliverable | Rows | Columns | Coverage |
|---|---:|---:|---|
| `tn_district_centroids_31.csv` | 31 | 11 | 31 parent districts (OSM Nominatim; cross-checked vs CGWB) |
| `tn_weather_daily_nasa.parquet` | 185,845 | 16 | `2009-01-01` to `2025-05-31` × 31 dists (NASA POWER AG) |
| `tn_weather_seasonal.parquet` | 7,440 | 29 | 6 principal crops × stage windows (`2009-10`–`2024-25`) |
| `tn_shc_district_31.csv` | 31 | 30 | 31 parent districts (pooled `2023-24` + `2024-25`, **652,652** N tests) |
| `tn_cgwb_seasonal.csv` | 1,073 | 14 | `2013-01` to `2023-03` (**974** stations, 31 dists) |
| **`tn_yield_aayc_master.parquet`** | **4,436** | **83** | 6 locked crops, 31 dists, `2009-10`–`2024-25` (Cotton `2017-18` excluded) |
| **`tn_crop_reco_master.parquet`** | **2,020** | **66** | **39** crops (Coconut nuts/ha excluded), 31 dists |

## 2. NASA POWER Daily Weather Audit (`-999` → `NaN`)

| parameter | missing_days | missing_pct | min | max |
|---|---|---|---|---|
| T2M | 0 | 0.000 | 17.340 | 35.900 |
| T2M_MAX | 0 | 0.000 | 19.600 | 43.990 |
| T2M_MIN | 0 | 0.000 | 10.270 | 30.940 |
| PRECTOTCORR | 0 | 0.000 | 0.000 | 266.320 |
| RH2M | 0 | 0.000 | 23.980 | 96.490 |
| WS2M | 0 | 0.000 | 0.280 | 12.620 |
| ALLSKY_SFC_SW_DWN | 0 | 0.000 | 1.040 | 28.130 |
| GWETTOP | 0 | 0.000 | 0.120 | 1.000 |
| GWETROOT | 0 | 0.000 | 0.320 | 1.000 |

- **Centroid sanity check (OSM vs CGWB station median):** max distance = `38.7 km`, median = `11.0 km` (all 37 raw OSM districts inside TN bounding box `8.0–13.6°N, 76.2–80.4°E`).

## 3. Soil Health Card (SHC) 31-District Static Profile Audit

- Pooled raw village counts across `2023-24` + `2024-25` (**484,059** village rows → server-side exact sum **7,830,133** test-level entries across 12 nutrients, 0 unmatched LGD codes).
- District sample count range (`shc_sample_count`): min = **1,279**, max = **53,978**. Max `N_low+N_med+N_high - 1.0` rounding check = `1.11e-16`.

| feature | min | median | max | std |
|---|---|---|---|---|
| shc_n_low_pct | 0.729 | 0.997 | 1.000 | 0.049 |
| shc_p_low_pct | 0.006 | 0.176 | 0.573 | 0.125 |
| shc_k_low_pct | 0.002 | 0.058 | 0.328 | 0.100 |
| shc_oc_low_pct | 0.220 | 0.916 | 0.997 | 0.158 |
| shc_ph_acid_pct | 0.000 | 0.015 | 0.470 | 0.091 |
| shc_ph_alk_pct | 0.000 | 0.025 | 0.206 | 0.053 |
| shc_ec_saline_pct | 0.001 | 0.020 | 0.056 | 0.013 |
| shc_s_def_pct | 0.055 | 0.348 | 0.997 | 0.231 |
| shc_zn_def_pct | 0.013 | 0.367 | 0.991 | 0.239 |
| shc_fe_def_pct | 0.005 | 0.353 | 0.895 | 0.310 |
| shc_cu_def_pct | 0.000 | 0.018 | 0.114 | 0.032 |
| shc_b_def_pct | 0.000 | 0.433 | 0.931 | 0.280 |
| shc_mn_def_pct | 0.001 | 0.141 | 0.827 | 0.258 |

> **Modeling caution:** `shc_n_low_pct` has near-zero variance across Tamil Nadu (almost every district is >97% Low N!). Keep it for completeness/documentation, and expect tree models to lean on `shc_oc_low_pct`, `shc_p_low_pct`, `shc_k_low_pct`, `shc_ph_*`, and micronutrients (`Zn`, `Fe`, `B`, `S`, `Mn`).

## 4. CGWB Groundwater Audit (`2013-01-01` to `2023-03-31`)

- Raw TN rows: **61,564** → excluding urban Chennai (`568`): **61,314** → deduplicated station-date readings: **38,150** across **974** stations in **31** parent districts.
- Pre-2013 (`2009-10`–`2011-12`) and post-Mar 2023 (`2023-24`–`2024-25`) stay `NaN` with `gw_missing_flag = True` in `tn_yield_aayc_master.parquet`.
- **Leakage firewall:** `gw_anom_*_ref_2013_23_m` (station median over 2013–2023) is kept **only** in `tn_cgwb_seasonal.csv` with an explicit warning column — **excluded** from `tn_yield_aayc_master.parquet` (recompute anomalies inside training folds from `gw_depth_*_m`!).

## 5. `tn_yield_aayc_master.parquet` Breakdown & Missingness

- **Rows dropped before master:** Cotton `2017-18` = **39** rows (corrupted 1,000× drop in source).
- **Rice `season_granularity` split:** `{'seasonal_split': 703, 'annual_merged': 248}`
- **Irrigation join levels:** `{'all_season_crop_fallback': 3455, 'exact_crop_season': 921, 'unmatched': 60}`
- **`2024-25` irrigation carried forward from `2023-24`:** **286 / 287** rows flagged `irrig_is_carried_forward = True` (the sole unmatched row is `Theni 2024-25 Ragi Kharif`, which had no Ragi entry in `2023-24` LUS).
- *(All 3 zero-production Rice rows from Phase 1 were in urban Chennai `568` — removed cleanly by excluding `568`.)*

### Per-Crop Coverage & Sanity Stats

| canonical_crop_code | canonical_crop_name | n_rows | n_years | n_dists | mean_y_t_ha | min_y | max_y | irrig_cov_pct | gw_cov_pct | mean_feat_comp |
|---|---|---|---|---|---|---|---|---|---|---|
| 0101 | Rice | 951 | 16 | 31 | 3.891 | 0.002 | 6.084 | 99.474 | 52.892 | 0.959 |
| 0104 | Maize | 814 | 16 | 31 | 6.379 | 0.254 | 12.000 | 99.017 | 54.054 | 0.962 |
| 0105 | Ragi | 660 | 16 | 31 | 3.218 | 0.212 | 8.000 | 96.061 | 58.788 | 0.964 |
| 0401 | Sugarcane | 479 | 16 | 31 | 99.227 | 11.000 | 146.358 | 98.539 | 56.994 | 0.962 |
| 1001 | Groundnut | 857 | 16 | 31 | 2.760 | 0.305 | 8.507 | 99.183 | 54.259 | 0.962 |
| 1101 | Cotton(Lint) | 675 | 15 | 31 | 0.406 | 0.034 | 1.056 | 98.963 | 54.370 | 0.962 |

### Missingness Percentages (`tn_yield_aayc_master.parquet`, columns with >0% NaN)

| column | missing_count | missing_pct |
|---|---|---|
| anomaly_reason | 4435 | 99.980 |
| gw_n_stations_preseason | 2339 | 52.730 |
| gw_depth_preseason_m | 2339 | 52.730 |
| gw_depth_season_m | 2000 | 45.090 |
| gw_n_stations_season | 2000 | 45.090 |
| crop_irrig_ratio | 60 | 1.350 |
| was_clipped_gt_1 | 55 | 1.240 |

### Remaining Flagged Anomalies in 6-Crop Master (1 rows — inspect before training)

| year_label | harmonized_dist_name | canonical_crop_name | canonical_season | yield_t_ha | anomaly_reason |
|---|---|---|---|---|---|
| 2016-2017 | Cuddalore | Groundnut | Rabi | 8.507 | exceeds_plausible_max_8.0_tha |

## 6. `tn_crop_reco_master.parquet` Summary & Missingness

- **Excluded before aggregation:** Coconut (`1006`) non-tonne rows = **372**; Cotton `2017-18` = **39**.
- Final: **2,020** `(district, crop, season)` rows across **39** crops and **31** districts.

| column | missing_count | missing_pct |
|---|---|---|
| hist_crop_irrig_ratio | 913 | 45.200 |
| yield_cv | 306 | 15.150 |
| yield_std_t_ha | 303 | 15.000 |

## 7. Strict Leakage Firewall Verification

- **Forbidden token scan in `tn_yield_aayc_master.parquet`** (`price`, `msp`, `cost`, `production`, `area_ha`, `z_score`, `anom`, `trend`, `yield_lag`, excl. metadata flags `is_yield_anomaly`/`anomaly_reason`): matched only **`['net_irrigated_area_ha', 'gross_irrigated_area_ha']`** (district-level LUS irrigation infrastructure columns — **NOT** crop target `area_ha`). **Zero** price, MSP, cost, production, target-area, z-score, trend, or lag leakage columns present (`PASS`).
- Weather z-scores / climatology anomalies: **NOT computed** (must be fitted strictly inside each temporal/spatial CV training fold).
- Target-derived features (`area_ha`, `production_t`, same-year prices/MSP): **Excluded** from `tn_yield_aayc_master.parquet`.
- Static SHC (`2023-25`) caveat: Flagged `shc_is_static_2023_25_proxy = True` — run **with vs without SHC** ablation during Phase 3!

## 8. Crop-Stage Weather Windows (`tn_crop_weather_windows.csv`)

| canonical_crop_code | canonical_crop_name | window_key | season_start | season_end | veg_stage | flower_stage | t_base_c |
|---|---|---|---|---|---|---|---|
| 0101 | Rice | annual_merged | 06-01 (Y+0) | 05-31 (Y+1) | 06-01(Y+0) to 10-31(Y+0) | 11-01(Y+0) to 02-28(Y+1) | 10.000 |
| 0101 | Rice | Kharif | 06-01 (Y+0) | 09-30 (Y+0) | 06-01(Y+0) to 07-31(Y+0) | 08-01(Y+0) to 09-30(Y+0) | 10.000 |
| 0101 | Rice | Rabi | 10-01 (Y+0) | 02-28 (Y+1) | 10-01(Y+0) to 11-30(Y+0) | 12-01(Y+0) to 01-31(Y+1) | 10.000 |
| 0101 | Rice | Summer | 01-01 (Y+1) | 05-31 (Y+1) | 01-01(Y+1) to 02-28(Y+1) | 03-01(Y+1) to 04-30(Y+1) | 10.000 |
| 1001 | Groundnut | Kharif | 06-01 (Y+0) | 10-31 (Y+0) | 06-01(Y+0) to 07-31(Y+0) | 08-01(Y+0) to 09-30(Y+0) | 10.000 |
| 1001 | Groundnut | Rabi | 11-01 (Y+0) | 03-31 (Y+1) | 11-01(Y+0) to 12-31(Y+0) | 01-01(Y+1) to 02-28(Y+1) | 10.000 |
| 1001 | Groundnut | Whole Year | 06-01 (Y+0) | 05-31 (Y+1) | 06-01(Y+0) to 10-31(Y+0) | 11-01(Y+0) to 02-28(Y+1) | 10.000 |
| 0104 | Maize | Kharif | 06-01 (Y+0) | 10-31 (Y+0) | 06-01(Y+0) to 07-31(Y+0) | 08-01(Y+0) to 09-30(Y+0) | 10.000 |
| 0104 | Maize | Rabi | 10-01 (Y+0) | 02-28 (Y+1) | 10-01(Y+0) to 11-30(Y+0) | 12-01(Y+0) to 01-31(Y+1) | 10.000 |
| 0104 | Maize | Whole Year | 06-01 (Y+0) | 05-31 (Y+1) | 06-01(Y+0) to 10-31(Y+0) | 11-01(Y+0) to 02-28(Y+1) | 10.000 |
| 0105 | Ragi | Kharif | 06-01 (Y+0) | 10-31 (Y+0) | 06-01(Y+0) to 07-31(Y+0) | 08-01(Y+0) to 09-30(Y+0) | 10.000 |
| 0105 | Ragi | Rabi | 10-01 (Y+0) | 02-28 (Y+1) | 10-01(Y+0) to 11-30(Y+0) | 12-01(Y+0) to 01-31(Y+1) | 10.000 |
| 0105 | Ragi | Whole Year | 06-01 (Y+0) | 05-31 (Y+1) | 06-01(Y+0) to 10-31(Y+0) | 11-01(Y+0) to 02-28(Y+1) | 10.000 |
| 0401 | Sugarcane | Whole Year | 06-01 (Y+0) | 05-31 (Y+1) | 06-01(Y+0) to 11-30(Y+0) | 12-01(Y+0) to 03-31(Y+1) | 12.000 |
| 1101 | Cotton(Lint) | Kharif | 06-01 (Y+0) | 11-30 (Y+0) | 06-01(Y+0) to 08-31(Y+0) | 09-01(Y+0) to 10-31(Y+0) | 10.000 |
| 1101 | Cotton(Lint) | Rabi | 09-15 (Y+0) | 03-15 (Y+1) | 09-15(Y+0) to 11-15(Y+0) | 11-16(Y+0) to 01-31(Y+1) | 10.000 |
| 1101 | Cotton(Lint) | Whole Year | 06-01 (Y+0) | 05-31 (Y+1) | 06-01(Y+0) to 11-30(Y+0) | 12-01(Y+0) to 03-31(Y+1) | 10.000 |
