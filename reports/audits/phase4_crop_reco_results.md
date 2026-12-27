# AgroMatch Phase 4 — Model 1: Crop Suitability Prediction Results

Source: `data/processed/tn_crop_reco_master.parquet` (**2,020 positive `(district, crop, season)` rows**, **39 crops**, Coconut excluded; expanded to full `(31 districts × 4 seasons × 38 canonical crop codes)` = **4,712 candidate pairs**, positive rate = **41.7%**; note `Cowpea(Lobia)` and `Other Pulses` share DES code `0288`).

> **Critical Methodological Caveat (Read Before Interpreting!):**
> Historical cultivation labels (`adopted = 1`, graded `relevance ∈ {0, 1, 2, 3}` by years grown) reflect **observed farmer adoption** — shaped by market access, MSP/procurement, tradition, irrigation infrastructure, and policy subsidies — **NOT guaranteed agronomic optimality or profit maximization**. Economic ranking is kept strictly separate in `src/models/economic_ranker.py`.

## 1. Leakage-Free Feature Set (Zero District IDs, Zero Target Area/Yield)

- **Categoricals (2):** `canonical_crop_code`, `canonical_season` (NO `harmonized_dist_code`!)
- **Soil (17 SHC proportions):** `P/K/OC/pH/S/Zn/Fe/B/Mn` (near-constant `N/EC/Cu` excluded; note static `2023-25` caveat).
- **Climate Normals (10):** seasonal mean & SD rainfall, `Tmean/Tmax/Tmin`, `RH`, `WS2M`, solar radiation, `GWETTOP`, `GWETROOT`.
- **Irrigation Infrastructure (5):** district canal/tank/well/other shares & irrigation intensity.

## 1b. Critical Sanity Check — Trivial Global `(season, crop)` Popularity Baseline

Before celebrating `HitRate@3 = 1.000` or `NDCG@3 = 0.976`, we benchmarked a **zero-environment popularity baseline** (predicting only each crop's leave-one-fold-out mean `relevance` per season — **no soil, no weather, no irrigation**!):

| baseline | n_groups | HitRate@3 | HitRate@5 | Precision@3 | Precision@5 | Top3_StrictAcc | Top5_StrictAcc | NDCG@3 | NDCG@5 | ROC_AUC | PR_AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Global_Popularity `(season, crop)` | 123 | 1.000 | 1.000 | 0.832 | 0.795 | 0.984 | 0.959 | 0.975 | 0.966 | 0.975 | 0.952 |

**Why this happens:** Tamil Nadu averages **18.7** adopted crops per district in `Kharif`, **17.4** in `Rabi`, **26.4** in `Whole Year` (and `1.0` in `Summer` — Rice only!). Therefore, **staple crops (`Rice`, `Groundnut`, `Maize`, `Sugarcane`, `Urad`, `Sesamum`) appear in nearly every district**, so `CatBoost_Ranker`'s real **environmental lift over pure popularity is modest (`NDCG@3: 0.975 → 0.976`, `NDCG@5: 0.966 → 0.972`, `Top5_StrictAcc: 0.959 → 0.967`)** — while `CatBoost_Cls` lifts `ROC_AUC` (`0.975 → 0.983`) and `PR_AUC` (`0.952 → 0.968`)! **Never report `98%` accuracy without showing this baseline**; to force genuine soil/climate personalization in a future iteration, rank crops by **district-relative yield advantage / area share** (comparing each district against state-wide norms) or exclude ubiquitous statewide staples.

## 2. Primary Validation — 5-Fold District `GroupKFold` (Unseen Districts, All 39 Crops / 38 Codes)

| model | n_groups | HitRate@3 | HitRate@5 | Precision@3 | Precision@5 | Top3_StrictAcc | Top5_StrictAcc | NDCG@3 | NDCG@5 | ROC_AUC | PR_AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RF | 123 | 1.000 | 1.000 | 0.818 | 0.780 | 0.943 | 0.919 | 0.739 | 0.729 | 0.962 | 0.928 |
| XGB | 123 | 1.000 | 1.000 | 0.824 | 0.779 | 0.959 | 0.911 | 0.731 | 0.731 | 0.972 | 0.947 |
| CatBoost_Cls | 123 | 1.000 | 1.000 | 0.829 | 0.784 | 0.976 | 0.919 | 0.726 | 0.728 | 0.983 | 0.968 |
| CatBoost_Ranker | 123 | 1.000 | 1.000 | 0.832 | 0.797 | 0.984 | 0.967 | 0.976 | 0.972 | 0.923 | 0.889 |

*(Note: `Precision@k` = fraction of top-k recommended crops that were historically cultivated; `Topk_StrictAcc` = 1 if all `min(k, n_pos)` slots hit; `NDCG@k` uses graded consistency relevance `0..3`.)*

## 3. Secondary Validation — Temporal Holdout (`2009-21` → `2022-24`, 20 UPAG-Covered Crops)

Restricted strictly to crops reported in UPAG `2023-24`–`2024-25` so DES-only horticulture/spices are not falsely marked as absent.

| model | n_groups | HitRate@3 | HitRate@5 | Precision@3 | Precision@5 | Top3_StrictAcc | Top5_StrictAcc | NDCG@3 | NDCG@5 | ROC_AUC | PR_AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RF | 122 | 0.746 | 0.770 | 0.566 | 0.536 | 0.705 | 0.689 | 0.717 | 0.720 | 0.857 | 0.701 |
| XGB | 122 | 0.754 | 0.754 | 0.566 | 0.533 | 0.697 | 0.680 | 0.718 | 0.702 | 0.877 | 0.734 |
| CatBoost_Cls | 122 | 0.820 | 0.844 | 0.585 | 0.549 | 0.738 | 0.738 | 0.743 | 0.748 | 0.878 | 0.710 |
| CatBoost_Ranker | 122 | 1.000 | 1.000 | 0.689 | 0.608 | 0.975 | 0.967 | 0.982 | 0.961 | 0.894 | 0.847 |

## 4. Saved Artifact

- `reports/audits/phase4_crop_reco_model.pkl` — CatBoost Classifier fitted on full spatial candidate matrix for SHAP (`reports/figures/shap_crop_reco.png`).
