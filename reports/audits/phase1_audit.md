# AgroMatch Phase 1 — Data Engineering & Verification Audit

Generated reproducibly by `fetch_phase1.py` and `build_phase1.py` (Tamil Nadu only, `state_code = 33`).

## 1. Exact Row Counts (Before → After Every Step)

| Table / Step | Rows | Notes |
|---|---|---|
| Raw `des_apy` (CKAN TN extract) | 29,051 | 1997-98 to 2022-23, 38 dists |
| → After dropping `season = 'Total'` | 25,185 | Removed 3,866 duplicate aggregate rows |
| → After dropping `production IS NULL` | 24,711 | Removed 474 rows (source coerced `yield=0.0`) |
| → After dropping `area <= 0` | 24,711 | Removed 0 rows |
| → Restricted to `2009-10`–`2022-23` | 15,003 | Removed 9,708 pre-2009 rows (avoids Tiruppur split) |
| → DES post 32-district merge | 14,455 | `area` & `production` summed; `yield = sum(P)/sum(A)` |
| Raw `upag_apy` (CKAN TN extract) | 9,870 | 2013-14 to 2024-25, 38 dists, 23 crops |
| → After dropping `production IS NULL` / bad area | 9,756 | Dropped 114 rows (`Other Pulses` code imputed to `0288`: 578 rows) |
| → UPAG extension `2023-24`–`2024-25` (pre-merge) | 1,520 | Extends panel by 2 recent years |
| → UPAG extension post 32-district merge | 1,310 | `yield` converted kg/ha → t/ha (÷1,000) |
| **Final `tn_apy_clean.csv`** | **15,765** | **PK unique, 0 duplicates; 45 zero-prod rows, 469 flagged anomalies** |
| Raw `lgd_districts` | 38 | 38 TN LGD districts → **32 harmonized parents** |
| Raw `lus_area_under_crops` | 66,044 | 1998-99 to 2023-24 (`2024-25` unavailable!) |
| → Panel `2009-10`–`2023-24` (crop rows only) | 38,684 | Dropped summary rows (`Net Area Sown`, etc.) + 836 null-code `Other Dry Fruits` rows |
| Raw `lus_crop_wise_irrigated_area` | 33,440 | 1998-99 to 2023-24 |
| → Panel `2009-10`–`2023-24` | 20,360 | Dropped 960 zero/null orphan season rows (`Rice-Kharif`, `Jowar-Summer`) |
| Raw `lus_sources_of_irrigation` | 10,032 | Net & Gross × Canal/Tank/Tubewell/Other Well/Other Source |
| **Final `tn_irrigation_clean.csv`** | **38,400** | Includes 36,480 crop-season rows + All Season rollups |

## 2. Critical Unit & Cross-Source Audits (DES vs UPAG)

1. **DES `Cotton(Lint)` (`1101`) mislabeled unit bug (FIXED):** DES labels `production_unit = Tonnes`, yet values are **170 kg bales** (`DES × 0.170 == UPAG` exactly across `2013-14` to `2022-23`, e.g., `2013-14`: `416,560 × 0.170 = 70,815.20 t`; `2022-23`: `319,248 × 0.170 = 54,272.16 t`). Applied `× 0.170` to DES Cotton rows.
2. **Cotton `2017-2018` corrupted 1,000× drop (FLAGGED, not altered):** Both DES (`438` vs ~`320,000` bales) and UPAG (`74.46 t` vs ~`54,000 t`) drop by ~1,000× across `181,631 ha`. Exclude `2017-18` Cotton from yield modeling.
3. **DES `Coconut` (`1006`) mislabeled unit bug (FLAGGED `is_non_tonne_unit=True`):** DES labels `yield_unit = Tonnes/Hectare`, yet median yield is **10,993** (nuts/ha, not t/ha). Exclude from multi-crop tonne/ha metrics.
4. **UPAG `yield / 1000` vs `production / area` check:** Across 9,756 rows, max absolute difference = `0.0301 t/ha`; rows differing >`0.005 t/ha` = **40**; >`2%` relative (mostly rounding on tiny yields like `0.013 t/ha` or corrupted 2017-18 Cotton `0.0004 t/ha`) = **54**.
5. **DES ↔ UPAG overlap agreement (`2013-14` to `2022-23`):** Match counts = `{'both': 7586, 'left_only': 4381, 'right_only': 274}`; matched rows with `|yield_upag - yield_des| > 0.01 t/ha` = **252** (max abs diff = `0.5934 t/ha`). **All 252 (100%) are in `Other Pulses`** (different bundling of minor pulses); **0 rows** across all 20 named crops (Rice, Maize, Groundnut, Cotton after `×0.170`, Sugarcane, Ragi, Jowar, Bajra, Urad, Moong, Arhar/Tur, etc.) differed by `> 0.01 t/ha`!
   - DES-only crops in overlap (not covered by UPAG): `['Arecanut', 'Arhar/Tur', 'Banana', 'Black Pepper', 'Cardamom', 'Cashewnut', 'Coconut', 'Coriander', 'Cowpea(Lobia)', 'Dry Chillies', 'Garlic', 'Ginger', 'Gram', 'Horse-Gram', 'Onion', 'Other Cereals and Millets', 'Other Pulses', 'Potato', 'Small Millets', 'Sweet Potato', 'Tapioca', 'Turmeric']`
   - UPAG-only rows in overlap (`274`): `Other Pulses` (`Kharif`: 86, `Rabi`: 120), `Arhar/Tur` (`Kharif`: 29), `Small Millets` (`Kharif`: 23), `Gram` (`Rabi`: 16).
6. **Season mapping DES ↔ UPAG:** Verified hectare-exact (`2019-20` & `2022-23`): Rice `Autumn → Kharif`, `Winter → Rabi`, `Summer → Summer`. Annual crops: `Sugarcane (0401)` & `Tobacco (1302)` mapped UPAG `Kharif → Whole Year` to match DES. Note DES `2013-14` briefly reported all Rice under `Kharif` (1,725,730 ha).

## 3. Unmatched Districts, Crop Codes & Seasons

- **Unmatched LGD district codes across all 5 source tables:** `{'des_apy': [], 'upag_apy': [], 'lus_area_under_crops': [], 'lus_crop_wise_irrigated_area': [], 'lus_sources_of_irrigation': []}` (ZERO unmatched codes! Spelling variants mapped via `tn_district_crosswalk.csv`: `Kancheepuram → Kanchipuram` (`574`), `Thoothukkudi → Tuticorin` (`594`), `Viluppuram → Villupuram` (`596`)).
- **District count note:** `2009-10`–`2017-18` has **31** districts; urban **Chennai (`568`)** enters in `2018-19` (`37–121 ha` minor cultivation) → **32** total harmonized districts. Flagged via `is_urban_chennai`.
- **Known agency code mismatch fixed:** `Cardamom` is `0505` in LUS vs `0506` in DES (harmonized to `0506`). `Cowpea(Lobia)` and `Other Kharif/Rabi Pulses` both carry DES code `0288` — kept distinct via composite PK `(canonical_crop_code, canonical_crop_name)`.
- **APY crops without direct LUS `Area Under Crops` match (6/40):** `['Cowpea(Lobia)', 'Horse-Gram', 'Masoor/Lentil', 'Moong(Green Gram)', 'Small Millets', 'Urad']` *(LUS aggregates pulses into `0288 Other Pulses` and small millets into `0188 Other Cereals and Millets`!)*
- **APY crops without direct LUS `Crop Wise Irrigated Area` match (23/40):** `['Arecanut', 'Banana', 'Black Pepper', 'Cardamom', 'Cashewnut', 'Castor Seed', 'Coconut', 'Coriander', 'Cowpea(Lobia)', 'Dry Chillies', 'Garlic', 'Ginger', 'Horse-Gram', 'Masoor/Lentil', 'Moong(Green Gram)', 'Nigerseed', 'Onion', 'Potato', 'Small Millets', 'Sweet Potato', 'Tapioca', 'Turmeric', 'Urad']`
- **LUS `Area Under Crops` crops not in APY (`tn_apy_clean`):** `['Apple', 'Barley', 'Chinchona', 'Citrus Fruits', 'Coffee', 'Fodder Crops', 'Grapes', 'Green Manure', 'Guar Seed', 'Indian hemp', 'Indigo', 'Jute', 'Linseed', 'Mango', 'Mesta', 'Oats', 'Opium', 'Other Condiments and Spices', 'Other Dyes and Tanning Materials', 'Other Fibres', 'Other Food Crops', 'Other Fruits', 'Other Non Food Crops', 'Other Oilseeds', 'Other Plantation Crops', 'Other Sugar', 'Other Vegetables', 'Papaya', 'Pome Fruits', 'Rubber', 'Safflower', 'Sanhemp', 'Tea', 'Wheat']` *(horticulture/plantation crops like Tea, Coffee, Mango, Rubber, Fodder)*

## 4. Irrigation Join Coverage & Clipping Audit

- **Join breakdown (all `2009-10`–`2024-25` APY rows):** `{'unmatched': 8052, 'all_season_crop_fallback': 5827, 'exact_crop_season': 1886}`
- **Join breakdown (`2009-10`–`2023-24`, where LUS exists):** `{'unmatched': 7447, 'all_season_crop_fallback': 5827, 'exact_crop_season': 1886}` *(note: `2024-25` has NO LUS data yet — must carry forward `2023-24` explicitly as lagged feature in modeling!)*
- **Crop-season rows with `crop_irrig_ratio_raw > 1.0` before clipping:** **615** — of which **599 (97.4%)** are residual catch-all buckets (`Other Oilseeds`: 429, `Other Non Food Crops`: 170), and only **16** are named/grain crops (`Maize`: 9, `Gram`: 5, `Jowar`: 1, `Other Cereals and Millets`: 1). **Zero** rows of `Rice`, `Groundnut`, `Sugarcane`, `Ragi`, `Cotton(Lint)`, `Bajra`, `Sesamum`, or `Sunflower` exceeded `1.0`.

| year_label | harmonized_dist_code | canonical_crop_name | canonical_season | irrigated_area_ha | total_crop_area_ha | crop_irrig_ratio_raw |
|---|---|---|---|---|---|---|
| 2013-2014 | 577 | Other Oilseeds | All Season | 15308.000 | 1.000 | 15308.000 |
| 2015-2016 | 577 | Other Oilseeds | All Season | 15107.000 | 1.000 | 15107.000 |
| 2014-2015 | 577 | Other Oilseeds | All Season | 15117.000 | 4.000 | 3779.250 |
| 2010-2011 | 577 | Other Oilseeds | All Season | 14992.000 | 4.000 | 3748.000 |
| 2010-2011 | 585 | Maize | All Season | 2481.000 | 1.000 | 2481.000 |
| 2023-2024 | 569 | Other Oilseeds | All Season | 93250.000 | 53.000 | 1759.434 |
| 2011-2012 | 582 | Other Oilseeds | All Season | 4876.000 | 3.000 | 1625.333 |
| 2016-2017 | 577 | Other Oilseeds | All Season | 13636.000 | 9.000 | 1515.111 |
| 2012-2013 | 634 | Other Oilseeds | All Season | 53712.000 | 38.000 | 1413.474 |
| 2022-2023 | 569 | Other Oilseeds | All Season | 91850.000 | 68.000 | 1350.735 |

## 5. Top 15 Principal Crops by Year × District Completeness (Excl. Urban Chennai & Non-Tonne Coconut)

| canonical_crop_code | canonical_crop_name | n_rows | n_years | min_year | max_year | n_districts | n_seasons | seasons | median_yield_t_ha | n_anomalies | irrig_cov_pct_09_23 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0101 | Rice | 951 | 16 | 2009-2010 | 2024-2025 | 31 | 3 | Kharif,Rabi,Summer | 3.990 | 0 | 99.535 |
| 1001 | Groundnut | 857 | 16 | 2009-2010 | 2024-2025 | 31 | 3 | Kharif,Rabi,Whole Year | 2.568 | 1 | 99.123 |
| 0104 | Maize | 814 | 16 | 2009-2010 | 2024-2025 | 31 | 3 | Kharif,Rabi,Whole Year | 6.650 | 0 | 98.940 |
| 0204 | Moong(Green Gram) | 766 | 16 | 2009-2010 | 2024-2025 | 31 | 3 | Kharif,Rabi,Whole Year | 0.564 | 1 | 0.000 |
| 1101 | Cotton(Lint) | 714 | 16 | 2009-2010 | 2024-2025 | 31 | 3 | Kharif,Rabi,Whole Year | 0.379 | 39 | 98.980 |
| 0105 | Ragi | 660 | 16 | 2009-2010 | 2024-2025 | 31 | 3 | Kharif,Rabi,Whole Year | 3.144 | 0 | 96.082 |
| 0401 | Sugarcane | 479 | 16 | 2009-2010 | 2024-2025 | 31 | 1 | Whole Year | 101.000 | 0 | 98.444 |
| 0203 | Urad | 832 | 16 | 2009-2010 | 2024-2025 | 30 | 3 | Kharif,Rabi,Whole Year | 0.701 | 0 | 0.000 |
| 1003 | Sesamum | 785 | 16 | 2009-2010 | 2024-2025 | 30 | 3 | Kharif,Rabi,Whole Year | 0.545 | 2 | 96.978 |
| 1007 | Sunflower | 528 | 16 | 2009-2010 | 2024-2025 | 28 | 3 | Kharif,Rabi,Whole Year | 1.344 | 1 | 97.614 |
| 1002 | Castor Seed | 355 | 16 | 2009-2010 | 2024-2025 | 28 | 2 | Kharif,Whole Year | 0.318 | 9 | 0.000 |
| 0201 | Gram | 221 | 15 | 2009-2010 | 2023-2024 | 26 | 2 | Rabi,Whole Year | 0.700 | 0 | 60.633 |
| 0102 | Jowar | 681 | 14 | 2009-2010 | 2024-2025 | 31 | 3 | Kharif,Rabi,Whole Year | 1.133 | 0 | 96.840 |
| 0103 | Bajra | 623 | 14 | 2009-2010 | 2024-2025 | 29 | 3 | Kharif,Rabi,Whole Year | 2.516 | 0 | 98.995 |
| 0202 | Arhar/Tur | 464 | 14 | 2009-2010 | 2024-2025 | 29 | 3 | Kharif,Rabi,Whole Year | 0.969 | 0 | 88.409 |

*(Recommended 3–5 locked principal crops for stage-wise weather engineering: **Rice**, **Groundnut**, **Maize**, **Sugarcane**, **Ragi** — or **Cotton(Lint)** after excluding 2017-18. All six have 16/16 years, **31/31** agricultural districts, 96.1–99.5% direct LUS irrigation coverage, and UPAG 2023–25 test years! Note `Urad` and `Moong(Green Gram)` have high completeness too, **but** have 0% direct LUS crop-level irrigation ratio because LUS rolls them into `Other Pulses`.)*

## 6. Remaining Anomalies & Flagged Outliers

| canonical_crop_name | anomaly_reason | n | min_y | max_y |
|---|---|---|---|---|
| Coconut | non_tonne_unit_nuts | 373 | 1204.819 | 24419.055 |
| Cotton(Lint) | corrupted_source_1000x_drop_cotton_2017_18 | 39 | 0.000 | 0.001 |
| Black Pepper | zero_production_positive_area | 12 | 0.000 | 0.000 |
| Sweet Potato | exceeds_plausible_max_60.0_tha | 8 | 71.000 | 262.000 |
| Castor Seed | zero_production_positive_area | 7 | 0.000 | 0.000 |
| Rapeseed & Mustard | zero_production_positive_area | 5 | 0.000 | 0.000 |
| Rice | zero_production_positive_area | 3 | 0.000 | 0.000 |
| Sesamum | zero_production_positive_area | 3 | 0.000 | 0.000 |
| Cardamom | zero_production_positive_area | 2 | 0.000 | 0.000 |
| Urad | zero_production_positive_area | 2 | 0.000 | 0.000 |
| Castor Seed | exceeds_plausible_max_4.0_tha | 2 | 6.500 | 7.000 |
| Small Millets | zero_production_positive_area | 2 | 0.000 | 0.000 |
| Coriander | zero_production_positive_area | 2 | 0.000 | 0.000 |
| Sweet Potato | zero_production_positive_area | 2 | 0.000 | 0.000 |
| Cashewnut | zero_production_positive_area | 1 | 0.000 | 0.000 |
| Groundnut | exceeds_plausible_max_8.0_tha | 1 | 8.507 | 8.507 |
| Dry Chillies | zero_production_positive_area | 1 | 0.000 | 0.000 |
| Other Cereals and Millets | zero_production_positive_area | 1 | 0.000 | 0.000 |
| Moong(Green Gram) | zero_production_positive_area | 1 | 0.000 | 0.000 |
| Sunflower | zero_production_positive_area | 1 | 0.000 | 0.000 |
| Tobacco | exceeds_plausible_max_6.0_tha | 1 | 8.000 | 8.000 |

## 7. DES Rice Season Reporting Shift by Year (Reference for Weather Windows)

```
season     Autumn  Kharif  Summer  Winter
year                                     
2009-2010       0      31       0       0
2010-2011       0      31       0       0
2011-2012       0      31       0       0
2012-2013       0      31       0       0
2013-2014       0      31       0       0
2014-2015       0      31       0       0
2015-2016       0      31       0       0
2016-2017       0      31       0       0
2017-2018      28       0      28      30
2018-2019      29       0      30      31
2019-2020      29       0      30      31
2020-2021      36       0      36      37
2021-2022      35       0      35      36
2022-2023      36       0      35      37
```

## 8. Sample Rows from Joined Preview (`tn_apy_irrigation_preview.csv`)

| year_label | harmonized_dist_name | canonical_crop_name | canonical_season | source_apy | area_ha | production_t | yield_t_ha | n_raw_rows_merged | crop_irrig_ratio | irrig_join_level | canal_share_net | well_total_share_net |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2020-2021 | Coimbatore | Rice | Kharif | DES | 11.000 | 49.000 | 4.455 | 1 | 0.909 | exact_crop_season | 0.147 | 0.851 |
| 2020-2021 | Coimbatore | Rice | Rabi | DES | 685.000 | 2000.000 | 2.920 | 1 | 1.000 | exact_crop_season | 0.147 | 0.851 |
| 2020-2021 | Coimbatore | Rice | Summer | DES | 303.000 | 1250.000 | 4.125 | 1 | 1.000 | exact_crop_season | 0.147 | 0.851 |
| 2020-2021 | Coimbatore | Maize | Kharif | DES | 1394.000 | 10148.000 | 7.280 | 1 | 0.683 | all_season_crop_fallback | 0.147 | 0.851 |
| 2020-2021 | Coimbatore | Maize | Rabi | DES | 2092.000 | 11062.000 | 5.288 | 1 | 0.683 | all_season_crop_fallback | 0.147 | 0.851 |
| 2020-2021 | Coimbatore | Sugarcane | Whole Year | DES | 392.000 | 40841.000 | 104.186 | 1 | 1.000 | all_season_crop_fallback | 0.147 | 0.851 |
| 2020-2021 | Coimbatore | Groundnut | Kharif | DES | 3281.000 | 8046.000 | 2.452 | 1 | 0.038 | all_season_crop_fallback | 0.147 | 0.851 |
| 2020-2021 | Coimbatore | Groundnut | Rabi | DES | 720.000 | 2324.000 | 3.228 | 1 | 0.038 | all_season_crop_fallback | 0.147 | 0.851 |
| 2020-2021 | Coimbatore | Cotton(Lint) | Kharif | DES | 319.000 | 105.570 | 0.331 | 1 | 0.440 | all_season_crop_fallback | 0.147 | 0.851 |
| 2020-2021 | Coimbatore | Cotton(Lint) | Rabi | DES | 47.000 | 19.380 | 0.412 | 1 | 0.440 | all_season_crop_fallback | 0.147 | 0.851 |
| 2020-2021 | Thanjavur | Rice | Kharif | DES | 59272.000 | 242403.000 | 4.090 | 1 | 1.000 | exact_crop_season | 0.813 | 0.187 |
| 2020-2021 | Thanjavur | Rice | Rabi | DES | 136338.000 | 285926.000 | 2.097 | 1 | 1.000 | exact_crop_season | 0.813 | 0.187 |
| 2020-2021 | Thanjavur | Rice | Summer | DES | 18186.000 | 76110.000 | 4.185 | 1 | 1.000 | exact_crop_season | 0.813 | 0.187 |
| 2020-2021 | Thanjavur | Maize | Kharif | DES | 782.000 | 5692.000 | 7.279 | 1 | 1.000 | all_season_crop_fallback | 0.813 | 0.187 |
| 2020-2021 | Thanjavur | Maize | Rabi | DES | 128.000 | 676.000 | 5.281 | 1 | 1.000 | all_season_crop_fallback | 0.813 | 0.187 |

## 9. Output Files in `e:\PROJECT\IDP\phase1\`

- `tn_apy_clean.csv` — Unified DES (`2009-10`–`2022-23`) + UPAG (`2023-24`–`2024-25`) 32-district panel
- `tn_district_crosswalk.csv` — 38 LGD districts → 32 harmonized parent districts
- `tn_crop_season_crosswalk.csv` — Complete DES/UPAG/LUS crop-code, name & season crosswalk
- `tn_irrigation_clean.csv` — Harmonized `crop_irrig_ratio` + district-year canal/tank/well shares (`2009-10`–`2023-24`)
- `tn_apy_irrigation_preview.csv` — Left-joined inspection view (exact season → All Season fallback)
- `tn_apy_overlap_des_vs_upag.csv` — `2013-14`–`2022-23` cross-source equivalence proof
