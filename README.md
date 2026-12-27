# AgroMatch — Tamil Nadu Agricultural Decision-Support & Research System

District-level ML research project focused exclusively on **Tamil Nadu, India** (`31` harmonized agricultural parent districts, excluding urban Chennai `568`; `2009-10` through `2024-25`).

## Architecture (Two Separate ML Tasks + Deterministic Economic Engine)
1. **Crop Suitability Prediction** *(classification/ranking — CatBoost/RF/XGBoost)* using `data/processed/tn_crop_reco_master.parquet` (39 crops, Coconut excluded; reflects farmer adoption, **not** guaranteed agronomic optimality).
2. **Crop Yield Prediction & AAYC v2 (AgroMatch Adaptive Yield Correction)** using `data/processed/tn_yield_aayc_master.parquet`:
   $$\hat{Y} = \hat{Y}_b + \lambda \cdot \hat{R}_e, \quad \lambda = c_{\text{completeness}} \cdot \exp\big(-\alpha \max(0, d_{\text{OOD}} - \tau)\big) \cdot \frac{1}{1 + \beta\, \mathrm{var}_{\text{norm}}}$$
3. **Economic Ranking Engine** *(standalone deterministic module `src/models/economic_ranker.py`: `Revenue = Yield × Price`, `Profit = Revenue − Cost`; prices/MSP are strictly excluded from ML training)*.

## Folder Layout
```text
IDP/
├── app.py                  # Single-page Streamlit interactive demo (loads pre-trained Phase 4/5 models)
├── data/
│   ├── raw/
│   │   ├── phase1/         # DES APY, UPAG APY, LGD, LUS raw TN extracts + fetch_manifest.json
│   │   ├── phase2/         # nasa_power/ (31 CSVs), cgwb_tn_raw.csv, osm_districts_37_raw.csv, shc_tn_*.csv
│   │   └── econ/           # Isolated MSP (national) & TN Cost of Cultivation (never enters ML)
│   ├── interim/            # Cleaned APY, irrigation, crosswalks, centroids, weather windows, daily weather
│   └── processed/          # Model-ready masters, seasonal weather, SHC 31-dist profile, CGWB seasonal
├── src/
│   ├── data/               # fetch_phase1.py, build_phase1.py, fetch_phase2_weather.py, build_phase2.py
│   ├── features/           # Fold-safe weather anomalies, lagged baselines, completeness & OOD scoring
│   ├── models/             # aayc.py, crop_reco.py, economic_ranker.py
│   └── eval/               # run_phase3.py, run_phase4_aayc.py, run_phase5_gw_ablation.py, shap_explain.py
├── reports/
│   ├── audits/             # Phase 1–5 markdown reports, predictions (.parquet), saved models (.pkl)
│   └── figures/            # E1–E6 benchmarks, Stress Tests A/B, and 4 SHAP beeswarm summary PNGs
├── notebooks/              # Exploratory notebooks
└── README.md
```

## Key Dataset Shapes
| File | Shape | Notes |
|---|---:|---|
| `data/interim/tn_apy_clean.csv` | `15,765 × 22` | DES (`2009-10`–`2022-23`) + UPAG (`2023-24`–`2024-25`), 32 parent dists, 40 crops |
| `data/interim/tn_irrigation_clean.csv` | `38,400 × 27` | Crop-level `crop_irrig_ratio` + district-year source shares (`2009-10`–`2023-24`) |
| `data/interim/tn_weather_daily_nasa.parquet` | `185,845 × 16` | NASA POWER AG daily (`2009-01-01`–`2025-05-31`), 31 dists, 0 missing cells |
| `data/processed/tn_weather_seasonal.parquet` | `7,440 × 29` | Crop-stage weather aggregates (raw physical values; no full-series z-scores) |
| `data/processed/tn_shc_district_31.csv` | `31 × 30` | Sample-weighted SHC proportions (`2023-24`+`2024-25` pooled; 652,652 N tests) |
| `data/processed/tn_cgwb_seasonal.csv` | `1,073 × 14` | CGWB seasonal depth (`2013-01`–`2023-03`, 974 stations, 31 dists) |
| `data/processed/tn_yield_aayc_master.parquet` | `4,436 × 83` | 6 locked crops (`Rice`, `Groundnut`, `Maize`, `Ragi`, `Sugarcane`, `Cotton(Lint)`), Cotton `2017-18` & Chennai `568` excluded |
| `data/processed/tn_crop_reco_master.parquet` | `2,020 × 66` | 39 crops (Coconut nuts/ha excluded), 31 dists |

## Phase 4–5 Artifacts & Reports
- **Audits & Metrics:**
  - `reports/audits/phase1_audit.md`, `phase2_audit.md`, `phase3_aayc_results.md`
  - `reports/audits/phase4_aayc_v2.md` *(includes Phase 5 `gw_*` Stage 2 ablation)*
  - `reports/audits/phase4_crop_reco_results.md` *(includes zero-environment Global Popularity baseline)*
  - `reports/audits/phase4_economic_demo.md` *(Thanjavur & Coimbatore demos)*
- **Saved Model Bundles & Predictions:**
  - `reports/audits/phase4_aayc_v2.pkl` & `phase5_aayc_v2_no_gw.pkl`
  - `reports/audits/phase4_crop_reco_model.pkl`
  - `reports/audits/phase3_predictions.parquet` & `phase4_aayc_predictions.parquet`
- **Figures (`reports/figures/`):**
  - `fig1_e1_e6_rmse.png`, `fig2_missing_data_degradation.png`, `fig3_lambda_vs_ood.png`
  - `shap_crop_reco.png`, `shap_aayc_baseline.png`, `shap_aayc_residual.png`, `shap_aayc_residual_no_gw.png`

## Run the Full-Stack App (FastAPI Backend + React Frontend)
Open two terminals from `e:\PROJECT\IDP\`:

```powershell
# Terminal 1 — FastAPI Backend (port 8000, serves /api/* and /figures/*)
uvicorn src.api.main:app --reload
# Interactive Swagger docs: http://localhost:8000/docs

# Terminal 2 — React + Vite + Tailwind Frontend (port 5173)
cd frontend
npm install
npm run dev
# Open: http://localhost:5173
```

Legacy Streamlit demo (retained):
```powershell
streamlit run app.py
```

### API Endpoints (`src/api/main.py`)
- `GET /api/health` — Service health check
- `GET /api/locate?q=<location>` or `?lat=<float>&lon=<float>` — Maps to nearest of the 31 TN districts (warns if outside TN)
- `POST /api/recommend` — Crop suitability, AAYC v2 decomposition, ~80% empirical prediction interval, limiting factors, profitability & break-even price, plus optional weather-simulator overrides
- `GET /api/soil/{district}` — Aggregated SHC 2023–25 NPK, pH, OC, and micronutrient profile with sample count metadata
- `GET /api/research-summary` — Benchmarks, ablations, stress tests, and `NDCG@3 = 0.975` Global Popularity Baseline comparison

## Full Reproducible Pipeline Order
```powershell
python src/data/fetch_phase1.py
python src/data/build_phase1.py
python src/data/fetch_phase2_weather.py
python src/data/build_phase2.py
python src/eval/run_phase3.py
python src/eval/run_phase4_aayc.py
python src/models/crop_reco.py
python src/eval/run_phase5_gw_ablation.py
python src/eval/shap_explain.py
python src/models/economic_ranker.py
streamlit run app.py
```
