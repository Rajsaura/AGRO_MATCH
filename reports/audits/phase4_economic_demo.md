# AgroMatch Phase 4 — Deterministic Economic Ranking Engine Demo

Formula (strictly decoupled from ML training): `Revenue = Yield × Lagged Price/MSP`, `Profit = Revenue − Cost (A2+FL)`, `ROI = 100 × Profit / Cost`.

- **Lagged price source:** Official `2023-2024` MSP (strictly preceding `2024-2025` season; `×10` Rs/quintal → Rs/tonne; Paddy adjusted `÷0.667` to milled-rice equiv; Cotton adjusted `÷0.34` to lint equiv; Sugarcane uses TN `2021-22` realized `implicit_rate = ₹2,873.80/t`).
- **Cost source:** Tamil Nadu state-level Cost of Cultivation `cul_cost_a2fl` (`2021-22`, except Ragi `2019-20`). Note: state-level costs are approximate — not district-specific.
- **Yield source:** Out-of-sample `2024-2025` **AAYC v2** predicted yields (`reports/audits/phase4_aayc_predictions.parquet`).

## Demo: Thanjavur — `Rabi + Whole Year` (`2024-2025`)

Sort key used: **`expected_revenue_rs_per_ha (revenue_only_fallback)`**

| rank | crop | predicted_yield_t_ha | lagged_price_rs_per_t | est_cost_rs_per_ha | expected_revenue_rs_per_ha | expected_profit_rs_per_ha | roi_pct | ranking_mode | note |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Sugarcane | 103.254 | 2873.8 | 189742.04 | 296731.75 | 106989.71 | 56.4 | profit_ranked | Uses TN realized implicit_rate (2021-22 Cost of Cultivation); FRP not in MSP CSV; TN A2+FL (2021-22) |
| 2 | Groundnut | 4.106 | 63770.0 | 68089.78 | 261871.47 | 193781.69 | 284.6 | profit_ranked | Direct Rs/t in-shell basis; TN A2+FL (2021-22) |
| 3 | Rice | 4.063 | 32728.64 | 67064.23 | 132961.95 | 65897.72 | 98.3 | profit_ranked | Paddy MSP adjusted to milled-rice equiv (÷0.667); TN A2+FL (2021-22) |
| 4 | Maize | 5.854 | 20900.0 | 63766.97 | 122346.83 | 58579.86 | 91.9 | profit_ranked | Direct Rs/t grain basis; TN A2+FL (2021-22) |
| 5 | Sunflower | 1.45 | 67600.0 | — | 98020.0 | — | — | revenue_only_fallback | DEMO fallback row (illustrative 1.45 t/ha yield; missing TN cost -> revenue_only_fallback) |

## Demo: Coimbatore — `Kharif + Whole Year` (`2024-2025`)

Sort key used: **`expected_profit_rs_per_ha`**

| rank | crop | predicted_yield_t_ha | lagged_price_rs_per_t | est_cost_rs_per_ha | expected_revenue_rs_per_ha | expected_profit_rs_per_ha | roi_pct | ranking_mode | note |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Sugarcane | 107.359 | 2873.8 | 189742.04 | 308529.29 | 118787.25 | 62.6 | profit_ranked | Uses TN realized implicit_rate (2021-22 Cost of Cultivation); FRP not in MSP CSV; TN A2+FL (2021-22) |
| 2 | Maize | 7.986 | 20900.0 | 63766.97 | 166901.04 | 103134.07 | 161.7 | profit_ranked | Direct Rs/t grain basis; TN A2+FL (2021-22) |
| 3 | Rice | 4.197 | 32728.64 | 67064.23 | 137376.51 | 70312.28 | 104.8 | profit_ranked | Paddy MSP adjusted to milled-rice equiv (÷0.667); TN A2+FL (2021-22) |
| 4 | Groundnut | 2.107 | 63770.0 | 68089.78 | 134363.46 | 66273.68 | 97.3 | profit_ranked | Direct Rs/t in-shell basis; TN A2+FL (2021-22) |
| 5 | Cotton(Lint) | 0.255 | 194705.88 | 102562.09 | 49692.99 | -52869.1 | -51.5 | profit_ranked | Kapas MSP adjusted to lint equiv (÷0.34); TN A2+FL (2021-22) |

