"""Phase 4 Step 4: Standalone Deterministic Economic Ranking Engine (NO ML Training).

Computes:
    Revenue (Rs/ha) = Predicted Yield (t/ha) * Lagged Price or MSP (Rs/t)
    Profit  (Rs/ha) = Revenue (Rs/ha) - Estimated Cost of Cultivation (Rs/ha)
    ROI     (%)     = 100 * Profit / Cost

Completely decoupled from ML training (prices, MSP, and Cost of Cultivation never enter ML).
Gracefully falls back to `revenue_only_fallback` when cost data is missing for a crop.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ECON_RAW = ROOT / "data" / "raw" / "econ"
AUDIT_DIR = ROOT / "reports" / "audits"

# Commodity-form conversion factors when APY yield unit differs from MSP commodity unit:
#   - Rice (0101): DES/UPAG yield is milled rice equivalent (~66.7% recovery from paddy) -> paddy_equiv_price = paddy_MSP / 0.667
#   - Cotton(Lint) (1101): MSP is for seed cotton (kapas); lint recovery ~34% -> lint_equiv_price = kapas_MSP / 0.34
#   - Groundnut, Maize, Ragi, Sugarcane: direct 1:1 tonne basis with in-shell/grain/cane price.
COMMODITY_EQUIV_NOTES = {
    "Rice": ("Paddy - Common", 1.0 / 0.667, "Paddy MSP adjusted to milled-rice equiv (÷0.667)"),
    "Cotton(Lint)": ("Cotton - Medium Staple", 1.0 / 0.34, "Kapas MSP adjusted to lint equiv (÷0.34)"),
    "Groundnut": ("Groundnut In Shell", 1.0, "Direct Rs/t in-shell basis"),
    "Maize": ("Maize", 1.0, "Direct Rs/t grain basis"),
    "Ragi": ("Ragi", 1.0, "Direct Rs/t grain basis"),
    "Sugarcane": (None, 1.0, "Uses TN realized implicit_rate (2021-22 Cost of Cultivation); FRP not in MSP CSV"),
    "Sunflower": ("Sunflower Seed", 1.0, "Direct Rs/t seed basis (no TN Cost of Cultivation row -> revenue-only fallback)"),
}

COC_NAME_MAP = {
    "Rice": "Paddy",
    "Groundnut": "Groundnut",
    "Maize": "Maize",
    "Ragi": "Ragi",
    "Sugarcane": "Sugarcane",
    "Cotton(Lint)": "Cotton",
}


def rank_crops_economically(
    district: str,
    season: str,
    candidate_crops: Sequence[str],
    predicted_yield_t_ha: Sequence[float],
    lagged_price_or_msp: Sequence[float],
    est_cost_per_ha: Sequence[float | None],
    price_source_notes: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Deterministic economic ranker completely independent of ML models.

    Parameters
    ----------
    district : str
        Tamil Nadu district name (harmonized).
    season : str
        Agricultural season label (e.g., 'Kharif', 'Rabi', 'Whole Year').
    candidate_crops : Sequence[str]
        Crop names aligned index-for-index with yields, prices, and costs.
    predicted_yield_t_ha : Sequence[float]
        Expected yield in Tonnes/Hectare (e.g., from AAYC v2).
    lagged_price_or_msp : Sequence[float]
        Strictly lagged price or MSP in Rs/Tonne (1 Rs/quintal = 10 Rs/tonne).
    est_cost_per_ha : Sequence[float | None]
        Optional estimated cultivation cost (e.g., A2+FL) in Rs/ha. None/NaN triggers
        graceful `revenue_only_fallback` for that crop.
    """
    n = len(candidate_crops)
    if not (len(predicted_yield_t_ha) == n and len(lagged_price_or_msp) == n and len(est_cost_per_ha) == n):
        raise ValueError("All input sequences must have identical length.")

    rows = []
    for i in range(n):
        crop = str(candidate_crops[i])
        y = float(predicted_yield_t_ha[i])
        p = float(lagged_price_or_msp[i]) if lagged_price_or_msp[i] is not None else np.nan
        c_raw = est_cost_per_ha[i]
        c = float(c_raw) if (c_raw is not None and np.isfinite(float(c_raw))) else np.nan

        rev = y * p if np.isfinite(y) and np.isfinite(p) else np.nan
        if np.isfinite(rev) and np.isfinite(c):
            profit = rev - c
            roi = (profit / c * 100.0) if c > 0 else np.nan
            mode = "profit_ranked"
        elif np.isfinite(rev):
            profit = np.nan
            roi = np.nan
            mode = "revenue_only_fallback"
        else:
            profit = np.nan
            roi = np.nan
            mode = "insufficient_price_data"

        rows.append({
            "district": district,
            "season": season,
            "crop": crop,
            "predicted_yield_t_ha": round(y, 3),
            "lagged_price_rs_per_t": round(p, 2) if np.isfinite(p) else np.nan,
            "est_cost_rs_per_ha": round(c, 2) if np.isfinite(c) else np.nan,
            "expected_revenue_rs_per_ha": round(rev, 2) if np.isfinite(rev) else np.nan,
            "expected_profit_rs_per_ha": round(profit, 2) if np.isfinite(profit) else np.nan,
            "roi_pct": round(roi, 1) if np.isfinite(roi) else np.nan,
            "ranking_mode": mode,
            "note": price_source_notes[i] if price_source_notes is not None else "",
        })

    df = pd.DataFrame(rows)
    # Sort: profit-ranked crops by profit DESC first, OR fallback cleanly to revenue DESC when ANY cost missing!
    all_have_profit = bool(df["expected_profit_rs_per_ha"].notna().all())
    if all_have_profit:
        df = df.sort_values("expected_profit_rs_per_ha", ascending=False).reset_index(drop=True)
        df.insert(0, "rank", np.arange(1, len(df) + 1))
        df["table_sort_key"] = "expected_profit_rs_per_ha"
    else:
        # When some candidate crops lack cost data, sort deterministically by revenue DESC (graceful fallback!)
        df = df.sort_values("expected_revenue_rs_per_ha", ascending=False).reset_index(drop=True)
        df.insert(0, "rank", np.arange(1, len(df) + 1))
        df["table_sort_key"] = "expected_revenue_rs_per_ha (revenue_only_fallback)"
    return df


def load_lagged_econ_tables(msp_year: str = "2023-2024") -> tuple[dict[str, float], dict[str, tuple[float, str]]]:
    """Load strictly lagged official MSP (Rs/t) & TN Cost of Cultivation A2+FL (Rs/ha)."""
    msp = pd.read_csv(ECON_RAW / "msp_national_raw.csv")
    coc = pd.read_csv(ECON_RAW / "cost_of_cultivation_tn_raw.csv")

    msp_y = msp[msp["year"] == msp_year]
    price_map: dict[str, float] = {}
    for crop, (msp_name, mult, _note) in COMMODITY_EQUIV_NOTES.items():
        if msp_name is None:
            # Sugarcane: latest TN realized implicit_rate (Rs/q -> Rs/t)
            sc = coc[coc["crop_name"] == "Sugarcane"].sort_values("year").tail(1)
            price_map[crop] = float(sc["implicit_rate"].iloc[0]) * 10.0 if len(sc) else np.nan
        else:
            hit = msp_y[msp_y["crop"] == msp_name]
            if len(hit):
                price_map[crop] = float(hit["min_support_price"].iloc[0]) * 10.0 * mult

    cost_map: dict[str, tuple[float, str]] = {}
    for crop, coc_name in COC_NAME_MAP.items():
        sub = coc[coc["crop_name"] == coc_name].sort_values("year").tail(1)
        if len(sub) and pd.notna(sub["cul_cost_a2fl"].iloc[0]):
            cost_map[crop] = (float(sub["cul_cost_a2fl"].iloc[0]), f"TN A2+FL ({sub['year'].iloc[0]})")
    return price_map, cost_map


def run_demo() -> None:
    """Demo on Thanjavur (586, Cauvery Delta) and Coimbatore (569, Western Zone) using Phase 4 AAYC v2 yields."""
    price_map, cost_map = load_lagged_econ_tables(msp_year="2023-2024")
    preds_path = AUDIT_DIR / "phase4_aayc_predictions.parquet"
    if not preds_path.exists():
        raise FileNotFoundError(f"Run run_phase4_aayc.py first to produce {preds_path}")
    preds = pd.read_parquet(preds_path)

    demos = [
        ("Thanjavur", "Rabi", "2024-2025", True),
        ("Coimbatore", "Kharif", "2024-2025", False),
    ]
    md = [
        "# AgroMatch Phase 4 — Deterministic Economic Ranking Engine Demo",
        "",
        "Formula (strictly decoupled from ML training): `Revenue = Yield × Lagged Price/MSP`, `Profit = Revenue − Cost (A2+FL)`, `ROI = 100 × Profit / Cost`.",
        "",
        "- **Lagged price source:** Official `2023-2024` MSP (strictly preceding `2024-2025` season; `×10` Rs/quintal → Rs/tonne; Paddy adjusted `÷0.667` to milled-rice equiv; Cotton adjusted `÷0.34` to lint equiv; Sugarcane uses TN `2021-22` realized `implicit_rate = ₹2,873.80/t`).",
        "- **Cost source:** Tamil Nadu state-level Cost of Cultivation `cul_cost_a2fl` (`2021-22`, except Ragi `2019-20`). Note: state-level costs are approximate — not district-specific.",
        "- **Yield source:** Out-of-sample `2024-2025` **AAYC v2** predicted yields (`reports/audits/phase4_aayc_predictions.parquet`).",
        "",
    ]

    for dist, seas, yr, include_missing_cost_demo in demos:
        sub = preds[
            (preds["harmonized_dist_name"] == dist)
            & (preds["year_label"] == yr)
            & (preds["canonical_season"].isin([seas, "Whole Year"]))
        ].drop_duplicates(subset=["canonical_crop_name"]).copy()

        crops = sub["canonical_crop_name"].tolist()
        yields = sub["pred_E6_AAYC_v2"].tolist()
        prices = [price_map.get(c, np.nan) for c in crops]
        costs = [cost_map[c][0] if c in cost_map else None for c in crops]
        notes = [
            f"{COMMODITY_EQUIV_NOTES[c][2]}; {cost_map[c][1] if c in cost_map else 'NO COST -> fallback'}"
            for c in crops
        ]

        if include_missing_cost_demo and "Sunflower" not in crops:
            # Append hypothetical Sunflower row (missing TN Cost of Cultivation) to demonstrate graceful fallback!
            crops.append("Sunflower")
            yields.append(1.45)  # illustrative TN historical median ~1.34-1.46 t/ha
            prices.append(price_map.get("Sunflower", np.nan))
            costs.append(None)
            notes.append("DEMO fallback row (illustrative 1.45 t/ha yield; missing TN cost -> revenue_only_fallback)")

        ranked = rank_crops_economically(dist, f"{seas}+WholeYear ({yr})", crops, yields, prices, costs, notes)
        print(f"\n=== DEMO: {dist} — {seas} ({yr}) ===")
        print(ranked[["rank", "crop", "predicted_yield_t_ha", "lagged_price_rs_per_t", "est_cost_rs_per_ha", "expected_revenue_rs_per_ha", "expected_profit_rs_per_ha", "roi_pct", "ranking_mode"]].to_string(index=False))

        # Format markdown table
        cols = ["rank", "crop", "predicted_yield_t_ha", "lagged_price_rs_per_t", "est_cost_rs_per_ha", "expected_revenue_rs_per_ha", "expected_profit_rs_per_ha", "roi_pct", "ranking_mode", "note"]
        md.append(f"## Demo: {dist} — `{seas} + Whole Year` (`{yr}`)")
        md.append("")
        md.append(f"Sort key used: **`{ranked['table_sort_key'].iloc[0]}`**")
        md.append("")
        md.append("| " + " | ".join(cols) + " |")
        md.append("|" + "|".join(["---"] * len(cols)) + "|")
        for _, r in ranked.iterrows():
            vals = ["—" if (isinstance(r[c], (float, np.floating)) and pd.isna(r[c])) else str(r[c]) for c in cols]
            md.append("| " + " | ".join(vals) + " |")
        md.append("")

    out_md = AUDIT_DIR / "phase4_economic_demo.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nSaved {out_md}", flush=True)


if __name__ == "__main__":
    run_demo()
