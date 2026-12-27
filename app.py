"""AgroMatch — Tamil Nadu Agricultural Decision-Support & Research Demo (Streamlit).

Loads pre-trained Phase 4/5 artifacts ONLY (zero retraining on startup):
  - reports/audits/phase4_aayc_v2.pkl (and phase5_aayc_v2_no_gw.pkl optional toggle)
  - reports/audits/phase4_crop_reco_model.pkl
  - src/models/economic_ranker.py
  - data/processed/ & reports/figures/

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import streamlit as st

from src.features.yield_features import CAT_COLS, STRESS_ENV_COLS
from src.eval.run_phase3 import prep_numeric_types
from src.models.economic_ranker import (
    COMMODITY_EQUIV_NOTES,
    load_lagged_econ_tables,
    rank_crops_economically,
)

AUDIT_DIR = ROOT / "reports" / "audits"
FIG_DIR = ROOT / "reports" / "figures"
PROCESSED_DIR = ROOT / "data" / "processed"
INTERIM_DIR = ROOT / "data" / "interim"

st.set_page_config(
    page_title="AgroMatch — Tamil Nadu Agricultural DSS",
    page_icon="🌾",
    layout="wide",
)


@st.cache_resource
def load_models(use_no_gw: bool = False):
    aayc_path = AUDIT_DIR / ("phase5_aayc_v2_no_gw.pkl" if use_no_gw and (AUDIT_DIR / "phase5_aayc_v2_no_gw.pkl").exists() else "phase4_aayc_v2.pkl")
    with open(aayc_path, "rb") as f:
        aayc_bundle = pickle.load(f)
    with open(AUDIT_DIR / "phase4_crop_reco_model.pkl", "rb") as f:
        reco_bundle = pickle.load(f)
    return aayc_bundle, reco_bundle, aayc_path.name


@st.cache_data
def load_reference_data():
    master = pd.read_parquet(PROCESSED_DIR / "tn_yield_aayc_master.parquet")
    for c in CAT_COLS:
        master[c] = master[c].astype(str)
    shc = pd.read_csv(PROCESSED_DIR / "tn_shc_district_31.csv", dtype={"harmonized_dist_code": str})
    centroids = pd.read_csv(INTERIM_DIR / "tn_district_centroids_31.csv", dtype={"harmonized_dist_code": str})
    price_map, cost_map = load_lagged_econ_tables(msp_year="2023-2024")
    return master, shc, centroids, price_map, cost_map


def confidence_badge(lam: float) -> str:
    if lam >= 0.40:
        return "🟢 High"
    if lam >= 0.15:
        return "🟡 Moderate"
    return "🔴 Low (Fallback → Y_b)"


def apply_scenario(rows_raw: pd.DataFrame, scenario: str, env_cols: list[str]) -> tuple[pd.DataFrame, str]:
    df = rows_raw.copy()
    if scenario == "Simulated Missing Data":
        mask_pool = [c for c in STRESS_ENV_COLS if c in env_cols and c in df.columns]
        rng = np.random.default_rng(42)
        mat = rng.random((len(df), len(mask_pool))) < 0.40
        for j, col in enumerate(mask_pool):
            vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float).copy()
            vals[mat[:, j]] = np.nan
            df[col] = vals
        return df, "40% of environmental features randomly masked (seed=42) to stress-test c_completeness & λ throttling."
    if scenario == "Extreme Weather / OOD":
        adjust_add = {"tmax_mean_c": 4.0, "tmin_mean_c": 2.5, "tmean_c": 3.2, "max_dry_spell_days": 25.0, "heat_days_gt35c": 15.0}
        adjust_mul = {"rain_total_mm": 0.35, "rain_veg_mm": 0.40, "rain_flower_mm": 0.25, "gwetroot_mean": 0.65, "gwetroot_veg_mean": 0.68, "gwetroot_flower_mean": 0.60, "rh_mean_pct": 0.82}
        for col, delta in adjust_add.items():
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce") + delta
        for col, mult in adjust_mul.items():
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce") * mult
        return df, "Simulated severe TN heatwave/drought (+4°C Tmax, −65% rain, +25 dry-spell days, −35% soil moisture) to test d_OOD gating."
    return df, "Latest observed district-season environmental inputs (NASA POWER + LUS + SHC)."


def main() -> None:
    master, shc, centroids, price_map, cost_map = load_reference_data()
    dist_map = dict(zip(shc["harmonized_dist_name"], shc["harmonized_dist_code"]))
    dist_names = sorted(dist_map.keys())

    # ---------------- Sidebar ----------------
    st.sidebar.title("🌾 AgroMatch Controls")
    st.sidebar.caption("Tamil Nadu · 31 Harmonized Agricultural Districts (Chennai 568 excluded)")

    default_dist_idx = dist_names.index("Thanjavur") if "Thanjavur" in dist_names else 0
    selected_dist = st.sidebar.selectbox("District", dist_names, index=default_dist_idx)
    dist_code = dist_map[selected_dist]

    selected_season = st.sidebar.selectbox("Season", ["Kharif", "Rabi", "Summer", "Whole Year"], index=1)
    scenario = st.sidebar.radio(
        "Scenario Mode (Stress Test)",
        ["Normal", "Simulated Missing Data", "Extreme Weather / OOD"],
        index=0,
    )
    has_no_gw = (AUDIT_DIR / "phase5_aayc_v2_no_gw.pkl").exists()
    use_no_gw = st.sidebar.checkbox(
        "Use gw*-ablated Stage 2 model (Phase 5)",
        value=has_no_gw,
        disabled=not has_no_gw,
        help="Removes CGWB groundwater columns (missing post-Mar 2023) from Stage 2 residual model.",
    )
    include_fallback_demo = st.sidebar.checkbox(
        "Include Sunflower (missing TN cost demo)",
        value=(selected_dist == "Thanjavur" and selected_season == "Rabi"),
        help="Demonstrates graceful revenue_only_fallback when Cost of Cultivation is absent.",
    )

    aayc_bundle, reco_bundle, model_filename = load_models(use_no_gw=use_no_gw)

    # Sidebar district metadata
    shc_row = shc[shc["harmonized_dist_code"] == dist_code].iloc[0]
    cen_row = centroids[centroids["harmonized_dist_code"] == dist_code].iloc[0]
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f"**Parent LGD:** `{dist_code}`  \n"
        f"**Centroid:** `{cen_row['lat']:.3f}°N, {cen_row['lon']:.3f}°E`  \n"
        f"**SHC samples:** `{int(shc_row['shc_sample_count']):,}`  \n"
        f"**Active Yield Bundle:** `{model_filename}`"
    )

    # ---------------- Header ----------------
    st.title("AgroMatch — Tamil Nadu Agricultural Decision-Support System")
    st.caption(
        "Two decoupled ML models (Crop Suitability & **AAYC v2** Yield Prediction) + "
        "a standalone **Deterministic Economic Ranking Engine** (prices/MSP excluded from ML training)."
    )

    # ---------------- Section 1: Crop Suitability ----------------
    st.header("1. Crop Suitability Prediction (Model 1 — CatBoost)")
    st.info(
        "**Research caveat:** Historical cultivation labels reflect observed **farmer adoption** "
        "(shaped by markets, water access, tradition, and policy subsidies), **not** guaranteed agronomic optimality. "
        "A trivial global `(season, crop)` popularity baseline already achieves `NDCG@3 = 0.975` across ubiquitous TN staples "
        "(see `reports/audits/phase4_crop_reco_results.md`)."
    )

    reco_df = reco_bundle["data"]
    reco_model = reco_bundle["model"]
    reco_feats = reco_bundle["features"]
    crop_cat = reco_bundle["crop_cat"]
    crop_name_map = dict(zip(crop_cat["canonical_crop_code"].astype(str), crop_cat["canonical_crop_name"]))

    q = reco_df[(reco_df["harmonized_dist_code"].astype(str) == dist_code) & (reco_df["canonical_season"].astype(str) == selected_season)].copy()
    if len(q) == 0:
        st.warning(f"No candidate records found for {selected_dist} — {selected_season}.")
    else:
        Xq = q[reco_feats].copy()
        for c in reco_feats[:2]:
            Xq[c] = Xq[c].astype(str)
        q["suitability_score"] = reco_model.predict_proba(Xq)[:, 1]
        q["crop_name"] = q["canonical_crop_code"].astype(str).map(crop_name_map)
        q["historically_grown_yrs"] = q["n_years_grown"]
        top5 = q.sort_values("suitability_score", ascending=False).head(5).reset_index(drop=True)
        top5.insert(0, "rank", np.arange(1, len(top5) + 1))

        col1, col2 = st.columns([1.25, 1.0])
        with col1:
            disp_t5 = top5[["rank", "crop_name", "canonical_crop_code", "suitability_score", "historically_grown_yrs"]].copy()
            disp_t5["suitability_score"] = disp_t5["suitability_score"].map(lambda x: round(float(x), 4))
            st.dataframe(disp_t5, width="stretch", hide_index=True)
        with col2:
            st.bar_chart(top5.set_index("crop_name")["suitability_score"], color="#2e7d32")

    # ---------------- Section 2: AAYC Yield Prediction ----------------
    st.header("2. AAYC v2 Yield Prediction Decomposition (Model 2)")
    aayc = aayc_bundle["aayc"]
    state = aayc_bundle["state"]
    all_num_cols = aayc_bundle["all_num_cols"]
    comp_cols = aayc_bundle.get(
        "comp_cols",
        [
            c for c in aayc_bundle["env_num_cols"]
            if not c.endswith("_z") and c not in ("gw_missing_flag", "gw_depth_season_anom_m", "irrig_is_carried_forward")
        ],
    )

    st.markdown(
        f"**Formula:** `Ŷ = Y_b + λ · R_e` where "
        f"`λ = c_completeness · exp(−α · max(0, d_OOD − τ)) · 1/(1 + β · var_norm)` &nbsp;|&nbsp; "
        f"**Tuned gate:** `τ = {aayc.tau}`, `α = {aayc.alpha}`, `β = {aayc.beta}`"
    )

    # Pull latest available row per principal crop matching selected district & (season OR Whole Year)
    cand_seasons = [selected_season] if selected_season == "Whole Year" else [selected_season, "Whole Year"]
    sub_m = master[(master["harmonized_dist_code"] == dist_code) & (master["canonical_season"].isin(cand_seasons))].copy()
    sub_m = sub_m.sort_values("start_year").groupby(["canonical_crop_name", "canonical_season"], as_index=False).tail(1)
    # Deduplicate crop name (keep exact selected season if both exist)
    sub_m["seas_prio"] = np.where(sub_m["canonical_season"] == selected_season, 0, 1)
    sub_m = sub_m.sort_values(["canonical_crop_name", "seas_prio"]).drop_duplicates(subset=["canonical_crop_name"]).reset_index(drop=True)

    econ_crops, econ_yields = [], []
    if len(sub_m) == 0:
        st.warning(f"No historical rows for the 6 locked principal crops in {selected_dist} — {selected_season}.")
    else:
        scen_raw, scen_desc = apply_scenario(sub_m, scenario, comp_cols)
        st.caption(f"**Scenario `{scenario}`:** {scen_desc}")

        scen_t = prep_numeric_types(state.transform(scen_raw, env_completeness_cols=comp_cols), all_num_cols)
        y_hat, comp = aayc.predict(scen_t, mode="full")

        y_rows = []
        for i in range(len(scen_t)):
            r = scen_t.iloc[i]
            lam = float(comp["lambda"][i])
            y_rows.append({
                "crop": r["canonical_crop_name"],
                "season": r["canonical_season"],
                "ref_year": r["year_label"],
                "Y_b_baseline (t/ha)": round(float(comp["yb"][i]), 3),
                "R_e_residual (t/ha)": round(float(comp["re"][i]), 3),
                "c_comp": round(float(comp["c_comp"][i]), 3),
                "d_OOD": round(float(comp["d_ood"][i]), 2),
                "var_norm": round(float(comp["var_norm"][i]), 4),
                "lambda": round(lam, 3),
                "confidence": confidence_badge(lam),
                "AAYC_Y_hat (t/ha)": round(float(y_hat[i]), 3),
                "Actual_ref (t/ha)": round(float(r["yield_t_ha"]), 3) if scenario == "Normal" else None,
            })
            econ_crops.append(str(r["canonical_crop_name"]))
            econ_yields.append(float(y_hat[i]))

        y_df = pd.DataFrame(y_rows).sort_values("crop").reset_index(drop=True)
        # KPI row
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Candidate Crops", len(y_df))
        k2.metric("Mean Reliability λ", f"{y_df['lambda'].mean():.3f}")
        k3.metric("Mean Completeness", f"{y_df['c_comp'].mean():.3f}")
        k4.metric("Mean d_OOD", f"{y_df['d_OOD'].mean():.2f}")

        st.dataframe(y_df, width="stretch", hide_index=True)

        # Quick visual decomposition: non-Sugarcane crops (so Rice/Maize/Groundnut/Cotton remain clearly readable!)
        ns = y_df[y_df["crop"] != "Sugarcane"]
        if len(ns):
            st.caption("Baseline `Y_b` vs Final `AAYC Ŷ` (non-Sugarcane crops; Sugarcane ~100 t/ha shown in table above)")
            chart_df = ns.set_index("crop")[["Y_b_baseline (t/ha)", "AAYC_Y_hat (t/ha)"]]
            st.bar_chart(chart_df)

    # ---------------- Section 3: Deterministic Economic Ranking ----------------
    st.header("3. Deterministic Economic Ranking Engine (Decoupled from ML)")
    st.caption(
        "`Revenue = Yield × Lagged Price/MSP` · `Profit = Revenue − Cost (A2+FL)` · "
        "Lagged `2023-24` MSP (Paddy `÷0.667` milled-rice equiv; Cotton `÷0.34` lint equiv; Sugarcane TN `2021-22` realized `implicit_rate`)."
    )

    if econ_crops:
        e_crops = list(econ_crops)
        e_yields = list(econ_yields)
        e_prices = [price_map.get(c, np.nan) for c in e_crops]
        e_costs = [cost_map[c][0] if c in cost_map else None for c in e_crops]
        e_notes = [
            f"{COMMODITY_EQUIV_NOTES[c][2]}; {cost_map[c][1] if c in cost_map else 'missing cost -> fallback'}"
            for c in e_crops
        ]
        if include_fallback_demo and "Sunflower" not in e_crops:
            e_crops.append("Sunflower")
            e_yields.append(1.45)
            e_prices.append(price_map.get("Sunflower", np.nan))
            e_costs.append(None)
            e_notes.append("Demo fallback row (illustrative 1.45 t/ha; missing TN cost)")

        ranked = rank_crops_economically(selected_dist, selected_season, e_crops, e_yields, e_prices, e_costs, e_notes)
        sort_key = ranked["table_sort_key"].iloc[0]
        if "fallback" in sort_key:
            st.warning(f"Sort Mode: **`{sort_key}`** — at least one crop lacks TN Cost of Cultivation data.")
        else:
            st.success(f"Sort Mode: **`{sort_key}`** — all candidate crops profit-ranked.")

        disp_e = ranked[[
            "rank", "crop", "predicted_yield_t_ha", "lagged_price_rs_per_t", "est_cost_rs_per_ha",
            "expected_revenue_rs_per_ha", "expected_profit_rs_per_ha", "roi_pct", "ranking_mode",
        ]]
        st.dataframe(disp_e, width="stretch", hide_index=True)

    # ---------------- Section 4: SHAP & Stress-Test Visuals ----------------
    st.header("4. Explainability (SHAP) & Stress-Test Diagnostics")
    with st.expander("Open SHAP Beeswarm Plots & AAYC Validation Figures", expanded=False):
        tab1, tab2, tab3, tab4 = st.tabs([
            "Crop Suitability SHAP",
            "AAYC Stage 1 (Y_b) SHAP",
            "AAYC Stage 2 (R_e) SHAP",
            "Benchmarks & Stress Tests",
        ])
        with tab1:
            p = FIG_DIR / "shap_crop_reco.png"
            if p.exists():
                st.image(str(p), caption="Model 1 Crop Suitability — CatBoost TreeSHAP")
        with tab2:
            p = FIG_DIR / "shap_aayc_baseline.png"
            if p.exists():
                st.image(str(p), caption="AAYC v2 Stage 1 Baseline (Y_b) — CatBoost TreeSHAP")
        with tab3:
            c1, c2 = st.columns(2)
            p_gw = FIG_DIR / "shap_aayc_residual.png"
            p_ng = FIG_DIR / "shap_aayc_residual_no_gw.png"
            with c1:
                if p_gw.exists():
                    st.image(str(p_gw), caption="With CGWB gw_* (note missing post-2023 grey cluster)")
            with c2:
                if p_ng.exists():
                    st.image(str(p_ng), caption="Phase 5 Ablation — Without gw_* (clean weather/soil drivers)")
        with tab4:
            for fn, cap in [
                ("fig1_e1_e6_rmse.png", "E1–E6 Temporal Test Comparison (2022-23 to 2024-25)"),
                ("fig2_missing_data_degradation.png", "Stress Test A — Random Environmental Missingness (0–40%)"),
                ("fig3_lambda_vs_ood.png", "Stress Test B — Hinged Reliability Gate λ vs d_OOD"),
            ]:
                p = FIG_DIR / fn
                if p.exists():
                    st.image(str(p), caption=cap)


if __name__ == "__main__":
    main()
