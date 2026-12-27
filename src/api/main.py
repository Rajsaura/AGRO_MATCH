"""AgroMatch Phase 6 — FastAPI Backend (Decoupled from Streamlit app.py).

Loads pre-trained Phase 4/5 artifacts ONLY (zero retraining on startup):
  - reports/audits/phase5_aayc_v2_no_gw.pkl (default Stage 2 without gw_* proxy)
  - reports/audits/phase4_aayc_v2.pkl (optional toggle: use_gw_model=True)
  - reports/audits/phase4_crop_reco_model.pkl
  - reports/audits/phase4_aayc_predictions.parquet (for empirical 80% prediction intervals)
  - src/models/economic_ranker.py

Run locally:
    uvicorn src.api.main:app --reload
"""

from __future__ import annotations

import math
import os
import pickle
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features.yield_features import CAT_COLS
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

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
NOMINATIM_HDR = {"User-Agent": "AgroMatch-TamilNadu-API/1.0 (Academic-Project)"}
_last_nominatim_call = 0.0

app = FastAPI(
    title="AgroMatch API — Tamil Nadu Agricultural DSS",
    version="2.0.0",
    description=(
        "Decoupled FastAPI backend serving Crop Suitability (Model 1), "
        "AAYC v2 Yield Prediction Decomposition (Model 2), SHC Soil Health Profiles, "
        "Deterministic Economic Ranking, and Research Integrity Metrics."
    ),
)

_default_origins = ["http://localhost:5173", "http://127.0.0.1:5173"]
_env_origins = [o.strip().rstrip("/") for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()]
_allowed_origins = list(dict.fromkeys(_default_origins + _env_origins))

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_origin_regex=r"^https://.*\.pages\.dev$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if FIG_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIG_DIR)), name="figures")


# ---------------------------------------------------------------------------
# Cached Artifact & Data Loaders (Zero Retraining)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=2)
def _load_aayc_bundle(use_gw_model: bool = False) -> dict[str, Any]:
    fname = "phase4_aayc_v2.pkl" if use_gw_model else "phase5_aayc_v2_no_gw.pkl"
    path = AUDIT_DIR / fname
    if not path.exists():
        path = AUDIT_DIR / "phase4_aayc_v2.pkl"
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    bundle["_filename"] = path.name
    return bundle


@lru_cache(maxsize=1)
def _load_reco_bundle() -> dict[str, Any]:
    with open(AUDIT_DIR / "phase4_crop_reco_model.pkl", "rb") as f:
        return pickle.load(f)


@lru_cache(maxsize=1)
def _load_reference_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict, dict, dict]:
    master = pd.read_parquet(PROCESSED_DIR / "tn_yield_aayc_master.parquet")
    for c in CAT_COLS:
        master[c] = master[c].astype(str)
    shc = pd.read_csv(PROCESSED_DIR / "tn_shc_district_31.csv", dtype={"harmonized_dist_code": str})
    centroids = pd.read_csv(INTERIM_DIR / "tn_district_centroids_31.csv", dtype={"harmonized_dist_code": str})
    price_map, cost_map = load_lagged_econ_tables(msp_year="2023-2024")

    # Compute symmetric 80% split-conformal empirical prediction intervals (±q80 of |residual|) per crop
    preds = pd.read_parquet(AUDIT_DIR / "phase4_aayc_predictions.parquet")
    preds["abs_residual"] = (preds["yield_t_ha"].astype(float) - preds["pred_E6_AAYC_v2"].astype(float)).abs()
    interval_map: dict[str, tuple[float, float]] = {}
    for crop, g in preds.groupby("canonical_crop_name"):
        rad = float(g["abs_residual"].quantile(0.80))
        interval_map[str(crop)] = (-rad, rad)
    return master, shc, centroids, price_map, cost_map, interval_map


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(min(1.0, a)))


def _resolve_district_name(district_input: str, shc: pd.DataFrame) -> tuple[str, str]:
    lookup = {str(n).strip().lower(): (str(c), str(n)) for c, n in zip(shc["harmonized_dist_code"], shc["harmonized_dist_name"])}
    key = district_input.strip().lower()
    if key in lookup:
        return lookup[key]
    # Common spelling aliases
    aliases = {
        "kancheepuram": "kanchipuram",
        "thoothukkudi": "tuticorin",
        "viluppuram": "villupuram",
        "trichy": "tiruchirappalli",
        "kanyakumari": "kanniyakumari",
        "nilgiris": "the nilgiris",
        "tiruvallur": "thiruvallur",
        "tiruvarur": "thiruvarur",
        "sivagangai": "sivaganga",
    }
    if key in aliases and aliases[key] in lookup:
        return lookup[aliases[key]]
    raise HTTPException(status_code=404, detail=f"District '{district_input}' not found in 31 harmonized Tamil Nadu agricultural districts.")


def _suitability_label(score: float) -> str:
    if score >= 0.70:
        return "High"
    if score >= 0.40:
        return "Moderate"
    return "Lower"


def _confidence_badge(lam: float) -> str:
    if lam >= 0.40:
        return "High"
    if lam >= 0.15:
        return "Moderate"
    return "Low"


def _build_reliability_reason(lam: float, c_comp: float, d_ood: float, tau: float, var_norm: float, ref_year: str, is_fallback_yr: bool) -> str:
    parts: list[str] = []
    if d_ood >= 1.6:
        parts.append(f"High weather anomaly / OOD distance (d_OOD={d_ood:.2f} vs hinge τ={tau:.2f}) heavily throttled Stage 2.")
    elif d_ood > tau:
        parts.append(f"Moderate weather shift (d_OOD={d_ood:.2f} > τ={tau:.2f}) reduced residual weight.")
    else:
        parts.append(f"Weather within normal historical envelope (d_OOD={d_ood:.2f} ≤ τ={tau:.2f}).")

    if c_comp < 0.85:
        parts.append(f"Incomplete input features (completeness={c_comp:.2f}) reduced λ.")
    if var_norm >= 0.02:
        parts.append(f"Elevated ensemble residual uncertainty (var_norm={var_norm:.3f}) damped λ via β=64.")
    if is_fallback_yr:
        parts.append(f"Historical fallback row used ({ref_year}); no recent post-2020 observation for this district-crop-season.")
    if lam < 0.15:
        parts.append("Low λ: prediction falls back safely toward Stage 1 baseline (Y_b).")
    return " ".join(parts)


def _extract_limiting_factors(row: pd.Series, shc_row: pd.Series) -> list[str]:
    factors: list[str] = []
    if float(shc_row.get("shc_oc_low_pct", 0.0)) >= 0.75:
        factors.append("Low organic carbon (>75% of district SHC samples)")
    if float(shc_row.get("shc_ph_acid_pct", 0.0)) >= 0.15:
        factors.append("Acidic soil pH tendency")
    if float(shc_row.get("shc_ph_alk_pct", 0.0)) >= 0.15:
        factors.append("Alkaline soil pH tendency")
    if float(shc_row.get("shc_zn_def_pct", 0.0)) >= 0.50:
        factors.append("Zinc micronutrient deficiency")
    if float(shc_row.get("shc_b_def_pct", 0.0)) >= 0.50:
        factors.append("Boron micronutrient deficiency")
    if float(shc_row.get("shc_fe_def_pct", 0.0)) >= 0.50:
        factors.append("Iron micronutrient deficiency")

    tmax = row.get("tmax_mean_c")
    if pd.notna(tmax) and float(tmax) >= 34.0:
        factors.append(f"High temperature stress (mean Tmax {float(tmax):.1f}°C)")
    dry_spell = row.get("max_dry_spell_days")
    if pd.notna(dry_spell) and float(dry_spell) >= 25.0:
        factors.append(f"Extended dry spell ({int(round(float(dry_spell)))} days < 1 mm rain)")
    irrig = row.get("crop_irrig_ratio")
    if pd.notna(irrig) and float(irrig) < 0.30:
        factors.append(f"Predominantly rainfed ({float(irrig)*100:.0f}% irrigated)")
    gw = row.get("gwetroot_mean")
    if pd.notna(gw) and float(gw) < 0.45:
        factors.append("Low root-zone soil moisture")
    return factors[:5] if factors else ["No major soil or weather limiting factor flagged"]


# ---------------------------------------------------------------------------
# Pydantic Models
# ---------------------------------------------------------------------------
class WeatherOverrides(BaseModel):
    rainfall_delta_pct: float = Field(0.0, ge=-90.0, le=200.0, description="Percent change applied to rainfall features")
    temp_delta_c: float = Field(0.0, ge=-6.0, le=8.0, description="Additive °C change applied to Tmean/Tmax/Tmin")
    soil_moisture_delta_pct: float = Field(0.0, ge=-80.0, le=100.0, description="Percent change applied to GWETTOP/GWETROOT")
    humidity_delta_pct: float = Field(0.0, ge=-60.0, le=60.0, description="Percent change applied to RH2M")


class RecommendRequest(BaseModel):
    district: str = Field(..., examples=["Thanjavur"])
    season: str = Field(..., examples=["Rabi"])
    use_gw_model: bool = Field(False, description="False = clean Phase 5 no-gw Stage 2 model; True = Phase 4 with CGWB gw_*")
    include_sunflower: bool = Field(False, description="Append illustrative Sunflower row (no TN cost) to show revenue_only_fallback")
    weather_overrides: WeatherOverrides | None = None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/")
def root() -> dict[str, str]:
    return {"name": "AgroMatch API", "status": "ok", "docs": "/docs", "health": "/health"}


@app.get("/health")
def render_health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "AgroMatch FastAPI v2.0"}


@app.get("/api/locate")
def locate_district(
    q: str | None = Query(None, description="Village, town, or district name in Tamil Nadu"),
    lat: float | None = Query(None, ge=-90.0, le=90.0),
    lon: float | None = Query(None, ge=-180.0, le=180.0),
) -> dict[str, Any]:
    global _last_nominatim_call
    _, _, centroids, _, _, _ = _load_reference_tables()

    if q is None and (lat is None or lon is None):
        raise HTTPException(status_code=400, detail="Provide either ?q=<location name> OR both ?lat=<float>&lon=<float>.")

    resolved_label = ""
    if q is not None:
        # Polite Nominatim rate-limit (>= 1s between requests)
        wait = 1.05 - (time.time() - _last_nominatim_call)
        if wait > 0:
            time.sleep(wait)
        try:
            resp = requests.get(
                NOMINATIM_URL,
                params={"q": f"{q}, India", "format": "json", "limit": 1, "countrycodes": "in"},
                headers=NOMINATIM_HDR,
                timeout=8,
            )
            _last_nominatim_call = time.time()
            resp.raise_for_status()
            items = resp.json()
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Geocoding service temporarily unavailable: {exc}")
        if not items:
            raise HTTPException(status_code=404, detail=f"Could not geocode query '{q}'. Try passing lat/lon directly.")
        lat = float(items[0]["lat"])
        lon = float(items[0]["lon"])
        resolved_label = str(items[0].get("display_name", q))

    # Nearest of the 31 harmonized agricultural district centroids
    dists = centroids.apply(lambda r: _haversine_km(lat, lon, float(r["lat"]), float(r["lon"])), axis=1)
    idx = int(dists.idxmin())
    best = centroids.iloc[idx]
    dist_km = float(dists.iloc[idx])

    outside_tn = not (8.0 <= lat <= 13.7 and 76.1 <= lon <= 80.5) or dist_km > 120.0
    warning = (
        f"Coordinates ({lat:.3f}, {lon:.3f}) appear outside Tamil Nadu's agricultural district coverage "
        f"(nearest centroid is {best['harmonized_dist_name']} at {dist_km:.1f} km). Results apply only to Tamil Nadu."
        if outside_tn
        else None
    )
    return {
        "query": q,
        "resolved_label": resolved_label or f"({lat:.4f}, {lon:.4f})",
        "input_lat": round(float(lat), 5),
        "input_lon": round(float(lon), 5),
        "nearest_district": str(best["harmonized_dist_name"]),
        "harmonized_dist_code": str(best["harmonized_dist_code"]),
        "distance_km": round(dist_km, 2),
        "outside_tamil_nadu": outside_tn,
        "warning": warning,
    }


@app.post("/api/recommend")
def recommend_crops(req: RecommendRequest) -> dict[str, Any]:
    valid_seasons = {"Kharif", "Rabi", "Summer", "Whole Year"}
    if req.season not in valid_seasons:
        raise HTTPException(status_code=400, detail=f"Invalid season '{req.season}'. Choose one of {sorted(valid_seasons)}.")

    master, shc, centroids, price_map, cost_map, interval_map = _load_reference_tables()
    dist_code, dist_name = _resolve_district_name(req.district, shc)
    shc_row = shc[shc["harmonized_dist_code"] == dist_code].iloc[0]

    aayc_bundle = _load_aayc_bundle(use_gw_model=req.use_gw_model)
    reco_bundle = _load_reco_bundle()

    # 1. Crop Suitability scores (Model 1) for all 38 canonical crop codes in (district, season)
    reco_df = reco_bundle["data"]
    reco_model = reco_bundle["model"]
    reco_feats = reco_bundle["features"]
    crop_cat = reco_bundle["crop_cat"]
    code_to_name = dict(zip(crop_cat["canonical_crop_code"].astype(str), crop_cat["canonical_crop_name"]))
    name_to_suit: dict[str, float] = {}

    q = reco_df[(reco_df["harmonized_dist_code"].astype(str) == dist_code) & (reco_df["canonical_season"].astype(str) == req.season)].copy()
    suitability_top5: list[dict[str, Any]] = []
    if len(q) > 0:
        Xq = q[reco_feats].copy()
        for c in reco_feats[:2]:
            Xq[c] = Xq[c].astype(str)
        q["score"] = reco_model.predict_proba(Xq)[:, 1]
        q["crop_name"] = q["canonical_crop_code"].astype(str).map(code_to_name)
        for _, r in q.iterrows():
            name_to_suit[str(r["crop_name"])] = float(r["score"])
        for _, r in q.sort_values("score", ascending=False).head(5).iterrows():
            sc = float(r["score"])
            suitability_top5.append({
                "crop": str(r["crop_name"]),
                "crop_code": str(r["canonical_crop_code"]),
                "suitability_score": round(sc, 4),
                "suitability_label": _suitability_label(sc),
                "historically_grown_years": int(r["n_years_grown"]),
            })

    # 2. AAYC v2 Yield Decomposition (Model 2) for principal crops in (district, season or Whole Year)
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

    cand_seasons = [req.season] if req.season == "Whole Year" else [req.season, "Whole Year"]
    sub_m = master[(master["harmonized_dist_code"] == dist_code) & (master["canonical_season"].isin(cand_seasons))].copy()
    sub_m = sub_m.sort_values("start_year").groupby(["canonical_crop_name", "canonical_season"], as_index=False).tail(1)
    sub_m["seas_prio"] = np.where(sub_m["canonical_season"] == req.season, 0, 1)
    sub_m = sub_m.sort_values(["canonical_crop_name", "seas_prio"]).drop_duplicates(subset=["canonical_crop_name"]).reset_index(drop=True)

    # Apply optional Weather Scenario Simulator overrides
    ov = req.weather_overrides or WeatherOverrides()
    overrides_applied = any([
        ov.rainfall_delta_pct != 0.0,
        ov.temp_delta_c != 0.0,
        ov.soil_moisture_delta_pct != 0.0,
        ov.humidity_delta_pct != 0.0,
    ])
    if len(sub_m) > 0 and overrides_applied:
        rmul = 1.0 + ov.rainfall_delta_pct / 100.0
        smul = 1.0 + ov.soil_moisture_delta_pct / 100.0
        hmul = 1.0 + ov.humidity_delta_pct / 100.0
        for col in ("rain_total_mm", "rain_veg_mm", "rain_flower_mm"):
            if col in sub_m.columns:
                sub_m[col] = pd.to_numeric(sub_m[col], errors="coerce") * rmul
        for col in ("tmean_c", "tmax_mean_c", "tmin_mean_c"):
            if col in sub_m.columns:
                sub_m[col] = pd.to_numeric(sub_m[col], errors="coerce") + ov.temp_delta_c
        for col in ("gwettop_mean", "gwetroot_mean", "gwetroot_veg_mean", "gwetroot_flower_mean"):
            if col in sub_m.columns:
                sub_m[col] = (pd.to_numeric(sub_m[col], errors="coerce") * smul).clip(0.0, 1.0)
        if "rh_mean_pct" in sub_m.columns:
            sub_m["rh_mean_pct"] = (pd.to_numeric(sub_m["rh_mean_pct"], errors="coerce") * hmul).clip(0.0, 100.0)
        if ov.rainfall_delta_pct <= -25.0 and "max_dry_spell_days" in sub_m.columns:
            sub_m["max_dry_spell_days"] = pd.to_numeric(sub_m["max_dry_spell_days"], errors="coerce") + abs(ov.rainfall_delta_pct) * 0.4
        if ov.temp_delta_c >= 2.0 and "heat_days_gt35c" in sub_m.columns:
            sub_m["heat_days_gt35c"] = pd.to_numeric(sub_m["heat_days_gt35c"], errors="coerce") + ov.temp_delta_c * 3.0

    crops_out: list[dict[str, Any]] = []
    if len(sub_m) > 0:
        scen_t = prep_numeric_types(state.transform(sub_m, env_completeness_cols=comp_cols), all_num_cols)
        y_hat, comp = aayc.predict(scen_t, mode="full")

        e_crops = scen_t["canonical_crop_name"].astype(str).tolist()
        e_yields = [float(v) for v in y_hat]
        e_prices = [price_map.get(c, np.nan) for c in e_crops]
        e_costs = [cost_map[c][0] if c in cost_map else None for c in e_crops]
        e_notes = [f"{COMMODITY_EQUIV_NOTES[c][2]}; {cost_map[c][1] if c in cost_map else 'missing cost'}" for c in e_crops]

        if req.include_sunflower and "Sunflower" not in e_crops:
            e_crops.append("Sunflower")
            e_yields.append(1.45)
            e_prices.append(price_map.get("Sunflower", np.nan))
            e_costs.append(None)
            e_notes.append("Demo fallback row (illustrative 1.45 t/ha; missing TN cost)")

        econ_df = rank_crops_economically(dist_name, req.season, e_crops, e_yields, e_prices, e_costs, e_notes)
        econ_lookup = {str(r["crop"]): r for _, r in econ_df.iterrows()}

        for i in range(len(scen_t)):
            r = scen_t.iloc[i]
            cname = str(r["canonical_crop_name"])
            yb = float(comp["yb"][i])
            re = float(comp["re"][i])
            lam = float(comp["lambda"][i])
            cc_val = float(comp["c_comp"][i])
            d_ood = float(comp["d_ood"][i])
            vn = float(comp["var_norm"][i])
            yf = float(y_hat[i])
            ref_yr = str(r["year_label"])
            is_fallback_yr = int(r["start_year"]) <= 2020

            q10, q90 = interval_map.get(cname, (-0.15 * yf, 0.15 * yf))
            y_low = max(0.0, yf + q10)
            y_high = max(y_low, yf + q90)

            ec = econ_lookup[cname]
            cost_val = None if pd.isna(ec["est_cost_rs_per_ha"]) else float(ec["est_cost_rs_per_ha"])
            be_price = round(cost_val / yf, 2) if (cost_val is not None and yf > 0) else None
            suit_score = name_to_suit.get(cname)

            crops_out.append({
                "crop": cname,
                "season": str(r["canonical_season"]),
                "ref_year": ref_yr,
                "suitability_score": round(suit_score, 4) if suit_score is not None else None,
                "suitability_label": _suitability_label(suit_score) if suit_score is not None else "Unknown",
                "baseline_yield_t_ha": round(yb, 3),
                "raw_env_correction_t_ha": round(re, 3),
                "reliability_lambda": round(lam, 3),
                "confidence": _confidence_badge(lam),
                "final_yield_t_ha": round(yf, 3),
                "yield_low_t_ha": round(y_low, 3),
                "yield_high_t_ha": round(y_high, 3),
                "interval_label": "Empirical prediction interval (~80%, based on historical validation residuals)",
                "completeness": round(cc_val, 3),
                "d_ood": round(d_ood, 3),
                "var_norm": round(vn, 4),
                "reliability_reason": _build_reliability_reason(lam, cc_val, d_ood, float(aayc.tau), vn, ref_yr, is_fallback_yr),
                "limiting_factors": _extract_limiting_factors(r, shc_row),
                "lagged_price_rs_per_t": None if pd.isna(ec["lagged_price_rs_per_t"]) else float(ec["lagged_price_rs_per_t"]),
                "revenue_per_ha": None if pd.isna(ec["expected_revenue_rs_per_ha"]) else float(ec["expected_revenue_rs_per_ha"]),
                "cost_per_ha": cost_val,
                "profit_per_ha": None if pd.isna(ec["expected_profit_rs_per_ha"]) else float(ec["expected_profit_rs_per_ha"]),
                "roi_pct": None if pd.isna(ec["roi_pct"]) else float(ec["roi_pct"]),
                "break_even_price_rs_per_t": be_price,
                "economic_ranking_mode": str(ec["ranking_mode"]),
                "economic_rank": int(ec["rank"]),
            })

        if req.include_sunflower and "Sunflower" in econ_lookup and all(c["crop"] != "Sunflower" for c in crops_out):
            ec = econ_lookup["Sunflower"]
            crops_out.append({
                "crop": "Sunflower",
                "season": req.season,
                "ref_year": "demo_illustrative",
                "suitability_score": round(name_to_suit["Sunflower"], 4) if "Sunflower" in name_to_suit else None,
                "suitability_label": _suitability_label(name_to_suit["Sunflower"]) if "Sunflower" in name_to_suit else "Unknown",
                "baseline_yield_t_ha": 1.45,
                "raw_env_correction_t_ha": 0.0,
                "reliability_lambda": None,
                "confidence": "Illustrative",
                "final_yield_t_ha": 1.45,
                "yield_low_t_ha": None,
                "yield_high_t_ha": None,
                "interval_label": "Demo row (missing TN Cost of Cultivation -> revenue_only_fallback)",
                "completeness": None,
                "d_ood": None,
                "var_norm": None,
                "reliability_reason": "Illustrative demo crop included to demonstrate graceful revenue_only_fallback.",
                "limiting_factors": ["Cost of Cultivation unavailable for Tamil Nadu"],
                "lagged_price_rs_per_t": None if pd.isna(ec["lagged_price_rs_per_t"]) else float(ec["lagged_price_rs_per_t"]),
                "revenue_per_ha": None if pd.isna(ec["expected_revenue_rs_per_ha"]) else float(ec["expected_revenue_rs_per_ha"]),
                "cost_per_ha": None,
                "profit_per_ha": None,
                "roi_pct": None,
                "break_even_price_rs_per_t": None,
                "economic_ranking_mode": str(ec["ranking_mode"]),
                "economic_rank": int(ec["rank"]),
            })

        crops_out.sort(key=lambda x: x["economic_rank"])

    return {
        "district": dist_name,
        "harmonized_dist_code": dist_code,
        "season": req.season,
        "model_bundle": aayc_bundle["_filename"],
        "weather_overrides_applied": overrides_applied,
        "adoption_caveat": (
            "Suitability labels reflect historical farmer adoption (shaped by markets, water access, "
            "tradition, and subsidies), not guaranteed agronomic optimality."
        ),
        "suitability_top5": suitability_top5,
        "recommendations": crops_out,
    }


@app.get("/api/soil/{district}")
def get_soil_profile(district: str) -> dict[str, Any]:
    _, shc, _, _, _, _ = _load_reference_tables()
    dist_code, dist_name = _resolve_district_name(district, shc)
    r = shc[shc["harmonized_dist_code"] == dist_code].iloc[0]

    return {
        "district": dist_name,
        "harmonized_dist_code": dist_code,
        "data_source_type": "Aggregated (SHC 2023-25 district sample counts)",
        "years_pooled": str(r["shc_years_pooled"]),
        "shc_sample_count": int(r["shc_sample_count"]),
        "shc_nitrogen_sample_count": int(r["shc_nitrogen_sample_count"]),
        "n_blocks": int(r["shc_n_blocks"]),
        "n_villages": int(r["shc_n_villages"]),
        "note": (
            "Values represent sample-weighted proportions of tested soil samples per fertility bucket, "
            "NOT continuous mg/kg or pH laboratory measurements."
        ),
        "macronutrients": {
            "nitrogen": {"low_pct": round(float(r["shc_n_low_pct"]) * 100, 2), "med_pct": round(float(r["shc_n_med_pct"]) * 100, 2), "high_pct": round(float(r["shc_n_high_pct"]) * 100, 2)},
            "phosphorus": {"low_pct": round(float(r["shc_p_low_pct"]) * 100, 2), "med_pct": round(float(r["shc_p_med_pct"]) * 100, 2), "high_pct": round(float(r["shc_p_high_pct"]) * 100, 2)},
            "potassium": {"low_pct": round(float(r["shc_k_low_pct"]) * 100, 2), "med_pct": round(float(r["shc_k_med_pct"]) * 100, 2), "high_pct": round(float(r["shc_k_high_pct"]) * 100, 2)},
            "organic_carbon": {"low_pct": round(float(r["shc_oc_low_pct"]) * 100, 2), "med_pct": round(float(r["shc_oc_med_pct"]) * 100, 2), "high_pct": round(float(r["shc_oc_high_pct"]) * 100, 2)},
        },
        "ph_and_ec": {
            "acidic_pct": round(float(r["shc_ph_acid_pct"]) * 100, 2),
            "neutral_pct": round(float(r["shc_ph_neutral_pct"]) * 100, 2),
            "alkaline_pct": round(float(r["shc_ph_alk_pct"]) * 100, 2),
            "saline_ec_pct": round(float(r["shc_ec_saline_pct"]) * 100, 2),
        },
        "micronutrients_deficient_pct": {
            "zinc_zn": round(float(r["shc_zn_def_pct"]) * 100, 2),
            "iron_fe": round(float(r["shc_fe_def_pct"]) * 100, 2),
            "boron_b": round(float(r["shc_b_def_pct"]) * 100, 2),
            "manganese_mn": round(float(r["shc_mn_def_pct"]) * 100, 2),
            "sulphur_s": round(float(r["shc_s_def_pct"]) * 100, 2),
            "copper_cu": round(float(r["shc_cu_def_pct"]) * 100, 2),
        },
    }


@app.get("/api/research-summary")
def get_research_summary() -> dict[str, Any]:
    return {
        "model_version": "AgroMatch AAYC v2 (Phase 4/5)",
        "geography": "Tamil Nadu, India (31 harmonized agricultural parent districts; Chennai 568 excluded)",
        "training_period": "2009-10 to 2021-22 (rolling val: 2019-20, 2020-21, 2021-22; n=1,007)",
        "test_period": "2022-23 to 2024-25 (n=913 untouched temporal test rows)",
        "sources": {
            "aayc_report": "reports/audits/phase4_aayc_v2.md",
            "crop_reco_report": "reports/audits/phase4_crop_reco_results.md",
        },
        "yield_benchmarks_temporal": [
            {"model": "E1_Ridge", "MAE": 1.872, "RMSE": 5.470, "R2": 0.964, "MAPE": 24.287, "non_cane_RMSE": 0.940, "macro_nRMSE_pct": 27.668},
            {"model": "E2_RF", "MAE": 1.585, "RMSE": 5.182, "R2": 0.968, "MAPE": 19.448, "non_cane_RMSE": 0.784, "macro_nRMSE_pct": 20.265},
            {"model": "E3_XGB", "MAE": 1.645, "RMSE": 5.392, "R2": 0.965, "MAPE": 18.730, "non_cane_RMSE": 0.739, "macro_nRMSE_pct": 19.659},
            {"model": "E4_CatBoost", "MAE": 1.634, "RMSE": 5.391, "R2": 0.965, "MAPE": 18.902, "non_cane_RMSE": 0.737, "macro_nRMSE_pct": 19.738},
            {"model": "E5_Ensemble", "MAE": 1.625, "RMSE": 5.371, "R2": 0.965, "MAPE": 18.689, "non_cane_RMSE": 0.733, "macro_nRMSE_pct": 19.522},
            {"model": "E6_AAYC_v2_with_gw", "MAE": 1.589, "RMSE": 5.315, "R2": 0.966, "MAPE": 19.156, "non_cane_RMSE": 0.735, "macro_nRMSE_pct": 19.900},
            {"model": "E6_AAYC_v2_no_gw", "MAE": 1.638, "RMSE": 5.406, "R2": None, "MAPE": None, "non_cane_RMSE": 0.756, "macro_nRMSE_pct": 20.094},
        ],
        "aayc_gate_ablations": [
            {"mode": "lam0_baseline_only", "mean_lambda": 0.000, "RMSE": 5.400, "non_cane_RMSE": 0.742, "macro_nRMSE_pct": 19.559},
            {"mode": "lam1_unweighted", "mean_lambda": 1.000, "RMSE": 5.019, "non_cane_RMSE": 0.749, "macro_nRMSE_pct": 21.259},
            {"mode": "unc_only", "mean_lambda": 0.496, "RMSE": 5.262, "non_cane_RMSE": 0.724, "macro_nRMSE_pct": 20.098},
            {"mode": "full_with_gw", "mean_lambda": 0.274, "RMSE": 5.315, "non_cane_RMSE": 0.735, "macro_nRMSE_pct": 19.900},
            {"mode": "full_no_gw", "mean_lambda": None, "RMSE": 5.406, "non_cane_RMSE": 0.756, "macro_nRMSE_pct": 20.094},
        ],
        "stress_test_a_missingness_macro_nrmse_pct": [
            {"mask_pct": 0, "E3_XGB": 19.659, "E4_CatBoost": 19.738, "E6_AAYC_v2": 19.900, "AAYC_lam1": 21.259},
            {"mask_pct": 10, "E3_XGB": 19.891, "E4_CatBoost": 20.054, "E6_AAYC_v2": 19.688, "AAYC_lam1": 21.410},
            {"mask_pct": 25, "E3_XGB": 20.630, "E4_CatBoost": 20.817, "E6_AAYC_v2": 19.566, "AAYC_lam1": 21.823},
            {"mask_pct": 40, "E3_XGB": 21.078, "E4_CatBoost": 21.701, "E6_AAYC_v2": 19.468, "AAYC_lam1": 21.627},
        ],
        "stress_test_b_top20_ood": {
            "cutoff_d_ood": 1.615,
            "n_ood": 184,
            "mean_lambda_indist": 0.325,
            "mean_lambda_ood": 0.069,
            "models": [
                {"model": "E3_XGB", "ood_RMSE": 2.027, "ood_macro_nRMSE_pct": 20.110},
                {"model": "E4_CatBoost", "ood_RMSE": 1.977, "ood_macro_nRMSE_pct": 20.011},
                {"model": "E5_Ensemble", "ood_RMSE": 1.974, "ood_macro_nRMSE_pct": 19.929},
                {"model": "AAYC_lam1", "ood_RMSE": 1.550, "ood_macro_nRMSE_pct": 20.225},
                {"model": "E6_AAYC_v2_full", "ood_RMSE": 1.666, "ood_macro_nRMSE_pct": 19.588},
                {"model": "E6_AAYC_v2_no_gw", "ood_RMSE": 1.681, "ood_macro_nRMSE_pct": None},
            ],
        },
        "crop_suitability_vs_popularity_baseline": {
            "note": (
                "Tamil Nadu districts grow 17-26 of 38 crop codes ubiquitously, so pure popularity "
                "already scores NDCG@3=0.975. Labels reflect historical adoption, not agronomic optimality."
            ),
            "models": [
                {"model": "Global_Popularity_Baseline", "HitRate@3": 1.000, "NDCG@3": 0.975, "NDCG@5": 0.966, "ROC_AUC": 0.975, "PR_AUC": 0.952},
                {"model": "RF", "HitRate@3": 1.000, "NDCG@3": 0.739, "NDCG@5": 0.729, "ROC_AUC": 0.962, "PR_AUC": 0.928},
                {"model": "XGB", "HitRate@3": 1.000, "NDCG@3": 0.731, "NDCG@5": 0.731, "ROC_AUC": 0.972, "PR_AUC": 0.947},
                {"model": "CatBoost_Cls", "HitRate@3": 1.000, "NDCG@3": 0.726, "NDCG@5": 0.728, "ROC_AUC": 0.983, "PR_AUC": 0.968},
                {"model": "CatBoost_Ranker_YetiRank", "HitRate@3": 1.000, "NDCG@3": 0.976, "NDCG@5": 0.972, "ROC_AUC": 0.923, "PR_AUC": 0.889},
            ],
        },
    }
