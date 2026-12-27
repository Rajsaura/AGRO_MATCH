"""Phase 2 Master Dataset Builder for AgroMatch (Tamil Nadu ONLY).

Reads:
- phase1/tn_apy_clean.csv
- phase1/tn_irrigation_clean.csv
- phase1/tn_district_crosswalk.csv
- phase2/tn_weather_daily_nasa.parquet
- phase2/raw/shc_tn_district_agg_raw.csv
- phase2/raw/shc_tn_district_coverage_raw.csv
- phase2/raw/cgwb_tn_raw.csv

Writes:
1. tn_shc_district_31.csv
2. tn_cgwb_seasonal.csv
3. tn_weather_seasonal.parquet (+ tn_crop_weather_windows.csv)
4. tn_yield_aayc_master.parquet
5. tn_crop_reco_master.parquet
6. phase2_audit.md

Strict leakage-prevention rules:
- NO full-series weather z-score anomalies in tn_weather_seasonal or tn_yield_aayc_master.
- NO full-series CGWB anomaly in tn_yield_aayc_master (kept ONLY in tn_cgwb_seasonal.csv with explicit ref-period suffix).
- NO prices, MSP, Cost of Cultivation, target-derived area/production, or in-sample trends in yield/AAYC master.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INTERIM_DIR = ROOT / "data" / "interim"
PROCESSED_DIR = ROOT / "data" / "processed"
RAW_DIR = ROOT / "data" / "raw" / "phase2"
AUDIT_DIR = ROOT / "reports" / "audits"

PRINCIPAL_6 = {
    "0101": "Rice",
    "1001": "Groundnut",
    "0104": "Maize",
    "0105": "Ragi",
    "0401": "Sugarcane",
    "1101": "Cotton(Lint)",
}

# TNAU-grounded Tamil Nadu crop-stage calendar windows relative to agri_year = Y (June Y .. May Y+1)
# Tuple format: (start_mm, start_dd, start_yoff, end_mm, end_dd, end_yoff,
#                veg_start_mm, veg_yoff, veg_end_mm, veg_yoff,
#                flw_start_mm, flw_yoff, flw_end_mm, flw_yoff, t_base_c, note)
# yoff=0 means calendar year Y, yoff=1 means calendar year Y+1.
CROP_STAGE_WINDOWS: dict[tuple[str, str], dict] = {
    # Rice: 2009-10..2016-17 annual_merged uses full agricultural year Jun(Y)..May(Y+1)
    ("0101", "annual_merged"): dict(
        s=(6, 1, 0), e=(5, 31, 1), veg=(6, 1, 0, 10, 31, 0), flw=(11, 1, 0, 2, 28, 1), t_base=10.0,
        note="Pre-2017 DES merges Kuruvai+Samba+Thaladi+Navarai into 1 row; full agri-year window (main NE monsoon flower window)",
    ),
    # Rice seasonal_split (2017-18..2024-25)
    ("0101", "Kharif"): dict(
        s=(6, 1, 0), e=(9, 30, 0), veg=(6, 1, 0, 7, 31, 0), flw=(8, 1, 0, 9, 30, 0), t_base=10.0,
        note="TN Kuruvai / Autumn paddy (Jun-Sep)",
    ),
    ("0101", "Rabi"): dict(
        s=(10, 1, 0), e=(2, 28, 1), veg=(10, 1, 0, 11, 30, 0), flw=(12, 1, 0, 1, 31, 1), t_base=10.0,
        note="TN Samba/Thaladi / Winter paddy (Oct-Feb; NE monsoon dominant)",
    ),
    ("0101", "Summer"): dict(
        s=(1, 1, 1), e=(5, 31, 1), veg=(1, 1, 1, 2, 28, 1), flw=(3, 1, 1, 4, 30, 1), t_base=10.0,
        note="TN Navarai / Summer paddy (Jan-May)",
    ),
    # Groundnut (1001)
    ("1001", "Kharif"): dict(
        s=(6, 1, 0), e=(10, 31, 0), veg=(6, 1, 0, 7, 31, 0), flw=(8, 1, 0, 9, 30, 0), t_base=10.0,
        note="TN rainfed/irrigated Kharif groundnut (Jun-Oct)",
    ),
    ("1001", "Rabi"): dict(
        s=(11, 1, 0), e=(3, 31, 1), veg=(11, 1, 0, 12, 31, 0), flw=(1, 1, 1, 2, 28, 1), t_base=10.0,
        note="TN Margazhi/Thai pattam groundnut (Nov-Mar)",
    ),
    ("1001", "Whole Year"): dict(
        s=(6, 1, 0), e=(5, 31, 1), veg=(6, 1, 0, 10, 31, 0), flw=(11, 1, 0, 2, 28, 1), t_base=10.0,
        note="DES Whole Year groundnut reporting",
    ),
    # Maize (0104)
    ("0104", "Kharif"): dict(
        s=(6, 1, 0), e=(10, 31, 0), veg=(6, 1, 0, 7, 31, 0), flw=(8, 1, 0, 9, 30, 0), t_base=10.0,
        note="TN Kharif maize (Jun-Oct)",
    ),
    ("0104", "Rabi"): dict(
        s=(10, 1, 0), e=(2, 28, 1), veg=(10, 1, 0, 11, 30, 0), flw=(12, 1, 0, 1, 31, 1), t_base=10.0,
        note="TN Rabi/Purattasi maize (Oct-Feb)",
    ),
    ("0104", "Whole Year"): dict(
        s=(6, 1, 0), e=(5, 31, 1), veg=(6, 1, 0, 10, 31, 0), flw=(11, 1, 0, 2, 28, 1), t_base=10.0,
        note="DES Whole Year maize reporting",
    ),
    # Ragi (0105)
    ("0105", "Kharif"): dict(
        s=(6, 1, 0), e=(10, 31, 0), veg=(6, 1, 0, 7, 31, 0), flw=(8, 1, 0, 9, 30, 0), t_base=10.0,
        note="TN Kharif ragi (Jun-Oct)",
    ),
    ("0105", "Rabi"): dict(
        s=(10, 1, 0), e=(2, 28, 1), veg=(10, 1, 0, 11, 30, 0), flw=(12, 1, 0, 1, 31, 1), t_base=10.0,
        note="TN Rabi/rainfed ragi (Oct-Feb)",
    ),
    ("0105", "Whole Year"): dict(
        s=(6, 1, 0), e=(5, 31, 1), veg=(6, 1, 0, 10, 31, 0), flw=(11, 1, 0, 2, 28, 1), t_base=10.0,
        note="DES Whole Year ragi reporting",
    ),
    # Sugarcane (0401) — 12-month crop
    ("0401", "Whole Year"): dict(
        s=(6, 1, 0), e=(5, 31, 1), veg=(6, 1, 0, 11, 30, 0), flw=(12, 1, 0, 3, 31, 1), t_base=12.0,
        note="12-month sugarcane (veg=grand growth Jun-Nov, flw=maturity/ripening Dec-Mar)",
    ),
    # Cotton(Lint) (1101) — 150-180 day crop
    ("1101", "Kharif"): dict(
        s=(6, 1, 0), e=(11, 30, 0), veg=(6, 1, 0, 8, 31, 0), flw=(9, 1, 0, 10, 31, 0), t_base=10.0,
        note="TN Kharif cotton (Jun-Nov; boll formation Sep-Oct)",
    ),
    ("1101", "Rabi"): dict(
        s=(9, 15, 0), e=(3, 15, 1), veg=(9, 15, 0, 11, 15, 0), flw=(11, 16, 0, 1, 31, 1), t_base=10.0,
        note="TN Winter-irrigated/NE monsoon cotton (mid-Sep to mid-Mar)",
    ),
    ("1101", "Whole Year"): dict(
        s=(6, 1, 0), e=(5, 31, 1), veg=(6, 1, 0, 11, 30, 0), flw=(12, 1, 0, 3, 31, 1), t_base=10.0,
        note="DES Whole Year cotton reporting",
    ),
}

# Generic seasonal weather windows for long-term crop-recommendation normals (all 40 crops)
GENERIC_SEASON_WINDOWS = {
    "Kharif": ((6, 1, 0), (10, 31, 0)),
    "Rabi": ((10, 1, 0), (2, 28, 1)),
    "Summer": ((1, 1, 1), (5, 31, 1)),
    "Whole Year": ((6, 1, 0), (5, 31, 1)),
}


def make_dt(year: int, mm: int, dd: int, yoff: int) -> pd.Timestamp:
    yr = year + yoff
    # Clamp Feb 28 safely (ignore Feb 29 nuance or extend to month end cleanly)
    if mm == 2 and dd == 28 and pd.Timestamp(yr, 1, 1).is_leap_year:
        dd = 29
    return pd.Timestamp(yr, mm, dd)


def max_dry_spell(rain_series: pd.Series, threshold_mm: float = 1.0) -> float:
    """Longest consecutive run of days with rainfall < threshold_mm (ignores trailing NaN blocks)."""
    vals = rain_series.values
    if len(vals) == 0 or np.all(np.isnan(vals)):
        return np.nan
    max_run = cur = 0
    for v in vals:
        if np.isnan(v):
            cur = 0
        elif v < threshold_mm:
            cur += 1
            if cur > max_run:
                max_run = cur
        else:
            cur = 0
    return float(max_run)


def build_shc_31(cw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    p_map = dict(zip(cw["lgd_district_code"].astype(str), cw["harmonized_parent_lgd_code"].astype(str)))
    name_map = dict(zip(cw["harmonized_parent_lgd_code"].astype(str), cw["harmonized_parent_name"].astype(str)))

    shc = pd.read_csv(RAW_DIR / "shc_tn_district_agg_raw.csv", dtype={"district_code": str})
    cov = pd.read_csv(RAW_DIR / "shc_tn_district_coverage_raw.csv", dtype={"district_code": str})
    shc["sample_sum"] = pd.to_numeric(shc["sample_sum"], errors="coerce").fillna(0).astype(int)
    shc["harmonized_dist_code"] = shc["district_code"].map(p_map)
    cov["harmonized_dist_code"] = cov["district_code"].map(p_map)

    assert shc["harmonized_dist_code"].isna().sum() == 0, "Unmapped SHC district_code!"

    # Aggregate raw counts across 2023-24 + 2024-25 AND merged split districts FIRST (sample-weighted!)
    agg = (
        shc.groupby(["harmonized_dist_code", "nutrient_name", "nutrient_level"], as_index=False)["sample_sum"]
        .sum()
    )
    tot = agg.groupby(["harmonized_dist_code", "nutrient_name"], as_index=False)["sample_sum"].sum().rename(
        columns={"sample_sum": "nutrient_total"}
    )
    agg = agg.merge(tot, on=["harmonized_dist_code", "nutrient_name"], how="left")
    agg["pct"] = agg["sample_sum"] / agg["nutrient_total"].where(agg["nutrient_total"] > 0, np.nan)

    # Exact feature mapping (all 12 SHC parameters!)
    feat_specs = [
        ("Nitrogen", "Low", "shc_n_low_pct"),
        ("Nitrogen", "Medium", "shc_n_med_pct"),
        ("Nitrogen", "High", "shc_n_high_pct"),
        ("Phosphorus", "Low", "shc_p_low_pct"),
        ("Phosphorus", "Medium", "shc_p_med_pct"),
        ("Phosphorus", "High", "shc_p_high_pct"),
        ("Potassium", "Low", "shc_k_low_pct"),
        ("Potassium", "Medium", "shc_k_med_pct"),
        ("Potassium", "High", "shc_k_high_pct"),
        ("Organic Carbon", "Low", "shc_oc_low_pct"),
        ("Organic Carbon", "Medium", "shc_oc_med_pct"),
        ("Organic Carbon", "High", "shc_oc_high_pct"),
        ("Soil Ph", "Acidic", "shc_ph_acid_pct"),
        ("Soil Ph", "Neutral", "shc_ph_neutral_pct"),
        ("Soil Ph", "Alkaline", "shc_ph_alk_pct"),
        ("Electrical Conductivity", "Saline", "shc_ec_saline_pct"),
        ("Sulphur", "Deficient", "shc_s_def_pct"),
        ("Zinc", "Deficient", "shc_zn_def_pct"),
        ("Iron", "Deficient", "shc_fe_def_pct"),
        ("Copper", "Deficient", "shc_cu_def_pct"),
        ("Boron", "Deficient", "shc_b_def_pct"),
        ("Manganese", "Deficient", "shc_mn_def_pct"),
    ]

    d31_codes = sorted(cw.loc[cw["is_urban_chennai"] != "True", "harmonized_parent_lgd_code"].unique())
    out = pd.DataFrame({"harmonized_dist_code": d31_codes})
    out["harmonized_dist_name"] = out["harmonized_dist_code"].map(name_map)

    for n_name, n_lvl, col_name in feat_specs:
        sub = agg[(agg["nutrient_name"] == n_name) & (agg["nutrient_level"] == n_lvl)][
            ["harmonized_dist_code", "pct"]
        ].rename(columns={"pct": col_name})
        out = out.merge(sub, on="harmonized_dist_code", how="left")
        out[col_name] = out[col_name].fillna(0.0)

    # Sample counts (mean across the 12 nutrients + exact Nitrogen count + blocks + villages)
    cnt_mean = tot.groupby("harmonized_dist_code", as_index=False)["nutrient_total"].mean().rename(
        columns={"nutrient_total": "shc_sample_count"}
    )
    cnt_mean["shc_sample_count"] = cnt_mean["shc_sample_count"].round().astype(int)
    cnt_n = tot[tot["nutrient_name"] == "Nitrogen"][["harmonized_dist_code", "nutrient_total"]].rename(
        columns={"nutrient_total": "shc_nitrogen_sample_count"}
    )
    cov_agg = cov.groupby("harmonized_dist_code", as_index=False).agg(
        shc_n_blocks=("n_blocks", "sum"),
        shc_n_villages=("n_villages", "sum"),
        shc_n_child_districts_merged=("district_code", "nunique"),
    )
    out = out.merge(cnt_mean, on="harmonized_dist_code", how="left")
    out = out.merge(cnt_n, on="harmonized_dist_code", how="left")
    out = out.merge(cov_agg, on="harmonized_dist_code", how="left")
    out["shc_years_pooled"] = "2023-24;2024-25"
    out = out.sort_values("harmonized_dist_code").reset_index(drop=True)
    assert len(out) == 31, f"Expected 31 SHC districts, got {len(out)}"
    out.to_csv(PROCESSED_DIR / "tn_shc_district_31.csv", index=False)

    # Verify sum of N Low+Med+High == 1.0 for every district
    n_sum_err = ((out["shc_n_low_pct"] + out["shc_n_med_pct"] + out["shc_n_high_pct"]) - 1.0).abs().max()
    stats = {
        "n_districts": len(out),
        "total_samples_nitrogen": int(out["shc_nitrogen_sample_count"].sum()),
        "min_sample_count": int(out["shc_sample_count"].min()),
        "max_sample_count": int(out["shc_sample_count"].max()),
        "max_n_prop_sum_error": float(n_sum_err),
    }
    return out, stats


def build_cgwb_seasonal(cw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    p_map = dict(zip(cw["lgd_district_code"].astype(str), cw["harmonized_parent_lgd_code"].astype(str)))
    name_map = dict(zip(cw["harmonized_parent_lgd_code"].astype(str), cw["harmonized_parent_name"].astype(str)))

    cg = pd.read_csv(RAW_DIR / "cgwb_tn_raw.csv", dtype={"district_code": str})
    raw_rows = len(cg)
    cg["dc"] = cg["district_code"].map(lambda x: str(int(float(x))))
    # Drop urban Chennai (568)
    cg = cg[cg["dc"] != "568"].copy()
    rows_no_chennai = len(cg)
    cg["harmonized_dist_code"] = cg["dc"].map(p_map)
    cg["currentlevel"] = pd.to_numeric(cg["currentlevel"], errors="coerce")
    cg["date"] = pd.to_datetime(cg["date"])
    cg = cg[cg["currentlevel"].notna()].copy()
    cg["station_uid"] = cg["dc"] + "::" + cg["station_name"].astype(str).str.strip()

    # Deduplicate same station-date readings if any (average)
    cg_st = cg.groupby(["station_uid", "harmonized_dist_code", "date"], as_index=False)["currentlevel"].mean()
    # Reference 2013-2023 station median (EXPLICITLY marked as full-period ref — NOT fed into yield master!)
    st_med = cg_st.groupby("station_uid", as_index=False)["currentlevel"].median().rename(
        columns={"currentlevel": "station_med_2013_23_m"}
    )
    cg_st = cg_st.merge(st_med, on="station_uid", how="left")
    cg_st["station_anom_ref_2013_23_m"] = cg_st["currentlevel"] - cg_st["station_med_2013_23_m"]

    # Map calendar date to Tamil Nadu agricultural windows (preseason, Kharif, Rabi, Summer, Whole Year)
    cg_st["cal_y"] = cg_st["date"].dt.year
    cg_st["cal_m"] = cg_st["date"].dt.month

    records = []
    for y in range(2009, 2025):  # agri_year 2009-10 .. 2024-25
        season_defs = {
            "preseason": (pd.Timestamp(y, 4, 1), pd.Timestamp(y, 5, 31)),
            "Kharif": (pd.Timestamp(y, 6, 1), pd.Timestamp(y, 10, 31)),
            "Rabi": (pd.Timestamp(y, 11, 1), pd.Timestamp(y + 1, 2, 28 if not pd.Timestamp(y + 1, 1, 1).is_leap_year else 29)),
            "Summer": (pd.Timestamp(y + 1, 1, 1), pd.Timestamp(y + 1, 5, 31)),
            "Whole Year": (pd.Timestamp(y, 6, 1), pd.Timestamp(y + 1, 5, 31)),
        }
        for seas, (d0, d1) in season_defs.items():
            sub = cg_st[(cg_st["date"] >= d0) & (cg_st["date"] <= d1)]
            if len(sub) == 0:
                continue
            g = sub.groupby("harmonized_dist_code", as_index=False).agg(
                gw_depth_m=("currentlevel", "mean"),
                gw_depth_median_m=("currentlevel", "median"),
                gw_anom_ref_2013_23_m=("station_anom_ref_2013_23_m", "mean"),
                gw_n_obs=("currentlevel", "size"),
                gw_n_stations=("station_uid", "nunique"),
            )
            g["start_year"] = y
            g["year_label"] = f"{y}-{y + 1}"
            g["window_name"] = seas
            records.append(g)

    gw_all = pd.concat(records, ignore_index=True)
    # Pivot preseason alongside seasonal rows so each (year, dist, season) has both preseason and in-season depth
    pre = gw_all[gw_all["window_name"] == "preseason"][[
        "start_year", "harmonized_dist_code", "gw_depth_m", "gw_anom_ref_2013_23_m", "gw_n_stations"
    ]].rename(columns={
        "gw_depth_m": "gw_depth_preseason_m",
        "gw_anom_ref_2013_23_m": "gw_anom_preseason_ref_2013_23_m",
        "gw_n_stations": "gw_n_stations_preseason",
    })
    seas_df = gw_all[gw_all["window_name"] != "preseason"].rename(columns={
        "window_name": "canonical_season",
        "gw_depth_m": "gw_depth_season_m",
        "gw_anom_ref_2013_23_m": "gw_anom_season_ref_2013_23_m",
        "gw_n_stations": "gw_n_stations_season",
    })
    gw_out = seas_df.merge(pre, on=["start_year", "harmonized_dist_code"], how="outer")
    # Drop orphan preseason-only rows where canonical_season is NaN
    gw_out = gw_out[gw_out["canonical_season"].notna()].copy()
    gw_out["harmonized_dist_name"] = gw_out["harmonized_dist_code"].map(name_map)
    gw_out["year_label"] = gw_out["start_year"].astype(int).map(lambda y: f"{y}-{y + 1}")
    gw_out["anom_leakage_warning"] = "ref_2013_23_uses_full_period_station_median_do_not_use_in_forward_cv"

    cols = [
        "start_year", "year_label", "harmonized_dist_code", "harmonized_dist_name", "canonical_season",
        "gw_depth_preseason_m", "gw_depth_season_m", "gw_depth_median_m",
        "gw_anom_preseason_ref_2013_23_m", "gw_anom_season_ref_2013_23_m",
        "gw_n_obs", "gw_n_stations_season", "gw_n_stations_preseason", "anom_leakage_warning",
    ]
    gw_out = gw_out[cols].sort_values(["start_year", "harmonized_dist_code", "canonical_season"]).reset_index(drop=True)
    gw_out.to_csv(PROCESSED_DIR / "tn_cgwb_seasonal.csv", index=False)

    stats = {
        "raw_rows": raw_rows,
        "rows_excl_chennai": rows_no_chennai,
        "dedup_station_date_rows": len(cg_st),
        "n_unique_stations": int(cg_st["station_uid"].nunique()),
        "n_districts": int(gw_out["harmonized_dist_code"].nunique()),
        "seasonal_rows": len(gw_out),
        "years_covered": sorted(gw_out["year_label"].unique().tolist()),
    }
    return gw_out, stats


def build_weather_seasonal(daily: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    daily = daily.copy()
    daily["date"] = pd.to_datetime(daily["date"])
    # Save window definitions table for reproducibility
    win_rows = []
    for (cc, seas), spec in CROP_STAGE_WINDOWS.items():
        win_rows.append({
            "canonical_crop_code": cc,
            "canonical_crop_name": PRINCIPAL_6[cc],
            "window_key": seas,
            "season_start": f"{spec['s'][0]:02d}-{spec['s'][1]:02d} (Y+{spec['s'][2]})",
            "season_end": f"{spec['e'][0]:02d}-{spec['e'][1]:02d} (Y+{spec['e'][2]})",
            "veg_stage": f"{spec['veg'][0]:02d}-{spec['veg'][1]:02d}(Y+{spec['veg'][2]}) to {spec['veg'][3]:02d}-{spec['veg'][4]:02d}(Y+{spec['veg'][5]})",
            "flower_stage": f"{spec['flw'][0]:02d}-{spec['flw'][1]:02d}(Y+{spec['flw'][2]}) to {spec['flw'][3]:02d}-{spec['flw'][4]:02d}(Y+{spec['flw'][5]})",
            "t_base_c": spec["t_base"],
            "note": spec["note"],
        })
    win_df = pd.DataFrame(win_rows)
    win_df.to_csv(INTERIM_DIR / "tn_crop_weather_windows.csv", index=False)

    weather_params = [
        "T2M", "T2M_MAX", "T2M_MIN", "PRECTOTCORR",
        "RH2M", "WS2M", "ALLSKY_SFC_SW_DWN", "GWETTOP", "GWETROOT",
    ]

    # Index daily by district for fast slicing
    by_dist = {dc: grp.sort_values("date").reset_index(drop=True) for dc, grp in daily.groupby("harmonized_dist_code")}
    out_rows = []

    for y in range(2009, 2025):  # 2009-10 .. 2024-25
        for (cc, win_key), spec in CROP_STAGE_WINDOWS.items():
            # Restrict Rice annual_merged to 2009-2016 and Rice seasonal_split to 2017-2024
            if cc == "0101" and win_key == "annual_merged" and y > 2016:
                continue
            if cc == "0101" and win_key != "annual_merged" and y < 2017:
                continue

            d0 = make_dt(y, *spec["s"])
            d1 = make_dt(y, *spec["e"])
            v0 = make_dt(y, spec["veg"][0], spec["veg"][1], spec["veg"][2])
            v1 = make_dt(y, spec["veg"][3], spec["veg"][4], spec["veg"][5])
            f0 = make_dt(y, spec["flw"][0], spec["flw"][1], spec["flw"][2])
            f1 = make_dt(y, spec["flw"][3], spec["flw"][4], spec["flw"][5])
            t_base = spec["t_base"]
            expected_days = (d1 - d0).days + 1
            canon_season = "Kharif" if win_key == "annual_merged" else win_key
            gran = "annual_merged" if win_key == "annual_merged" else "seasonal_split"

            for dc, ddf in by_dist.items():
                w = ddf[(ddf["date"] >= d0) & (ddf["date"] <= d1)]
                wv = ddf[(ddf["date"] >= v0) & (ddf["date"] <= v1)]
                wf = ddf[(ddf["date"] >= f0) & (ddf["date"] <= f1)]

                total_cells = expected_days * len(weather_params)
                non_null_cells = int(w[weather_params].notna().sum().sum()) if len(w) else 0
                comp_frac = non_null_cells / total_cells if total_cells > 0 else 0.0

                tmean_daily = (w["T2M_MAX"] + w["T2M_MIN"]) / 2.0
                gdd = float(np.nansum(np.maximum(0.0, tmean_daily - t_base))) if tmean_daily.notna().any() else np.nan
                heat35 = float((w["T2M_MAX"] > 35.0).sum()) if w["T2M_MAX"].notna().any() else np.nan
                rain_tot = float(w["PRECTOTCORR"].sum(min_count=1))
                rain_veg = float(wv["PRECTOTCORR"].sum(min_count=1))
                rain_flw = float(wf["PRECTOTCORR"].sum(min_count=1))
                heavy_rain = float((w["PRECTOTCORR"] >= 50.0).sum()) if w["PRECTOTCORR"].notna().any() else np.nan

                out_rows.append({
                    "start_year": y,
                    "year_label": f"{y}-{y + 1}",
                    "harmonized_dist_code": str(dc),
                    "canonical_crop_code": cc,
                    "canonical_crop_name": PRINCIPAL_6[cc],
                    "canonical_season": canon_season,
                    "season_granularity": gran,
                    "window_start": d0.strftime("%Y-%m-%d"),
                    "window_end": d1.strftime("%Y-%m-%d"),
                    "expected_days": expected_days,
                    "observed_days": int(len(w)),
                    "rain_total_mm": rain_tot,
                    "rain_veg_mm": rain_veg,
                    "rain_flower_mm": rain_flw,
                    "heavy_rain_days_ge50mm": heavy_rain,
                    "max_dry_spell_days": max_dry_spell(w["PRECTOTCORR"], 1.0),
                    "tmean_c": float(w["T2M"].mean()),
                    "tmax_mean_c": float(w["T2M_MAX"].mean()),
                    "tmin_mean_c": float(w["T2M_MIN"].mean()),
                    "gdd_season": gdd,
                    "heat_days_gt35c": heat35,
                    "rh_mean_pct": float(w["RH2M"].mean()),
                    "ws2m_mean_ms": float(w["WS2M"].mean()),
                    "solar_mean_mj_m2": float(w["ALLSKY_SFC_SW_DWN"].mean()),
                    "gwettop_mean": float(w["GWETTOP"].mean()),
                    "gwetroot_mean": float(w["GWETROOT"].mean()),
                    "gwetroot_veg_mean": float(wv["GWETROOT"].mean()),
                    "gwetroot_flower_mean": float(wf["GWETROOT"].mean()),
                    "weather_completeness_frac": round(comp_frac, 6),
                })

    w_seas = pd.DataFrame(out_rows).sort_values(
        ["start_year", "harmonized_dist_code", "canonical_crop_code", "canonical_season"]
    ).reset_index(drop=True)
    w_seas.to_parquet(PROCESSED_DIR / "tn_weather_seasonal.parquet", index=False)

    # Also build generic long-term seasonal weather normals (2009-10..2024-25) for Crop Recommendation master
    norm_rows = []
    for y in range(2009, 2025):
        for seas, (s_tup, e_tup) in GENERIC_SEASON_WINDOWS.items():
            d0 = make_dt(y, *s_tup)
            d1 = make_dt(y, *e_tup)
            sub = daily[(daily["date"] >= d0) & (daily["date"] <= d1)]
            g = sub.groupby("harmonized_dist_code", as_index=False).agg(
                rain_total_mm=("PRECTOTCORR", lambda x: x.sum(min_count=1)),
                tmean_c=("T2M", "mean"),
                tmax_mean_c=("T2M_MAX", "mean"),
                tmin_mean_c=("T2M_MIN", "mean"),
                rh_mean_pct=("RH2M", "mean"),
                ws2m_mean_ms=("WS2M", "mean"),
                solar_mean_mj_m2=("ALLSKY_SFC_SW_DWN", "mean"),
                gwettop_mean=("GWETTOP", "mean"),
                gwetroot_mean=("GWETROOT", "mean"),
            )
            g["canonical_season"] = seas
            g["start_year"] = y
            norm_rows.append(g)
    w_norm_yr = pd.concat(norm_rows, ignore_index=True)
    w_norm = (
        w_norm_yr.groupby(["harmonized_dist_code", "canonical_season"], as_index=False)
        .agg(
            norm_rain_total_mm=("rain_total_mm", "mean"),
            norm_rain_std_mm=("rain_total_mm", "std"),
            norm_tmean_c=("tmean_c", "mean"),
            norm_tmax_mean_c=("tmax_mean_c", "mean"),
            norm_tmin_mean_c=("tmin_mean_c", "mean"),
            norm_rh_mean_pct=("rh_mean_pct", "mean"),
            norm_ws2m_mean_ms=("ws2m_mean_ms", "mean"),
            norm_solar_mean_mj_m2=("solar_mean_mj_m2", "mean"),
            norm_gwettop_mean=("gwettop_mean", "mean"),
            norm_gwetroot_mean=("gwetroot_mean", "mean"),
            norm_n_years=("start_year", "nunique"),
        )
    )
    return w_seas, w_norm, win_df


def build_masters(
    apy: pd.DataFrame,
    irrig: pd.DataFrame,
    shc: pd.DataFrame,
    gw: pd.DataFrame,
    w_seas: pd.DataFrame,
    w_norm: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    info: dict = {}

    # Base exclusion of urban Chennai (568) across BOTH master tables
    apy_ag = apy[apy["harmonized_dist_code"] != "568"].copy()
    info["apy_total_rows"] = len(apy)
    info["apy_excl_chennai"] = len(apy_ag)
    assert apy_ag["harmonized_dist_code"].nunique() == 31

    # Prepare irrigation lookup (exact_crop_season -> all_season fallback) + district shares
    exact_i = irrig[irrig["irrig_granularity"] == "crop_season"][[
        "start_year", "harmonized_dist_code", "canonical_crop_code", "canonical_crop_name", "canonical_season",
        "crop_irrig_ratio", "was_clipped_gt_1",
    ]].copy()
    fall_i = irrig[irrig["canonical_season"] == "All Season"][[
        "start_year", "harmonized_dist_code", "canonical_crop_code", "canonical_crop_name",
        "crop_irrig_ratio", "was_clipped_gt_1",
    ]].copy()
    dist_shares = (
        irrig[[
            "start_year", "harmonized_dist_code",
            "net_irrigated_area_ha", "gross_irrigated_area_ha", "irrigation_intensity",
            "canal_share_net", "tank_share_net", "tubewell_share_net",
            "other_well_share_net", "well_total_share_net", "other_source_share_net",
        ]]
        .drop_duplicates(subset=["start_year", "harmonized_dist_code"])
        .copy()
    )

    # Carry forward 2023-24 irrigation explicitly to 2024-25 (irrig_is_carried_forward = True)
    exact_23 = exact_i[exact_i["start_year"] == 2023].copy()
    exact_23["start_year"] = 2024
    exact_23["irrig_is_carried_forward"] = True
    exact_i["irrig_is_carried_forward"] = False
    exact_i_ext = pd.concat([exact_i, exact_23], ignore_index=True)

    fall_23 = fall_i[fall_i["start_year"] == 2023].copy()
    fall_23["start_year"] = 2024
    fall_23["irrig_is_carried_forward"] = True
    fall_i["irrig_is_carried_forward"] = False
    fall_i_ext = pd.concat([fall_i, fall_23], ignore_index=True)

    dist_23 = dist_shares[dist_shares["start_year"] == 2023].copy()
    dist_23["start_year"] = 2024
    dist_23["dist_irrig_shares_carried_forward"] = True
    dist_shares["dist_irrig_shares_carried_forward"] = False
    dist_shares_ext = pd.concat([dist_shares, dist_23], ignore_index=True)

    # ------------------------------------------------------------------
    # MASTER 1: tn_yield_aayc_master.parquet (6 locked crops, 31 dists)
    # ------------------------------------------------------------------
    m1 = apy_ag[apy_ag["canonical_crop_code"].isin(PRINCIPAL_6.keys())].copy()
    info["m1_rows_6crops_pre_filter"] = len(m1)

    # Locked rule: exclude corrupted Cotton 2017-2018 (1,000x drop in DES & UPAG!)
    cotton_17_mask = (m1["canonical_crop_code"] == "1101") & (m1["start_year"] == 2017)
    info["m1_dropped_cotton_2017_18"] = int(cotton_17_mask.sum())
    m1 = m1[~cotton_17_mask].copy()

    # Keep remaining rare anomalies flagged explicitly (3 zero-prod Rice rows, 1 Groundnut >8 t/ha)
    info["m1_remaining_flagged_anomalies"] = m1[m1["is_yield_anomaly"]][
        ["year_label", "harmonized_dist_name", "canonical_crop_name", "canonical_season", "yield_t_ha", "anomaly_reason"]
    ].to_dict("records")

    # Tag Rice season_granularity
    m1["season_granularity"] = np.where(
        (m1["canonical_crop_code"] == "0101") & (m1["start_year"] <= 2016),
        "annual_merged",
        "seasonal_split",
    )

    # Join weather strictly on (start_year, dist, crop_code, season, season_granularity)
    w_cols = [
        "start_year", "harmonized_dist_code", "canonical_crop_code", "canonical_season", "season_granularity",
        "window_start", "window_end", "expected_days", "observed_days",
        "rain_total_mm", "rain_veg_mm", "rain_flower_mm", "heavy_rain_days_ge50mm", "max_dry_spell_days",
        "tmean_c", "tmax_mean_c", "tmin_mean_c", "gdd_season", "heat_days_gt35c",
        "rh_mean_pct", "ws2m_mean_ms", "solar_mean_mj_m2",
        "gwettop_mean", "gwetroot_mean", "gwetroot_veg_mean", "gwetroot_flower_mean",
        "weather_completeness_frac",
    ]
    m1 = m1.merge(
        w_seas[w_cols],
        on=["start_year", "harmonized_dist_code", "canonical_crop_code", "canonical_season", "season_granularity"],
        how="left",
    )

    # Join crop-level irrigation ratio (exact season -> all-season fallback; 2024 carried forward from 2023)
    m1 = m1.merge(
        exact_i_ext,
        on=["start_year", "harmonized_dist_code", "canonical_crop_code", "canonical_crop_name", "canonical_season"],
        how="left",
    )
    m1["irrig_join_level"] = np.where(m1["crop_irrig_ratio"].notna(), "exact_crop_season", "unmatched")
    fb = m1[["start_year", "harmonized_dist_code", "canonical_crop_code", "canonical_crop_name"]].merge(
        fall_i_ext,
        on=["start_year", "harmonized_dist_code", "canonical_crop_code", "canonical_crop_name"],
        how="left",
    )
    need_fb = m1["crop_irrig_ratio"].isna() & fb["crop_irrig_ratio"].notna()
    for c in ("crop_irrig_ratio", "was_clipped_gt_1", "irrig_is_carried_forward"):
        m1.loc[need_fb, c] = fb.loc[need_fb, c].values
    m1.loc[need_fb, "irrig_join_level"] = "all_season_crop_fallback"
    m1["irrig_is_carried_forward"] = m1["irrig_is_carried_forward"].fillna(False).astype(bool)

    # Join district irrigation source shares
    m1 = m1.merge(dist_shares_ext, on=["start_year", "harmonized_dist_code"], how="left")
    m1["dist_irrig_shares_carried_forward"] = m1["dist_irrig_shares_carried_forward"].fillna(False).astype(bool)

    # Join static SHC soil profile (31 districts)
    shc_cols = [c for c in shc.columns if c not in ("harmonized_dist_name", "shc_n_child_districts_merged")]
    m1 = m1.merge(shc[shc_cols], on="harmonized_dist_code", how="left")
    m1["shc_is_static_2023_25_proxy"] = True

    # Join LEAK-FREE raw CGWB groundwater depth ONLY (exclude full-period 2013-23 median anomaly!)
    gw_clean = gw[[
        "start_year", "harmonized_dist_code", "canonical_season",
        "gw_depth_preseason_m", "gw_depth_season_m", "gw_n_stations_season", "gw_n_stations_preseason",
    ]].copy()
    # Map Summer/Kharif/Rabi/Whole Year cleanly (note annual_merged Rice uses Whole Year gw window)
    gw_wy = gw_clean[gw_clean["canonical_season"] == "Whole Year"].drop(columns=["canonical_season"]).rename(
        columns={
            "gw_depth_preseason_m": "gw_depth_preseason_m_wy",
            "gw_depth_season_m": "gw_depth_season_m_wy",
            "gw_n_stations_season": "gw_n_stations_season_wy",
            "gw_n_stations_preseason": "gw_n_stations_preseason_wy",
        }
    )
    m1 = m1.merge(gw_clean, on=["start_year", "harmonized_dist_code", "canonical_season"], how="left")
    m1 = m1.merge(gw_wy, on=["start_year", "harmonized_dist_code"], how="left")
    use_wy = m1["season_granularity"] == "annual_merged"
    for base_c in ("gw_depth_preseason_m", "gw_depth_season_m", "gw_n_stations_season", "gw_n_stations_preseason"):
        m1.loc[use_wy, base_c] = m1.loc[use_wy, f"{base_c}_wy"]
        m1 = m1.drop(columns=[f"{base_c}_wy"])
    m1["gw_missing_flag"] = m1["gw_depth_season_m"].isna() & m1["gw_depth_preseason_m"].isna()

    # Drop target-derived helper columns (`area_ha`, `production_t` — keep strictly NO target-derived features!)
    # Wait: keep `area_ha` only in a separate note? Better to DROP production_t & area_ha from feature matrix,
    # keeping ONLY yield_t_ha as the sole target (can always re-join area weights from tn_apy_clean.csv via PK!).
    m1 = m1.drop(columns=[
        "area_ha", "production_t", "n_raw_rows_merged", "n_raw_districts_merged",
        "raw_seasons_merged", "raw_crop_names_merged", "unit_conversion_applied",
        "is_non_tonne_unit", "crop_code_imputed", "is_urban_chennai", "is_zero_production",
    ])

    # Compute raw overall feature completeness fraction (for AAYC lambda_completeness input!)
    env_feature_cols = [
        "rain_total_mm", "rain_veg_mm", "rain_flower_mm", "max_dry_spell_days",
        "tmean_c", "tmax_mean_c", "tmin_mean_c", "gdd_season", "heat_days_gt35c",
        "rh_mean_pct", "ws2m_mean_ms", "solar_mean_mj_m2", "gwettop_mean", "gwetroot_mean",
        "crop_irrig_ratio", "canal_share_net", "tank_share_net", "well_total_share_net",
        "shc_n_low_pct", "shc_p_low_pct", "shc_k_low_pct", "shc_oc_low_pct", "shc_ph_acid_pct", "shc_zn_def_pct",
        "gw_depth_preseason_m", "gw_depth_season_m",
    ]
    m1["feat_completeness_frac"] = m1[env_feature_cols].notna().mean(axis=1)
    m1["is_post_2019_merged_dist"] = m1["harmonized_dist_code"].isin(["574", "579", "592", "595", "596"]) & (m1["start_year"] >= 2019)

    info["m1_unmatched_weather_rows"] = int(m1["window_start"].isna().sum())
    if info["m1_unmatched_weather_rows"] > 0:
        unm = m1[m1["window_start"].isna()][["canonical_crop_code", "canonical_crop_name", "canonical_season", "season_granularity", "year_label"]].value_counts().head(10).to_dict()
        print("WARNING unmatched weather rows:", unm)
    m1 = m1.sort_values(
        ["start_year", "harmonized_dist_code", "canonical_crop_code", "canonical_season"]
    ).reset_index(drop=True)
    m1.to_parquet(PROCESSED_DIR / "tn_yield_aayc_master.parquet", index=False)
    info["m1_final_rows"] = len(m1)
    info["m1_final_cols"] = len(m1.columns)
    info["m1_irrig_join_levels"] = m1["irrig_join_level"].value_counts().to_dict()
    info["m1_rice_granularity"] = m1[m1["canonical_crop_code"] == "0101"]["season_granularity"].value_counts().to_dict()
    info["m1_2024_carried_forward"] = int(m1.loc[m1["start_year"] == 2024, "irrig_is_carried_forward"].sum())
    info["m1_2024_total"] = int((m1["start_year"] == 2024).sum())

    # ------------------------------------------------------------------
    # MASTER 2: tn_crop_reco_master.parquet (full 40-crop panel, excl. Coconut non-tonne & Cotton 2017-18)
    # ------------------------------------------------------------------
    rec_src = apy_ag.copy()
    n_coconut = int(rec_src["is_non_tonne_unit"].sum())
    info["m2_excluded_coconut_non_tonne_rows"] = n_coconut
    info["m2_excluded_cotton_2017_18_rows"] = int(((rec_src["canonical_crop_code"] == "1101") & (rec_src["start_year"] == 2017)).sum())
    rec_src = rec_src[~rec_src["is_non_tonne_unit"]].copy()
    rec_src = rec_src[~((rec_src["canonical_crop_code"] == "1101") & (rec_src["start_year"] == 2017))].copy()
    # Keep distinct clean years count per district (31 ag dists, 16 yrs = 2009-10..2024-25)
    m2 = (
        rec_src.groupby(
            ["harmonized_dist_code", "harmonized_dist_name", "canonical_crop_code", "canonical_crop_name", "canonical_season"],
            as_index=False,
        )
        .agg(
            n_years_grown=("start_year", "nunique"),
            first_year=("start_year", "min"),
            last_year=("start_year", "max"),
            total_area_ha=("area_ha", "sum"),
            mean_area_ha=("area_ha", "mean"),
            mean_yield_t_ha=("yield_t_ha", "mean"),
            median_yield_t_ha=("yield_t_ha", "median"),
            yield_std_t_ha=("yield_t_ha", "std"),
            p10_yield_t_ha=("yield_t_ha", lambda s: s.quantile(0.10)),
            p90_yield_t_ha=("yield_t_ha", lambda s: s.quantile(0.90)),
            n_zero_prod_years=("is_zero_production", "sum"),
            n_flagged_anomaly_years=("is_yield_anomaly", "sum"),
        )
    )
    m2["years_grown_frac"] = m2["n_years_grown"] / 16.0
    m2["yield_cv"] = m2["yield_std_t_ha"] / m2["mean_yield_t_ha"].where(m2["mean_yield_t_ha"] > 0, np.nan)
    m2["is_principal_6_crop"] = m2["canonical_crop_code"].isin(PRINCIPAL_6.keys())

    # Join static SHC soil profile
    m2 = m2.merge(shc[shc_cols], on="harmonized_dist_code", how="left")

    # Join long-term seasonal weather normals (2009-10..2024-25)
    m2 = m2.merge(w_norm, on=["harmonized_dist_code", "canonical_season"], how="left")

    # Join historical mean crop irrigation ratio (2009-10..2023-24) — exact season then All Season fallback
    ir_ex_mean = (
        exact_i.groupby(["harmonized_dist_code", "canonical_crop_code", "canonical_crop_name", "canonical_season"], as_index=False)["crop_irrig_ratio"]
        .mean().rename(columns={"crop_irrig_ratio": "hist_crop_irrig_ratio"})
    )
    ir_fb_mean = (
        fall_i.groupby(["harmonized_dist_code", "canonical_crop_code", "canonical_crop_name"], as_index=False)["crop_irrig_ratio"]
        .mean().rename(columns={"crop_irrig_ratio": "hist_crop_irrig_ratio"})
    )
    m2 = m2.merge(ir_ex_mean, on=["harmonized_dist_code", "canonical_crop_code", "canonical_crop_name", "canonical_season"], how="left")
    fb2 = m2[["harmonized_dist_code", "canonical_crop_code", "canonical_crop_name"]].merge(
        ir_fb_mean, on=["harmonized_dist_code", "canonical_crop_code", "canonical_crop_name"], how="left"
    )
    m2["hist_irrig_join_level"] = np.where(m2["hist_crop_irrig_ratio"].notna(), "exact_crop_season", "unmatched")
    need_fb2 = m2["hist_crop_irrig_ratio"].isna() & fb2["hist_crop_irrig_ratio"].notna()
    m2.loc[need_fb2, "hist_crop_irrig_ratio"] = fb2.loc[need_fb2, "hist_crop_irrig_ratio"].values
    m2.loc[need_fb2, "hist_irrig_join_level"] = "all_season_crop_fallback"

    # Join district historical mean irrigation source shares
    d_sh_mean = (
        dist_shares[dist_shares["start_year"] <= 2023]
        .groupby("harmonized_dist_code", as_index=False)[
            ["canal_share_net", "tank_share_net", "well_total_share_net", "other_source_share_net", "irrigation_intensity"]
        ]
        .mean()
        .rename(columns={
            "canal_share_net": "hist_canal_share_net",
            "tank_share_net": "hist_tank_share_net",
            "well_total_share_net": "hist_well_total_share_net",
            "other_source_share_net": "hist_other_source_share_net",
            "irrigation_intensity": "hist_irrigation_intensity",
        })
    )
    m2 = m2.merge(d_sh_mean, on="harmonized_dist_code", how="left")
    m2["coconut_excluded_note"] = "Coconut (1006) excluded from t/ha suitability table (source unit is nuts/ha)"

    m2 = m2.sort_values(
        ["harmonized_dist_code", "canonical_crop_code", "canonical_crop_name", "canonical_season"]
    ).reset_index(drop=True)
    m2.to_parquet(PROCESSED_DIR / "tn_crop_reco_master.parquet", index=False)
    info["m2_final_rows"] = len(m2)
    info["m2_unique_crops"] = int(m2["canonical_crop_name"].nunique())
    info["m2_unique_districts"] = int(m2["harmonized_dist_code"].nunique())
    info["m2_final_cols"] = len(m2.columns)

    return m1, m2, info


def write_audit(
    daily: pd.DataFrame,
    centroids: pd.DataFrame,
    shc: pd.DataFrame,
    shc_stats: dict,
    gw: pd.DataFrame,
    gw_stats: dict,
    w_seas: pd.DataFrame,
    win_df: pd.DataFrame,
    m1: pd.DataFrame,
    m2: pd.DataFrame,
    info: dict,
) -> None:
    def df_md(frame: pd.DataFrame) -> str:
        cols = list(frame.columns)
        lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
        for _, row in frame.iterrows():
            vals = []
            for c in cols:
                v = row[c]
                if isinstance(v, (float, np.floating)):
                    vals.append("" if pd.isna(v) else f"{v:.3f}")
                else:
                    vals.append(str(v))
            lines.append("| " + " | ".join(vals) + " |")
        return "\n".join(lines)

    weather_params = [
        "T2M", "T2M_MAX", "T2M_MIN", "PRECTOTCORR",
        "RH2M", "WS2M", "ALLSKY_SFC_SW_DWN", "GWETTOP", "GWETROOT",
    ]
    w_miss = pd.DataFrame({
        "parameter": weather_params,
        "missing_days": [int(daily[c].isna().sum()) for c in weather_params],
        "missing_pct": [round(float(daily[c].isna().mean() * 100), 4) for c in weather_params],
        "min": [round(float(daily[c].min()), 3) for c in weather_params],
        "max": [round(float(daily[c].max()), 3) for c in weather_params],
    })

    m1_miss_rows = []
    for col in m1.columns:
        mp = float(m1[col].isna().mean() * 100)
        if mp > 0:
            m1_miss_rows.append({"column": col, "missing_count": int(m1[col].isna().sum()), "missing_pct": round(mp, 2)})
    m1_miss_df = pd.DataFrame(m1_miss_rows).sort_values("missing_pct", ascending=False) if m1_miss_rows else pd.DataFrame()

    m1_crop_tbl = m1.groupby(["canonical_crop_code", "canonical_crop_name"], as_index=False).agg(
        n_rows=("yield_t_ha", "size"),
        n_years=("start_year", "nunique"),
        n_dists=("harmonized_dist_code", "nunique"),
        mean_y_t_ha=("yield_t_ha", "mean"),
        min_y=("yield_t_ha", "min"),
        max_y=("yield_t_ha", "max"),
        irrig_cov_pct=("crop_irrig_ratio", lambda s: s.notna().mean() * 100),
        gw_cov_pct=("gw_depth_season_m", lambda s: s.notna().mean() * 100),
        mean_feat_comp=("feat_completeness_frac", "mean"),
    )

    m2_miss_rows = []
    for col in m2.columns:
        mp = float(m2[col].isna().mean() * 100)
        if mp > 0:
            m2_miss_rows.append({"column": col, "missing_count": int(m2[col].isna().sum()), "missing_pct": round(mp, 2)})
    m2_miss_df = pd.DataFrame(m2_miss_rows).sort_values("missing_pct", ascending=False) if m2_miss_rows else pd.DataFrame()

    # Verify zero forbidden leakage columns in m1 (exclude audit metadata flags)
    audit_meta_cols = {"is_yield_anomaly", "anomaly_reason"}
    forbidden_tokens = ["price", "msp", "cost", "production", "area_ha", "z_score", "anom", "trend", "yield_lag"]
    found_forbidden = [
        c for c in m1.columns
        if c not in audit_meta_cols and any(tok in c.lower() for tok in forbidden_tokens)
    ]

    # Verify SHC summary stats across 31 districts
    shc_summ = pd.DataFrame([
        {"feature": c, "min": shc[c].min(), "median": shc[c].median(), "max": shc[c].max(), "std": shc[c].std()}
        for c in [
            "shc_n_low_pct", "shc_p_low_pct", "shc_k_low_pct", "shc_oc_low_pct",
            "shc_ph_acid_pct", "shc_ph_alk_pct", "shc_ec_saline_pct",
            "shc_s_def_pct", "shc_zn_def_pct", "shc_fe_def_pct", "shc_cu_def_pct",
            "shc_b_def_pct", "shc_mn_def_pct",
        ]
    ])

    md = [
        "# AgroMatch Phase 2 — Weather, Soil, Groundwater & Master Dataset Audit",
        "",
        "Generated reproducibly by `fetch_phase2_weather.py` and `build_phase2.py` (Tamil Nadu only, **31 agricultural districts**, urban Chennai `568` excluded). **No ML models trained.**",
        "",
        "## 1. Deliverable Inventory & Row Counts",
        "",
        "| Deliverable | Rows | Columns | Coverage |",
        "|---|---:|---:|---|",
        f"| `tn_district_centroids_31.csv` | {len(centroids):,} | {len(centroids.columns)} | 31 parent districts (OSM Nominatim; cross-checked vs CGWB) |",
        f"| `tn_weather_daily_nasa.parquet` | {len(daily):,} | {len(daily.columns)} | `2009-01-01` to `2025-05-31` × 31 dists (NASA POWER AG) |",
        f"| `tn_weather_seasonal.parquet` | {len(w_seas):,} | {len(w_seas.columns)} | 6 principal crops × stage windows (`2009-10`–`2024-25`) |",
        f"| `tn_shc_district_31.csv` | {len(shc):,} | {len(shc.columns)} | 31 parent districts (pooled `2023-24` + `2024-25`, **{shc_stats['total_samples_nitrogen']:,}** N tests) |",
        f"| `tn_cgwb_seasonal.csv` | {len(gw):,} | {len(gw.columns)} | `2013-01` to `2023-03` (**{gw_stats['n_unique_stations']}** stations, 31 dists) |",
        f"| **`tn_yield_aayc_master.parquet`** | **{info['m1_final_rows']:,}** | **{info['m1_final_cols']}** | 6 locked crops, 31 dists, `2009-10`–`2024-25` (Cotton `2017-18` excluded) |",
        f"| **`tn_crop_reco_master.parquet`** | **{info['m2_final_rows']:,}** | **{info['m2_final_cols']}** | **{info['m2_unique_crops']}** crops (Coconut nuts/ha excluded), 31 dists |",
        "",
        "## 2. NASA POWER Daily Weather Audit (`-999` → `NaN`)",
        "",
        df_md(w_miss),
        "",
        f"- **Centroid sanity check (OSM vs CGWB station median):** max distance = `{centroids['diff_km_osm_vs_cgwb'].max():.1f} km`, median = `{centroids['diff_km_osm_vs_cgwb'].median():.1f} km` (all 37 raw OSM districts inside TN bounding box `8.0–13.6°N, 76.2–80.4°E`).",
        "",
        "## 3. Soil Health Card (SHC) 31-District Static Profile Audit",
        "",
        f"- Pooled raw village counts across `2023-24` + `2024-25` (**484,059** village rows → server-side exact sum **7,830,133** test-level entries across 12 nutrients, 0 unmatched LGD codes).",
        f"- District sample count range (`shc_sample_count`): min = **{shc_stats['min_sample_count']:,}**, max = **{shc_stats['max_sample_count']:,}**. Max `N_low+N_med+N_high - 1.0` rounding check = `{shc_stats['max_n_prop_sum_error']:.2e}`.",
        "",
        df_md(shc_summ),
        "",
        "> **Modeling caution:** `shc_n_low_pct` has near-zero variance across Tamil Nadu (almost every district is >97% Low N!). Keep it for completeness/documentation, and expect tree models to lean on `shc_oc_low_pct`, `shc_p_low_pct`, `shc_k_low_pct`, `shc_ph_*`, and micronutrients (`Zn`, `Fe`, `B`, `S`, `Mn`).",
        "",
        "## 4. CGWB Groundwater Audit (`2013-01-01` to `2023-03-31`)",
        "",
        f"- Raw TN rows: **{gw_stats['raw_rows']:,}** → excluding urban Chennai (`568`): **{gw_stats['rows_excl_chennai']:,}** → deduplicated station-date readings: **{gw_stats['dedup_station_date_rows']:,}** across **{gw_stats['n_unique_stations']}** stations in **31** parent districts.",
        "- Pre-2013 (`2009-10`–`2011-12`) and post-Mar 2023 (`2023-24`–`2024-25`) stay `NaN` with `gw_missing_flag = True` in `tn_yield_aayc_master.parquet`.",
        "- **Leakage firewall:** `gw_anom_*_ref_2013_23_m` (station median over 2013–2023) is kept **only** in `tn_cgwb_seasonal.csv` with an explicit warning column — **excluded** from `tn_yield_aayc_master.parquet` (recompute anomalies inside training folds from `gw_depth_*_m`!).",
        "",
        "## 5. `tn_yield_aayc_master.parquet` Breakdown & Missingness",
        "",
        f"- **Rows dropped before master:** Cotton `2017-18` = **{info['m1_dropped_cotton_2017_18']}** rows (corrupted 1,000× drop in source).",
        f"- **Rice `season_granularity` split:** `{info['m1_rice_granularity']}`",
        f"- **Irrigation join levels:** `{info['m1_irrig_join_levels']}`",
        f"- **`2024-25` irrigation carried forward from `2023-24`:** **{info['m1_2024_carried_forward']} / {info['m1_2024_total']}** rows flagged `irrig_is_carried_forward = True`.",
        "",
        "### Per-Crop Coverage & Sanity Stats",
        "",
        df_md(m1_crop_tbl),
        "",
        "### Missingness Percentages (`tn_yield_aayc_master.parquet`, columns with >0% NaN)",
        "",
        df_md(m1_miss_df) if len(m1_miss_df) else "*(Zero missing values!)*",
        "",
        f"### Remaining Flagged Anomalies in 6-Crop Master ({len(info['m1_remaining_flagged_anomalies'])} rows — inspect before training)",
        "",
        df_md(pd.DataFrame(info["m1_remaining_flagged_anomalies"])) if info["m1_remaining_flagged_anomalies"] else "*(None)*",
        "",
        "## 6. `tn_crop_reco_master.parquet` Summary & Missingness",
        "",
        f"- **Excluded before aggregation:** Coconut (`1006`) non-tonne rows = **{info['m2_excluded_coconut_non_tonne_rows']}**; Cotton `2017-18` = **{info['m2_excluded_cotton_2017_18_rows']}**.",
        f"- Final: **{info['m2_final_rows']:,}** `(district, crop, season)` rows across **{info['m2_unique_crops']}** crops and **{info['m2_unique_districts']}** districts.",
        "",
        df_md(m2_miss_df) if len(m2_miss_df) else "*(Zero missing values!)*",
        "",
        "## 7. Strict Leakage Firewall Verification",
        "",
        f"- Forbidden token scan in `tn_yield_aayc_master.parquet` (`price`, `msp`, `cost`, `production`, `area_ha`, `z_score`, `anom`, `trend`, `yield_lag`): **`{found_forbidden}`** *(empty list = PASS!)*",
        "- Weather z-scores / climatology anomalies: **NOT computed** (must be fitted strictly inside each temporal/spatial CV training fold).",
        "- Target-derived features (`area_ha`, `production_t`, same-year prices/MSP): **Excluded** from `tn_yield_aayc_master.parquet`.",
        "- Static SHC (`2023-25`) caveat: Flagged `shc_is_static_2023_25_proxy = True` — run **with vs without SHC** ablation during Phase 3!",
        "",
        "## 8. Crop-Stage Weather Windows (`tn_crop_weather_windows.csv`)",
        "",
        df_md(win_df[["canonical_crop_code", "canonical_crop_name", "window_key", "season_start", "season_end", "veg_stage", "flower_stage", "t_base_c"]]),
    ]
    (AUDIT_DIR / "phase2_audit.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    cw = pd.read_csv(INTERIM_DIR / "tn_district_crosswalk.csv", dtype=str)
    apy = pd.read_csv(INTERIM_DIR / "tn_apy_clean.csv", dtype={"harmonized_dist_code": str, "canonical_crop_code": str})
    irrig = pd.read_csv(INTERIM_DIR / "tn_irrigation_clean.csv", dtype={"harmonized_dist_code": str, "canonical_crop_code": str})
    daily = pd.read_parquet(INTERIM_DIR / "tn_weather_daily_nasa.parquet")
    daily["harmonized_dist_code"] = daily["harmonized_dist_code"].astype(str)
    centroids = pd.read_csv(INTERIM_DIR / "tn_district_centroids_31.csv", dtype={"harmonized_dist_code": str})

    shc, shc_stats = build_shc_31(cw)
    gw, gw_stats = build_cgwb_seasonal(cw)
    w_seas, w_norm, win_df = build_weather_seasonal(daily)
    m1, m2, info = build_masters(apy, irrig, shc, gw, w_seas, w_norm)
    write_audit(daily, centroids, shc, shc_stats, gw, gw_stats, w_seas, win_df, m1, m2, info)

    print("=== PHASE 2 COMPLETE ===")
    print(f"tn_shc_district_31.csv:       {len(shc)} rows | total N tests={shc_stats['total_samples_nitrogen']:,}")
    print(f"tn_cgwb_seasonal.csv:         {len(gw)} rows | stations={gw_stats['n_unique_stations']} | years={gw_stats['years_covered'][0]}..{gw_stats['years_covered'][-1]}")
    print(f"tn_weather_seasonal.parquet:  {len(w_seas)} rows")
    print(f"tn_yield_aayc_master.parquet: {info['m1_final_rows']:,} rows x {info['m1_final_cols']} cols | dropped Cotton 17-18={info['m1_dropped_cotton_2017_18']}")
    print(f"tn_crop_reco_master.parquet:  {info['m2_final_rows']:,} rows x {info['m2_final_cols']} cols | {info['m2_unique_crops']} crops")
    print(f"2024-25 irrig carried fwd:    {info['m1_2024_carried_forward']} / {info['m1_2024_total']}")
    print(f"Remaining flagged anomalies:  {len(info['m1_remaining_flagged_anomalies'])}")


if __name__ == "__main__":
    main()
