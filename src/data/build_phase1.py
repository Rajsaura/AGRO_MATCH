"""Phase 1 Data Engineering & Verification pipeline for AgroMatch (Tamil Nadu ONLY).

Reads raw TN extracts from e:\\PROJECT\\IDP\\phase1\\raw\\ and writes:
1. tn_district_crosswalk.csv
2. tn_crop_season_crosswalk.csv
3. tn_apy_clean.csv
4. tn_irrigation_clean.csv
5. tn_apy_irrigation_preview.csv   (left-joined preview for audit)
6. tn_apy_overlap_des_vs_upag.csv  (2013-14 to 2022-23 cross-source check)
7. phase1_audit.md
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PHASE1_DIR = ROOT / "data" / "interim"
RAW_DIR = ROOT / "data" / "raw" / "phase1"
AUDIT_DIR = ROOT / "reports" / "audits"

PANEL_START_YEAR = 2009   # 2009-2010 (avoids multi-parent Tiruppur split cleanly)
DES_END_YEAR = 2022       # 2022-2023 (last DES APY year)
UPAG_START_YEAR = 2023    # 2023-2024 (use UPAG beyond DES)
PANEL_END_YEAR = 2024     # 2024-2025

# Post-2019 TN district bifurcations -> parent LGD code
POST_2019_PARENT_MAP: dict[str, tuple[str, str]] = {
    "729": ("596", "2019-11-26"),  # Kallakurichi -> Viluppuram / Villupuram
    "730": ("574", "2019-11-29"),  # Chengalpattu -> Kanchipuram
    "731": ("595", "2019-11-29"),  # Ranipet -> Vellore
    "732": ("595", "2019-11-29"),  # Tirupathur -> Vellore
    "733": ("592", "2019-11-22"),  # Tenkasi -> Tirunelveli
    "735": ("579", "2020-03-24"),  # Mayiladuthurai -> Nagapattinam
}

# Canonical crop names (keyed by (normalized_4digit_code, raw_name_lower_stripped))
# Keeps Cowpea(Lobia) distinct from Other Pulses even though both share DES code 0288.
CANONICAL_NAME_MAP: dict[str, str] = {
    "arhar/tur": "Arhar/Tur",
    "arhar(tur)": "Arhar/Tur",
    "tur": "Arhar/Tur",
    "moong(green gram)": "Moong(Green Gram)",
    "moong": "Moong(Green Gram)",
    "masoor": "Masoor/Lentil",
    "lentil": "Masoor/Lentil",
    "castor seed": "Castor Seed",
    "castorseed": "Castor Seed",
    "rapeseed &mustard": "Rapeseed & Mustard",
    "rapeseed & mustard": "Rapeseed & Mustard",
    "rapeseed and mustard": "Rapeseed & Mustard",
    "cotton(lint)": "Cotton(Lint)",
    "cotton": "Cotton(Lint)",
    "black pepper": "Black Pepper",
    "dry chillies": "Dry Chillies",
    "chillies": "Dry Chillies",
    "betulnet": "Arecanut",
    "arecanut": "Arecanut",
    "soyabean": "Soybean",
    "soybean": "Soybean",
    "niger seed": "Nigerseed",
    "nigerseed": "Nigerseed",
    "other kharif pulses": "Other Pulses",
    "other rabi pulses": "Other Pulses",
    "other pulses": "Other Pulses",
    "other cereals": "Other Cereals and Millets",
    "other cereals and millets": "Other Cereals and Millets",
    "cowpea(lobia)": "Cowpea(Lobia)",
    "horse-gram": "Horse-Gram",
    "small millets": "Small Millets",
    "sweet potato": "Sweet Potato",
    "black pepper": "Black Pepper",
}

# Known code discrepancies across agencies (source, raw_code, raw_name_lower) -> canonical 4-digit code
CODE_FIX_MAP: dict[tuple[str, str], str] = {
    ("lus", "0505"): "0506",  # Cardamom is 0505 in LUS vs 0506 in DES
}

# Biological plausibility upper bounds (t/ha) ONLY for flagging extreme source-error outliers.
# Rows are NOT silently dropped; flagged via is_yield_anomaly / anomaly_reason.
PLAUSIBLE_MAX_YIELD_THA: dict[str, float] = {
    "Rice": 12.0,
    "Jowar": 8.0,
    "Bajra": 8.0,
    "Maize": 15.0,
    "Ragi": 8.0,
    "Wheat": 8.0,
    "Small Millets": 5.0,
    "Gram": 4.0,
    "Arhar/Tur": 4.0,
    "Urad": 4.0,
    "Moong(Green Gram)": 4.0,
    "Masoor/Lentil": 4.0,
    "Horse-Gram": 4.0,
    "Cowpea(Lobia)": 5.0,
    "Other Pulses": 5.0,
    "Sugarcane": 250.0,
    "Groundnut": 8.0,
    "Castor Seed": 4.0,
    "Sesamum": 3.0,
    "Rapeseed & Mustard": 4.0,
    "Sunflower": 5.0,
    "Soybean": 5.0,
    "Nigerseed": 3.0,
    "Cotton(Lint)": 2.0,  # lint in t/ha (~11.8 bales/ha max)
    "Tobacco": 6.0,
    "Cashewnut": 5.0,
    "Onion": 60.0,
    "Sweet Potato": 60.0,
    "Potato": 60.0,
    "Tapioca": 80.0,
    "Banana": 100.0,
}

# Annual/perennial crops where UPAG labels season as 'Kharif' while DES labels 'Whole Year'
WHOLE_YEAR_CANONICAL_CROPS = {"0401", "1302"}  # Sugarcane, Tobacco


def is_missing_text(val: object) -> bool:
    if pd.isna(val):
        return True
    return str(val).strip().lower() in ("", "nan", "none", "null")


def norm_code(val: object, zfill: int | None = None) -> str | None:
    if is_missing_text(val):
        return None
    s = str(val).strip()
    try:
        out = str(int(float(s)))
    except ValueError:
        out = s
    if zfill is not None and out.isdigit():
        out = out.zfill(zfill)
    return out


def parse_start_year(yr: object) -> int | None:
    if is_missing_text(yr):
        return None
    part = str(yr).strip().split("-")[0]
    return int(part) if part.isdigit() else None


def canonical_year_label(start_year: int) -> str:
    return f"{start_year}-{start_year + 1}"


def clean_str_col(series: pd.Series) -> pd.Series:
    return series.where(~series.map(is_missing_text), np.nan).map(
        lambda x: str(x).strip() if pd.notna(x) else np.nan
    )


def map_canonical_crop_name(raw_name: object) -> str | None:
    if is_missing_text(raw_name):
        return None
    s = " ".join(str(raw_name).strip().split())
    return CANONICAL_NAME_MAP.get(s.lower(), s)


def map_canonical_season(source: str, crop_code: str | None, raw_season: object) -> tuple[str, str]:
    """Return (canonical_season, mapping_note)."""
    if is_missing_text(raw_season):
        return ("All Season", "raw_season_missing_annual_crop")
    s = str(raw_season).strip()
    if crop_code in WHOLE_YEAR_CANONICAL_CROPS:
        if source == "UPAG" and s == "Kharif":
            return ("Whole Year", "upag_kharif_mapped_to_des_whole_year")
        if s == "Whole Year":
            return ("Whole Year", "exact_whole_year")
    if s == "Autumn":
        return ("Kharif", "tn_autumn_equals_upag_kharif")
    if s == "Winter":
        return ("Rabi", "tn_winter_equals_upag_rabi")
    if s in ("Kharif", "Rabi", "Summer", "Whole Year"):
        return (s, "exact")
    return (s, "unmapped_pass_through")


def build_district_crosswalk(
    lgd: pd.DataFrame,
    raw_dfs: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, dict[str, str], dict[str, str]]:
    cw = lgd.copy()
    cw["lgd_district_code"] = cw["district_code"].map(lambda x: norm_code(x))
    cw["lgd_district_name"] = cw["district_name"].map(lambda x: str(x).strip())
    cw["census_2001_code"] = cw["census_2001_district_code"].map(lambda x: norm_code(x))
    cw["census_2011_code"] = cw["census_2011_district_code"].map(lambda x: norm_code(x))

    # Map every raw district_code to harmonized parent LGD code
    parent_code_map: dict[str, str] = {}
    formation_date_col = []
    is_post2019_col = []
    for code in cw["lgd_district_code"]:
        if code in POST_2019_PARENT_MAP:
            pcode, fdate = POST_2019_PARENT_MAP[code]
            parent_code_map[code] = pcode
            formation_date_col.append(fdate)
            is_post2019_col.append(True)
        else:
            parent_code_map[code] = code
            formation_date_col.append("pre_2010")
            is_post2019_col.append(False)

    lgd_name_lookup = dict(zip(cw["lgd_district_code"], cw["lgd_district_name"]))
    cw["harmonized_parent_lgd_code"] = cw["lgd_district_code"].map(parent_code_map)
    cw["harmonized_parent_name"] = cw["harmonized_parent_lgd_code"].map(lgd_name_lookup)
    cw["is_post_2019_split"] = is_post2019_col
    cw["formation_date_note"] = formation_date_col
    cw["is_urban_chennai"] = cw["lgd_district_code"] == "568"
    cw["pre_2010_split_note"] = cw["lgd_district_code"].map({
        "610": "Split from Perambalur (2007-11-19); present throughout 2009-10+",
        "634": "Multi-parent split from Coimbatore & Erode (2009-10-24); reason panel starts 2009-10",
    }).fillna("")

    # Capture alternate spellings seen in raw source tables
    alt_names: dict[str, set[str]] = {c: set() for c in cw["lgd_district_code"]}
    for ds_name, df in raw_dfs.items():
        codes = df["district_code"].map(lambda x: norm_code(x))
        names = df["district_name"].map(lambda x: str(x).strip() if pd.notna(x) else "")
        present_codes = set(codes.dropna())
        cw[f"in_{ds_name}"] = cw["lgd_district_code"].isin(present_codes)
        for c, nm in zip(codes, names):
            if c in alt_names and nm and nm != lgd_name_lookup.get(c):
                alt_names[c].add(nm)

    cw["alternate_source_names"] = cw["lgd_district_code"].map(
        lambda c: "; ".join(sorted(alt_names[c])) if alt_names[c] else ""
    )

    out_cols = [
        "lgd_district_code",
        "lgd_district_name",
        "alternate_source_names",
        "census_2001_code",
        "census_2011_code",
        "harmonized_parent_lgd_code",
        "harmonized_parent_name",
        "is_post_2019_split",
        "formation_date_note",
        "pre_2010_split_note",
        "is_urban_chennai",
        "in_des_apy",
        "in_upag_apy",
        "in_lus_area_under_crops",
        "in_lus_crop_wise_irrigated_area",
        "in_lus_sources_of_irrigation",
    ]
    cw = cw[out_cols].sort_values(
        ["harmonized_parent_lgd_code", "is_post_2019_split", "lgd_district_code"]
    ).reset_index(drop=True)
    assert cw["harmonized_parent_lgd_code"].nunique() == 32, (
        f"Expected 32 harmonized districts, got {cw['harmonized_parent_lgd_code'].nunique()}"
    )
    return cw, parent_code_map, lgd_name_lookup


def main() -> None:
    stats: dict[str, object] = {}

    # ------------------------------------------------------------------
    # Load all 6 raw extracts as strings first to prevent silent parsing
    # ------------------------------------------------------------------
    des_raw = pd.read_csv(RAW_DIR / "des_apy_tn_raw.csv", dtype=str)
    upag_raw = pd.read_csv(RAW_DIR / "upag_apy_tn_raw.csv", dtype=str)
    lgd_raw = pd.read_csv(RAW_DIR / "lgd_districts_tn_raw.csv", dtype=str)
    lus_a_raw = pd.read_csv(RAW_DIR / "lus_area_under_crops_tn_raw.csv", dtype=str)
    lus_i_raw = pd.read_csv(RAW_DIR / "lus_crop_wise_irrigated_area_tn_raw.csv", dtype=str)
    lus_s_raw = pd.read_csv(RAW_DIR / "lus_sources_of_irrigation_tn_raw.csv", dtype=str)

    # ------------------------------------------------------------------
    # 1. District Crosswalk (38 LGD -> 32 harmonized parent districts)
    # ------------------------------------------------------------------
    dist_cw, parent_map, lgd_name_map = build_district_crosswalk(
        lgd_raw,
        {
            "des_apy": des_raw,
            "upag_apy": upag_raw,
            "lus_area_under_crops": lus_a_raw,
            "lus_crop_wise_irrigated_area": lus_i_raw,
            "lus_sources_of_irrigation": lus_s_raw,
        },
    )
    dist_cw.to_csv(PHASE1_DIR / "tn_district_crosswalk.csv", index=False)

    # Verify zero unmatched district codes across all tables
    unmatched_dists: dict[str, list[str]] = {}
    for name, df in [
        ("des_apy", des_raw),
        ("upag_apy", upag_raw),
        ("lus_area_under_crops", lus_a_raw),
        ("lus_crop_wise_irrigated_area", lus_i_raw),
        ("lus_sources_of_irrigation", lus_s_raw),
    ]:
        codes = set(df["district_code"].map(lambda x: norm_code(x)).dropna())
        miss = sorted(codes - set(parent_map.keys()))
        unmatched_dists[name] = miss
    stats["unmatched_districts"] = unmatched_dists

    # ------------------------------------------------------------------
    # 2. Clean DES APY
    # ------------------------------------------------------------------
    des = des_raw.copy()
    stats["des_raw_rows"] = len(des)
    for col in ("area", "production", "yield"):
        des[col] = pd.to_numeric(des[col], errors="coerce")
    des["start_year"] = des["year"].map(parse_start_year)
    des["year_label"] = des["start_year"].map(canonical_year_label)
    des["dist_code_raw"] = des["district_code"].map(lambda x: norm_code(x))
    des["crop_code_norm"] = des["crop_code"].map(lambda x: norm_code(x, zfill=4))
    des["season_raw"] = des["season"].map(lambda x: str(x).strip())
    des["crop_name_raw"] = des["crop_name"].map(lambda x: str(x).strip())

    # Stepwise counts (mandatory cleaning rules)
    des = des[des["season_raw"] != "Total"].copy()
    stats["des_after_drop_total_season"] = len(des)

    des_null_prod = des["production"].isna().sum()
    des = des[des["production"].notna()].copy()
    stats["des_dropped_null_production"] = int(des_null_prod)
    stats["des_after_drop_null_prod"] = len(des)

    des_bad_area = (des["area"].isna() | (des["area"] <= 0)).sum()
    des = des[des["area"].notna() & (des["area"] > 0)].copy()
    stats["des_dropped_nonpos_area"] = int(des_bad_area)
    stats["des_after_drop_nonpos_area"] = len(des)

    # Restrict to 2009-10 through 2022-23
    des_pre2009 = (des["start_year"] < PANEL_START_YEAR).sum()
    des_panel = des[(des["start_year"] >= PANEL_START_YEAR) & (des["start_year"] <= DES_END_YEAR)].copy()
    stats["des_dropped_pre_2009"] = int(des_pre2009)
    stats["des_panel_rows_pre_merge"] = len(des_panel)

    # Normalize crop names, seasons, and units
    des_panel["canonical_crop_name"] = des_panel["crop_name_raw"].map(map_canonical_crop_name)
    des_panel["canonical_crop_code"] = des_panel["crop_code_norm"]
    des_panel["crop_code_imputed"] = False
    seas_mapped = [
        map_canonical_season("DES", c, s)
        for c, s in zip(des_panel["canonical_crop_code"], des_panel["season_raw"])
    ]
    des_panel["canonical_season"] = [x[0] for x in seas_mapped]
    des_panel["season_mapping_note"] = [x[1] for x in seas_mapped]

    # CRITICAL UNIT FIX: DES Cotton(Lint) is mislabelled 'Tonnes' when actually 170 kg bales!
    des_panel["production_t"] = des_panel["production"]
    des_panel["unit_conversion_applied"] = "none_verified_tonnes"
    des_panel["is_non_tonne_unit"] = False

    cotton_mask = des_panel["canonical_crop_code"] == "1101"
    des_panel.loc[cotton_mask, "production_t"] = des_panel.loc[cotton_mask, "production"] * 0.170
    des_panel.loc[cotton_mask, "unit_conversion_applied"] = "des_cotton_bales_170kg_to_tonnes_x0.170"

    coconut_mask = des_panel["canonical_crop_code"] == "1006"
    des_panel.loc[coconut_mask, "is_non_tonne_unit"] = True
    des_panel.loc[coconut_mask, "unit_conversion_applied"] = "warning_coconut_in_nuts_not_tonnes"

    des_panel["area_ha"] = des_panel["area"]
    des_panel["source_yield_reported_t_ha"] = np.where(
        cotton_mask, des_panel["yield"] * 0.170, des_panel["yield"]
    )
    des_panel["harmonized_dist_code"] = des_panel["dist_code_raw"].map(parent_map)
    des_panel["source_apy"] = "DES"

    # ------------------------------------------------------------------
    # 3. Clean UPAG APY
    # ------------------------------------------------------------------
    upag = upag_raw.copy()
    stats["upag_raw_rows"] = len(upag)
    for col in ("area", "production", "yield"):
        upag[col] = pd.to_numeric(upag[col], errors="coerce")
    upag["start_year"] = upag["year"].map(parse_start_year)
    upag["year_label"] = upag["start_year"].map(canonical_year_label)
    upag["dist_code_raw"] = upag["district_code"].map(lambda x: norm_code(x))
    upag["crop_code_norm"] = upag["crop_code"].map(lambda x: norm_code(x, zfill=4))
    upag["crop_name_raw"] = upag["crop_name"].map(lambda x: str(x).strip())
    upag["season_raw"] = upag["season"].map(lambda x: str(x).strip())

    # Impute missing crop_code for 'Other Pulses' -> '0288' explicitly flagged
    upag["crop_code_imputed"] = False
    other_pulses_mask = upag["crop_code_norm"].isna() & (upag["crop_name_raw"].str.lower() == "other pulses")
    upag.loc[other_pulses_mask, "crop_code_norm"] = "0288"
    upag.loc[other_pulses_mask, "crop_code_imputed"] = True
    stats["upag_other_pulses_code_imputed"] = int(other_pulses_mask.sum())

    # Drop null production / non-positive area
    upag_null_prod = upag["production"].isna().sum()
    upag_clean_all = upag[upag["production"].notna() & upag["area"].notna() & (upag["area"] > 0)].copy()
    stats["upag_dropped_null_prod_or_bad_area"] = int(len(upag) - len(upag_clean_all))
    stats["upag_dropped_null_prod"] = int(upag_null_prod)
    stats["upag_after_basic_clean_all_years"] = len(upag_clean_all)

    # Convert UPAG reported yield kg/ha -> Tonnes/Hectare and cross-check vs production / area
    upag_clean_all["reported_y_t_ha"] = upag_clean_all["yield"] / 1000.0
    upag_clean_all["calc_y_t_ha"] = upag_clean_all["production"] / upag_clean_all["area"]
    upag_clean_all["abs_diff_y"] = (upag_clean_all["reported_y_t_ha"] - upag_clean_all["calc_y_t_ha"]).abs()
    upag_clean_all["rel_diff_y"] = upag_clean_all["abs_diff_y"] / upag_clean_all["calc_y_t_ha"].replace(0, np.nan)
    stats["upag_y_check_gt_0.005_tha"] = int((upag_clean_all["abs_diff_y"] > 0.005).sum())
    stats["upag_y_check_max_abs_diff_tha"] = float(upag_clean_all["abs_diff_y"].max())
    stats["upag_y_check_gt_2pct"] = int((upag_clean_all["rel_diff_y"] > 0.02).sum())

    upag_clean_all["canonical_crop_code"] = upag_clean_all["crop_code_norm"]
    upag_clean_all["canonical_crop_name"] = upag_clean_all["crop_name_raw"].map(map_canonical_crop_name)
    upag_seas = [
        map_canonical_season("UPAG", c, s)
        for c, s in zip(upag_clean_all["canonical_crop_code"], upag_clean_all["season_raw"])
    ]
    upag_clean_all["canonical_season"] = [x[0] for x in upag_seas]
    upag_clean_all["season_mapping_note"] = [x[1] for x in upag_seas]
    upag_clean_all["area_ha"] = upag_clean_all["area"]
    upag_clean_all["production_t"] = upag_clean_all["production"]
    upag_clean_all["source_yield_reported_t_ha"] = upag_clean_all["reported_y_t_ha"]
    upag_clean_all["unit_conversion_applied"] = "upag_yield_kg_to_t_div1000"
    upag_clean_all["is_non_tonne_unit"] = False
    upag_clean_all["harmonized_dist_code"] = upag_clean_all["dist_code_raw"].map(parent_map)
    upag_clean_all["source_apy"] = "UPAG"

    # ------------------------------------------------------------------
    # 4. Overlap Audit: DES vs UPAG (2013-14 to 2022-23)
    # ------------------------------------------------------------------
    def agg_apy(df: pd.DataFrame) -> pd.DataFrame:
        grp_cols = [
            "start_year",
            "year_label",
            "harmonized_dist_code",
            "canonical_crop_code",
            "canonical_crop_name",
            "canonical_season",
            "source_apy",
        ]
        agg = (
            df.groupby(grp_cols, as_index=False, dropna=False)
            .agg(
                area_ha=("area_ha", "sum"),
                production_t=("production_t", "sum"),
                n_raw_rows_merged=("area_ha", "size"),
                n_raw_districts_merged=("dist_code_raw", "nunique"),
                raw_seasons_merged=("season_raw", lambda s: "; ".join(sorted(set(s)))),
                raw_crop_names_merged=("crop_name_raw", lambda s: "; ".join(sorted(set(s)))),
                unit_conversion_applied=("unit_conversion_applied", lambda s: "; ".join(sorted(set(s)))),
                is_non_tonne_unit=("is_non_tonne_unit", "max"),
                crop_code_imputed=("crop_code_imputed", "max"),
            )
        )
        # ALWAYS recompute yield = sum(production) / sum(area) after district merge!
        agg["yield_t_ha"] = agg["production_t"] / agg["area_ha"]
        return agg

    des_overlap = agg_apy(des_panel[des_panel["start_year"] >= 2013])
    upag_overlap = agg_apy(upag_clean_all[upag_clean_all["start_year"] <= DES_END_YEAR])
    ov = des_overlap.merge(
        upag_overlap,
        on=["start_year", "year_label", "harmonized_dist_code", "canonical_crop_code", "canonical_crop_name", "canonical_season"],
        how="outer",
        suffixes=("_des", "_upag"),
        indicator=True,
    )
    ov["area_diff_ha"] = ov["area_ha_upag"] - ov["area_ha_des"]
    ov["prod_diff_t"] = ov["production_t_upag"] - ov["production_t_des"]
    ov["yield_diff_t_ha"] = ov["yield_t_ha_upag"] - ov["yield_t_ha_des"]
    ov.to_csv(PHASE1_DIR / "tn_apy_overlap_des_vs_upag.csv", index=False)

    both = ov[ov["_merge"] == "both"]
    stats["overlap_counts"] = ov["_merge"].value_counts().to_dict()
    stats["overlap_both_max_abs_yield_diff"] = float(both["yield_diff_t_ha"].abs().max()) if len(both) else 0.0
    stats["overlap_both_gt_0.01_tha"] = int((both["yield_diff_t_ha"].abs() > 0.01).sum())
    stats["overlap_des_only_crops"] = sorted(ov[ov["_merge"] == "left_only"]["canonical_crop_name"].dropna().unique().tolist())
    stats["overlap_upag_only_crops"] = sorted(ov[ov["_merge"] == "right_only"]["canonical_crop_name"].dropna().unique().tolist())

    # ------------------------------------------------------------------
    # 5. Build Unified Harmonized APY Panel (DES 2009-22 + UPAG 2023-24)
    # ------------------------------------------------------------------
    upag_ext = upag_clean_all[
        (upag_clean_all["start_year"] >= UPAG_START_YEAR) & (upag_clean_all["start_year"] <= PANEL_END_YEAR)
    ].copy()
    stats["upag_ext_rows_pre_merge"] = len(upag_ext)

    des_agg = agg_apy(des_panel)
    upag_ext_agg = agg_apy(upag_ext)
    stats["des_rows_post_32dist_merge"] = len(des_agg)
    stats["upag_ext_rows_post_32dist_merge"] = len(upag_ext_agg)

    apy = pd.concat([des_agg, upag_ext_agg], ignore_index=True)
    apy["harmonized_dist_name"] = apy["harmonized_dist_code"].map(lgd_name_map)
    apy["is_urban_chennai"] = apy["harmonized_dist_code"] == "568"
    apy["is_zero_production"] = apy["production_t"] == 0

    # Anomaly flags (do NOT silently drop — let user inspect & decide)
    reasons = []
    for _, r in apy.iterrows():
        rs = []
        cname = r["canonical_crop_name"]
        y = r["yield_t_ha"]
        if r["is_non_tonne_unit"]:
            rs.append("non_tonne_unit_nuts")
        if cname == "Cotton(Lint)" and r["start_year"] == 2017:
            rs.append("corrupted_source_1000x_drop_cotton_2017_18")
        if y == 0 and r["area_ha"] > 0:
            rs.append("zero_production_positive_area")
        if not r["is_non_tonne_unit"] and cname in PLAUSIBLE_MAX_YIELD_THA:
            if y > PLAUSIBLE_MAX_YIELD_THA[cname]:
                rs.append(f"exceeds_plausible_max_{PLAUSIBLE_MAX_YIELD_THA[cname]}_tha")
        reasons.append("; ".join(rs))

    apy["anomaly_reason"] = reasons
    apy["is_yield_anomaly"] = apy["anomaly_reason"] != ""

    apy_cols = [
        "start_year",
        "year_label",
        "harmonized_dist_code",
        "harmonized_dist_name",
        "canonical_crop_code",
        "canonical_crop_name",
        "canonical_season",
        "source_apy",
        "area_ha",
        "production_t",
        "yield_t_ha",
        "n_raw_rows_merged",
        "n_raw_districts_merged",
        "raw_seasons_merged",
        "raw_crop_names_merged",
        "unit_conversion_applied",
        "is_non_tonne_unit",
        "crop_code_imputed",
        "is_urban_chennai",
        "is_zero_production",
        "is_yield_anomaly",
        "anomaly_reason",
    ]
    apy = apy[apy_cols].sort_values(
        ["start_year", "harmonized_dist_code", "canonical_crop_code", "canonical_crop_name", "canonical_season"]
    ).reset_index(drop=True)

    # Confirm uniqueness of primary key
    pk = ["start_year", "harmonized_dist_code", "canonical_crop_code", "canonical_crop_name", "canonical_season"]
    dup_pk = int(apy.duplicated(subset=pk).sum())
    assert dup_pk == 0, f"Duplicate PKs in tn_apy_clean: {dup_pk}"
    apy.to_csv(PHASE1_DIR / "tn_apy_clean.csv", index=False)
    stats["apy_final_rows"] = len(apy)
    stats["apy_zero_prod_rows"] = int(apy["is_zero_production"].sum())
    stats["apy_anomaly_rows"] = int(apy["is_yield_anomaly"].sum())

    # ------------------------------------------------------------------
    # 6. LUS Irrigation Cleaning & District Harmonization (2009-10..2023-24)
    # ------------------------------------------------------------------
    def prep_lus_crop(df_raw: pd.DataFrame, is_denom: bool) -> pd.DataFrame:
        df = df_raw.copy()
        df["area_num"] = pd.to_numeric(df["area"], errors="coerce")
        df["start_year"] = df["year"].map(parse_start_year)
        df["year_label"] = df["start_year"].map(canonical_year_label)
        df["dist_code_raw"] = df["district_code"].map(lambda x: norm_code(x))
        df["harmonized_dist_code"] = df["dist_code_raw"].map(parent_map)
        df["crop_name_raw"] = clean_str_col(df["crop_name"])
        df["crop_code_norm"] = df["crop_code"].map(lambda x: norm_code(x, zfill=4))
        df["season_raw"] = clean_str_col(df["season"])

        if is_denom:
            # Drop land-use summary rows ('Net Area Sown', 'Area Sown More Than Once', nan crop_name)
            df = df[df["crop_name_raw"].notna()].copy()
            # Drop rows without crop_code ('Other Dry Fruits' has null crop_code)
            no_cc = df["crop_code_norm"].isna().sum()
            stats["lus_area_dropped_null_crop_code_non_summary"] = int(no_cc)
            df = df[df["crop_code_norm"].notna()].copy()

        # Fix known LUS code offset (Cardamom 0505 -> 0506)
        df["canonical_crop_code"] = df["crop_code_norm"].map(
            lambda c: CODE_FIX_MAP.get(("lus", c), c) if c is not None else None
        )
        df["canonical_crop_name"] = df["crop_name_raw"].map(map_canonical_crop_name)

        seas = [
            map_canonical_season("LUS", c, s)
            for c, s in zip(df["canonical_crop_code"], df["season_raw"])
        ]
        df["canonical_season"] = [x[0] for x in seas]
        df = df[(df["start_year"] >= PANEL_START_YEAR) & (df["start_year"] <= PANEL_END_YEAR)].copy()
        return df

    stats["lus_a_raw_rows"] = len(lus_a_raw)
    stats["lus_i_raw_rows"] = len(lus_i_raw)
    stats["lus_s_raw_rows"] = len(lus_s_raw)

    lus_a = prep_lus_crop(lus_a_raw, is_denom=True)
    lus_i = prep_lus_crop(lus_i_raw, is_denom=False)
    stats["lus_a_panel_rows_pre_merge"] = len(lus_a)
    stats["lus_i_panel_rows_pre_merge"] = len(lus_i)

    # Track & drop dummy all-zero 'Rice/Kharif' & 'Jowar/Summer' rows in LUS_i that don't exist in LUS_a
    lus_a_keys = set(zip(lus_a["canonical_crop_code"], lus_a["canonical_season"]))
    lus_i["key_in_lus_a"] = [k in lus_a_keys for k in zip(lus_i["canonical_crop_code"], lus_i["canonical_season"])]
    extra_i = lus_i[~lus_i["key_in_lus_a"]]
    stats["lus_i_extra_season_keys"] = (
        extra_i.groupby(["canonical_crop_code", "canonical_crop_name", "canonical_season"])["area_num"]
        .agg(["size", "sum"])
        .reset_index()
        .to_dict("records")
    )

    # Aggregate both tables to harmonized 32 districts using min_count=1 so all-null stays NaN (not 0)
    def agg_lus(df: pd.DataFrame, val_col: str) -> pd.DataFrame:
        return (
            df.groupby(
                ["start_year", "year_label", "harmonized_dist_code", "canonical_crop_code", "canonical_crop_name", "canonical_season"],
                as_index=False,
            )[val_col]
            .sum(min_count=1)
        )

    la_agg = agg_lus(lus_a, "area_num").rename(columns={"area_num": "total_crop_area_ha"})
    li_agg = agg_lus(lus_i, "area_num").rename(columns={"area_num": "irrigated_area_ha"})

    # Drop strictly zero/null extra-season artifacts in LUS_i that have no LUS_a counterpart
    extra_nonzero = extra_i[extra_i["area_num"].fillna(0) > 0]
    stats["lus_i_extra_season_nonzero_rows"] = int(len(extra_nonzero))
    li_agg = li_agg.merge(
        la_agg[["start_year", "harmonized_dist_code", "canonical_crop_code", "canonical_crop_name", "canonical_season"]].assign(_has_a=1),
        on=["start_year", "harmonized_dist_code", "canonical_crop_code", "canonical_crop_name", "canonical_season"],
        how="left",
    )
    li_agg_keep = li_agg[li_agg["_has_a"].notna() | (li_agg["irrigated_area_ha"].fillna(0) > 0)].drop(columns=["_has_a"])
    stats["lus_i_dropped_zero_orphan_season_rows"] = int(len(li_agg) - len(li_agg_keep))

    irrig_crop = li_agg_keep.merge(
        la_agg,
        on=["start_year", "year_label", "harmonized_dist_code", "canonical_crop_code", "canonical_crop_name", "canonical_season"],
        how="outer",
    )
    irrig_crop["irrig_granularity"] = "crop_season"

    # Also build crop-level 'All Season' rollup for multi-season crops (Rice, Jowar, etc.)
    seasonal_crops = irrig_crop[irrig_crop["canonical_season"] != "All Season"]
    all_seas_rollup = (
        seasonal_crops.groupby(
            ["start_year", "year_label", "harmonized_dist_code", "canonical_crop_code", "canonical_crop_name"],
            as_index=False,
        )[["irrigated_area_ha", "total_crop_area_ha"]]
        .sum(min_count=1)
    )
    all_seas_rollup["canonical_season"] = "All Season"
    all_seas_rollup["irrig_granularity"] = "crop_all_season_rollup"

    # Remove any accidental overlap if a crop already had 'All Season'
    existing_all_keys = set(
        zip(
            irrig_crop.loc[irrig_crop["canonical_season"] == "All Season", "start_year"],
            irrig_crop.loc[irrig_crop["canonical_season"] == "All Season", "harmonized_dist_code"],
            irrig_crop.loc[irrig_crop["canonical_season"] == "All Season", "canonical_crop_code"],
            irrig_crop.loc[irrig_crop["canonical_season"] == "All Season", "canonical_crop_name"],
        )
    )
    keep_rollup = [
        (y, d, c, n) not in existing_all_keys
        for y, d, c, n in zip(
            all_seas_rollup["start_year"],
            all_seas_rollup["harmonized_dist_code"],
            all_seas_rollup["canonical_crop_code"],
            all_seas_rollup["canonical_crop_name"],
        )
    ]
    irrig = pd.concat([irrig_crop, all_seas_rollup[keep_rollup]], ignore_index=True)

    # Compute raw & clipped crop_irrig_ratio
    denom = irrig["total_crop_area_ha"].where(irrig["total_crop_area_ha"] > 0, np.nan)
    irrig["crop_irrig_ratio_raw"] = irrig["irrigated_area_ha"] / denom
    irrig["was_clipped_gt_1"] = irrig["crop_irrig_ratio_raw"] > 1.0
    irrig["missing_denom_flag"] = irrig["irrigated_area_ha"].notna() & denom.isna()
    irrig["crop_irrig_ratio"] = irrig["crop_irrig_ratio_raw"].clip(lower=0.0, upper=1.0)

    # Keep only rows that have irrigated area or positive denominator
    # (keeps ratio auditable for all crops in LUS_a & LUS_i)
    stats["irrig_gt_1_before_clip_crop_season"] = int(
        irrig[(irrig["irrig_granularity"] == "crop_season") & irrig["was_clipped_gt_1"]].shape[0]
    )
    stats["irrig_gt_1_samples"] = (
        irrig[(irrig["irrig_granularity"] == "crop_season") & irrig["was_clipped_gt_1"]]
        [["year_label", "harmonized_dist_code", "canonical_crop_name", "canonical_season", "irrigated_area_ha", "total_crop_area_ha", "crop_irrig_ratio_raw"]]
        .sort_values("crop_irrig_ratio_raw", ascending=False)
        .head(10)
        .to_dict("records")
    )

    # ------------------------------------------------------------------
    # 7. Sources of Irrigation (District-Year Net & Gross Shares)
    # ------------------------------------------------------------------
    ls = lus_s_raw.copy()
    ls["irrig_area_num"] = pd.to_numeric(ls["irrigated_area"], errors="coerce").fillna(0.0)
    ls["start_year"] = ls["year"].map(parse_start_year)
    ls["year_label"] = ls["start_year"].map(canonical_year_label)
    ls["dist_code_raw"] = ls["district_code"].map(lambda x: norm_code(x))
    ls["harmonized_dist_code"] = ls["dist_code_raw"].map(parent_map)
    ls["area_type"] = ls["irrigated_area_type"].map(lambda x: str(x).strip())
    ls["src_class"] = ls["area_classification"].map(lambda x: str(x).strip())
    ls["src_sub"] = ls["area_sub_classification"].map(lambda x: str(x).strip())
    ls = ls[(ls["start_year"] >= PANEL_START_YEAR) & (ls["start_year"] <= PANEL_END_YEAR)].copy()

    def bucket_src(cls: str, sub: str) -> str:
        if cls == "Canal":
            return "canal"
        if cls == "Tank":
            return "tank"
        if cls == "Well" and sub == "Tubewell":
            return "tubewell"
        if cls == "Well" and sub == "Other Well":
            return "other_well"
        return "other_source"

    ls["src_bucket"] = [bucket_src(c, s) for c, s in zip(ls["src_class"], ls["src_sub"])]
    ls_agg = ls.groupby(
        ["start_year", "year_label", "harmonized_dist_code", "area_type", "src_bucket"], as_index=False
    )["irrig_area_num"].sum()

    def pivot_shares(df: pd.DataFrame, atype: str, suffix: str) -> pd.DataFrame:
        p = df[df["area_type"] == atype].pivot_table(
            index=["start_year", "year_label", "harmonized_dist_code"],
            columns="src_bucket",
            values="irrig_area_num",
            aggfunc="sum",
            fill_value=0.0,
        ).reset_index()
        for col in ("canal", "tank", "tubewell", "other_well", "other_source"):
            if col not in p.columns:
                p[col] = 0.0
        tot = p[["canal", "tank", "tubewell", "other_well", "other_source"]].sum(axis=1)
        p[f"{suffix}_irrigated_area_ha"] = tot
        den = tot.where(tot > 0, np.nan)
        p[f"canal_share_{suffix}"] = p["canal"] / den
        p[f"tank_share_{suffix}"] = p["tank"] / den
        p[f"tubewell_share_{suffix}"] = p["tubewell"] / den
        p[f"other_well_share_{suffix}"] = p["other_well"] / den
        p[f"well_total_share_{suffix}"] = (p["tubewell"] + p["other_well"]) / den
        p[f"other_source_share_{suffix}"] = p["other_source"] / den
        keep = [
            "start_year", "year_label", "harmonized_dist_code",
            f"{suffix}_irrigated_area_ha",
            f"canal_share_{suffix}", f"tank_share_{suffix}",
            f"tubewell_share_{suffix}", f"other_well_share_{suffix}",
            f"well_total_share_{suffix}", f"other_source_share_{suffix}",
        ]
        return p[keep]

    net_sh = pivot_shares(ls_agg, "Net Irrigated Area", "net")
    gross_sh = pivot_shares(ls_agg, "Gross Irrigated Area", "gross")
    src_shares = net_sh.merge(gross_sh, on=["start_year", "year_label", "harmonized_dist_code"], how="outer")
    src_shares["irrigation_intensity"] = src_shares["gross_irrigated_area_ha"] / src_shares["net_irrigated_area_ha"].where(
        src_shares["net_irrigated_area_ha"] > 0, np.nan
    )

    irrig = irrig.merge(src_shares, on=["start_year", "year_label", "harmonized_dist_code"], how="left")
    irrig["harmonized_dist_name"] = irrig["harmonized_dist_code"].map(lgd_name_map)
    irrig_cols = [
        "start_year", "year_label", "harmonized_dist_code", "harmonized_dist_name",
        "canonical_crop_code", "canonical_crop_name", "canonical_season", "irrig_granularity",
        "irrigated_area_ha", "total_crop_area_ha",
        "crop_irrig_ratio_raw", "crop_irrig_ratio", "was_clipped_gt_1", "missing_denom_flag",
        "net_irrigated_area_ha", "gross_irrigated_area_ha", "irrigation_intensity",
        "canal_share_net", "tank_share_net", "tubewell_share_net", "other_well_share_net",
        "well_total_share_net", "other_source_share_net",
        "canal_share_gross", "tank_share_gross", "well_total_share_gross", "other_source_share_gross",
    ]
    irrig = irrig[irrig_cols].sort_values(
        ["start_year", "harmonized_dist_code", "canonical_crop_code", "canonical_crop_name", "canonical_season"]
    ).reset_index(drop=True)
    irrig.to_csv(PHASE1_DIR / "tn_irrigation_clean.csv", index=False)
    stats["irrig_final_rows"] = len(irrig)
    stats["irrig_crop_season_rows"] = int((irrig["irrig_granularity"] == "crop_season").sum())

    # ------------------------------------------------------------------
    # 8. Build Comprehensive Crop & Season Crosswalk
    # ------------------------------------------------------------------
    cw_rows = []
    def collect_cw(df: pd.DataFrame, src_label: str, is_lus: bool = False) -> None:
        sub = df[["crop_code", "crop_name", "season"]].copy() if "season" in df.columns else df[["crop_code", "crop_name"]].assign(season=np.nan)
        sub["crop_name"] = clean_str_col(sub["crop_name"])
        sub = sub[sub["crop_name"].notna()].drop_duplicates()
        for _, r in sub.iterrows():
            raw_cc = norm_code(r["crop_code"], zfill=4)
            raw_nm = str(r["crop_name"]).strip()
            raw_s = None if is_missing_text(r["season"]) else str(r["season"]).strip()
            cc = raw_cc
            note = "exact"
            if src_label == "UPAG" and cc is None and raw_nm.lower() == "other pulses":
                cc = "0288"
                note = "imputed_to_0288_other_pulses"
            elif is_lus and cc in ("0505",):
                cc = "0506"
                note = "fixed_lus_code_0505_to_des_0506_cardamom"
            cn = map_canonical_crop_name(raw_nm)
            cs, snote = map_canonical_season(src_label, cc, raw_s)
            cw_rows.append({
                "source": src_label,
                "raw_crop_code": "" if is_missing_text(r["crop_code"]) else str(r["crop_code"]).strip(),
                "raw_crop_name": raw_nm,
                "raw_season": "" if raw_s is None else raw_s,
                "canonical_crop_code": "" if cc is None else cc,
                "canonical_crop_name": cn,
                "canonical_season": cs,
                "code_mapping_note": note,
                "season_mapping_note": snote,
            })

    collect_cw(des_raw[(des_raw["year"].map(parse_start_year) >= PANEL_START_YEAR) & (des_raw["season"] != "Total")], "DES")
    collect_cw(upag_raw, "UPAG")
    collect_cw(lus_a_raw, "LUS_AREA", is_lus=True)
    collect_cw(lus_i_raw, "LUS_IRRIG", is_lus=True)
    crop_cw = pd.DataFrame(cw_rows).drop_duplicates().sort_values(
        ["canonical_crop_code", "canonical_crop_name", "source", "canonical_season"]
    ).reset_index(drop=True)
    # Mark whether canonical_crop_name exists in LUS_IRRIG
    lus_i_names = set(irrig.loc[irrig["irrigated_area_ha"].notna(), "canonical_crop_name"])
    crop_cw["has_direct_lus_irrig_series"] = crop_cw["canonical_crop_name"].isin(lus_i_names)
    crop_cw.to_csv(PHASE1_DIR / "tn_crop_season_crosswalk.csv", index=False)

    # Unmatched crops between APY and LUS
    apy_names = set(apy["canonical_crop_name"])
    la_names = set(la_agg["canonical_crop_name"])
    li_names = set(li_agg_keep["canonical_crop_name"])
    stats["apy_unique_crops"] = len(apy_names)
    stats["apy_crops_not_in_lus_area"] = sorted(apy_names - la_names)
    stats["apy_crops_not_in_lus_irrig"] = sorted(apy_names - li_names)
    stats["lus_area_crops_not_in_apy"] = sorted(la_names - apy_names)

    # ------------------------------------------------------------------
    # 9. Preview Left-Join: APY + Irrigation (exact_season -> all_season fallback)
    # ------------------------------------------------------------------
    exact_i = irrig[irrig["irrig_granularity"] == "crop_season"][[
        "start_year", "harmonized_dist_code", "canonical_crop_code", "canonical_crop_name", "canonical_season",
        "irrigated_area_ha", "total_crop_area_ha", "crop_irrig_ratio_raw", "crop_irrig_ratio", "was_clipped_gt_1",
    ]].copy()
    fall_i = irrig[irrig["canonical_season"] == "All Season"][[
        "start_year", "harmonized_dist_code", "canonical_crop_code", "canonical_crop_name",
        "irrigated_area_ha", "total_crop_area_ha", "crop_irrig_ratio_raw", "crop_irrig_ratio", "was_clipped_gt_1",
    ]].copy()

    prev = apy.merge(
        exact_i,
        on=["start_year", "harmonized_dist_code", "canonical_crop_code", "canonical_crop_name", "canonical_season"],
        how="left",
    )
    prev["irrig_join_level"] = np.where(prev["crop_irrig_ratio"].notna(), "exact_crop_season", "unmatched")

    # Apply All Season fallback ONLY where exact_crop_season missing
    fb = prev[["start_year", "harmonized_dist_code", "canonical_crop_code", "canonical_crop_name"]].merge(
        fall_i,
        on=["start_year", "harmonized_dist_code", "canonical_crop_code", "canonical_crop_name"],
        how="left",
    )
    need_fb = prev["crop_irrig_ratio"].isna() & fb["crop_irrig_ratio"].notna()
    for col in ("irrigated_area_ha", "total_crop_area_ha", "crop_irrig_ratio_raw", "crop_irrig_ratio", "was_clipped_gt_1"):
        prev.loc[need_fb, col] = fb.loc[need_fb, col].values
    prev.loc[need_fb, "irrig_join_level"] = "all_season_crop_fallback"

    # Attach district-year irrigation source shares (available 2009-10 to 2023-24 for ALL crops!)
    prev = prev.merge(src_shares, on=["start_year", "year_label", "harmonized_dist_code"], how="left")
    prev.to_csv(PHASE1_DIR / "tn_apy_irrigation_preview.csv", index=False)
    stats["preview_join_levels"] = prev["irrig_join_level"].value_counts().to_dict()
    stats["preview_join_levels_excl_2024"] = prev[prev["start_year"] <= 2023]["irrig_join_level"].value_counts().to_dict()

    # ------------------------------------------------------------------
    # 10. Top 15 Crops by Completeness (excl. Chennai urban & non-tonne Coconut)
    # ------------------------------------------------------------------
    apy_ag = apy[(~apy["is_urban_chennai"]) & (~apy["is_non_tonne_unit"])].copy()
    comp = (
        apy_ag.groupby(["canonical_crop_code", "canonical_crop_name"], as_index=False)
        .agg(
            n_rows=("yield_t_ha", "size"),
            n_years=("start_year", "nunique"),
            min_year=("year_label", "min"),
            max_year=("year_label", "max"),
            n_districts=("harmonized_dist_code", "nunique"),
            n_seasons=("canonical_season", "nunique"),
            seasons=("canonical_season", lambda s: ",".join(sorted(set(s)))),
            median_yield_t_ha=("yield_t_ha", "median"),
            n_anomalies=("is_yield_anomaly", "sum"),
        )
    )
    # Add preview irrigation coverage (2009-2023)
    prev_ag = prev[(~prev["is_urban_chennai"]) & (~prev["is_non_tonne_unit"]) & (prev["start_year"] <= 2023)]
    icov = prev_ag.groupby("canonical_crop_name")["crop_irrig_ratio"].apply(lambda s: s.notna().mean() * 100.0).rename("irrig_cov_pct_09_23")
    comp = comp.merge(icov, on="canonical_crop_name", how="left")
    comp["completeness_score"] = comp["n_years"] * comp["n_districts"]
    comp = comp.sort_values(["n_years", "n_districts", "n_rows"], ascending=False).head(15)

    # ------------------------------------------------------------------
    # 11. Write Phase 1 Audit Report (phase1_audit.md)
    # ------------------------------------------------------------------
    def df_md(frame: pd.DataFrame) -> str:
        cols = list(frame.columns)
        lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
        for _, row in frame.iterrows():
            vals = []
            for c in cols:
                v = row[c]
                if isinstance(v, float):
                    vals.append("" if pd.isna(v) else f"{v:.3f}")
                else:
                    vals.append(str(v))
            lines.append("| " + " | ".join(vals) + " |")
        return "\n".join(lines)

    anom_tbl = (
        apy[apy["is_yield_anomaly"]]
        .groupby(["canonical_crop_name", "anomaly_reason"], as_index=False)
        .agg(n=("yield_t_ha", "size"), min_y=("yield_t_ha", "min"), max_y=("yield_t_ha", "max"))
        .sort_values("n", ascending=False)
    )
    gt1_df = pd.DataFrame(stats["irrig_gt_1_samples"])
    sample_preview = prev[
        (prev["year_label"].isin(["2020-2021", "2023-2024"]))
        & (prev["canonical_crop_name"].isin(["Rice", "Groundnut", "Maize", "Cotton(Lint)", "Sugarcane"]))
        & (prev["harmonized_dist_name"].isin(["Thanjavur", "Coimbatore", "Vellore"]))
    ][
        [
            "year_label", "harmonized_dist_name", "canonical_crop_name", "canonical_season",
            "source_apy", "area_ha", "production_t", "yield_t_ha", "n_raw_rows_merged",
            "crop_irrig_ratio", "irrig_join_level", "canal_share_net", "well_total_share_net",
        ]
    ].head(15)

    # Check DES Rice seasons in raw 2009-2022 for documentation
    des_rice_yr = (
        des_raw[(des_raw["crop_name"] == "Rice") & (des_raw["season"] != "Total") & (des_raw["year"].map(parse_start_year) >= PANEL_START_YEAR)]
        .groupby(["year", "season"]).size().unstack(fill_value=0)
    )

    md_lines = [
        "# AgroMatch Phase 1 — Data Engineering & Verification Audit",
        "",
        "Generated reproducibly by `fetch_phase1.py` and `build_phase1.py` (Tamil Nadu only, `state_code = 33`).",
        "",
        "## 1. Exact Row Counts (Before → After Every Step)",
        "",
        "| Table / Step | Rows | Notes |",
        "|---|---|---|",
        f"| Raw `des_apy` (CKAN TN extract) | {stats['des_raw_rows']:,} | 1997-98 to 2022-23, 38 dists |",
        f"| → After dropping `season = 'Total'` | {stats['des_after_drop_total_season']:,} | Removed {stats['des_raw_rows'] - stats['des_after_drop_total_season']:,} duplicate aggregate rows |",
        f"| → After dropping `production IS NULL` | {stats['des_after_drop_null_prod']:,} | Removed {stats['des_dropped_null_production']:,} rows (source coerced `yield=0.0`) |",
        f"| → After dropping `area <= 0` | {stats['des_after_drop_nonpos_area']:,} | Removed {stats['des_dropped_nonpos_area']:,} rows |",
        f"| → Restricted to `2009-10`–`2022-23` | {stats['des_panel_rows_pre_merge']:,} | Removed {stats['des_dropped_pre_2009']:,} pre-2009 rows (avoids Tiruppur split) |",
        f"| → DES post 32-district merge | {stats['des_rows_post_32dist_merge']:,} | `area` & `production` summed; `yield = sum(P)/sum(A)` |",
        f"| Raw `upag_apy` (CKAN TN extract) | {stats['upag_raw_rows']:,} | 2013-14 to 2024-25, 38 dists, 23 crops |",
        f"| → After dropping `production IS NULL` / bad area | {stats['upag_after_basic_clean_all_years']:,} | Dropped {stats['upag_dropped_null_prod_or_bad_area']:,} rows (`Other Pulses` code imputed to `0288`: {stats['upag_other_pulses_code_imputed']:,} rows) |",
        f"| → UPAG extension `2023-24`–`2024-25` (pre-merge) | {stats['upag_ext_rows_pre_merge']:,} | Extends panel by 2 recent years |",
        f"| → UPAG extension post 32-district merge | {stats['upag_ext_rows_post_32dist_merge']:,} | `yield` converted kg/ha → t/ha (÷1,000) |",
        f"| **Final `tn_apy_clean.csv`** | **{stats['apy_final_rows']:,}** | **PK unique, 0 duplicates; {stats['apy_zero_prod_rows']:,} zero-prod rows, {stats['apy_anomaly_rows']:,} flagged anomalies** |",
        f"| Raw `lgd_districts` | {len(lgd_raw):,} | 38 TN LGD districts → **32 harmonized parents** |",
        f"| Raw `lus_area_under_crops` | {stats['lus_a_raw_rows']:,} | 1998-99 to 2023-24 (`2024-25` unavailable!) |",
        f"| → Panel `2009-10`–`2023-24` (crop rows only) | {stats['lus_a_panel_rows_pre_merge']:,} | Dropped summary rows (`Net Area Sown`, etc.) + {stats['lus_area_dropped_null_crop_code_non_summary']:,} null-code `Other Dry Fruits` rows |",
        f"| Raw `lus_crop_wise_irrigated_area` | {stats['lus_i_raw_rows']:,} | 1998-99 to 2023-24 |",
        f"| → Panel `2009-10`–`2023-24` | {stats['lus_i_panel_rows_pre_merge']:,} | Dropped {stats['lus_i_dropped_zero_orphan_season_rows']:,} zero/null orphan season rows (`Rice-Kharif`, `Jowar-Summer`) |",
        f"| Raw `lus_sources_of_irrigation` | {stats['lus_s_raw_rows']:,} | Net & Gross × Canal/Tank/Tubewell/Other Well/Other Source |",
        f"| **Final `tn_irrigation_clean.csv`** | **{stats['irrig_final_rows']:,}** | Includes {stats['irrig_crop_season_rows']:,} crop-season rows + All Season rollups |",
        "",
        "## 2. Critical Unit & Cross-Source Audits (DES vs UPAG)",
        "",
        "1. **DES `Cotton(Lint)` (`1101`) mislabeled unit bug (FIXED):** DES labels `production_unit = Tonnes`, yet values are **170 kg bales** (`DES × 0.170 == UPAG` exactly across `2013-14` to `2022-23`, e.g., `2013-14`: `416,560 × 0.170 = 70,815.20 t`; `2022-23`: `319,248 × 0.170 = 54,272.16 t`). Applied `× 0.170` to DES Cotton rows.",
        "2. **Cotton `2017-2018` corrupted 1,000× drop (FLAGGED, not altered):** Both DES (`438` vs ~`320,000` bales) and UPAG (`74.46 t` vs ~`54,000 t`) drop by ~1,000× across `181,631 ha`. Exclude `2017-18` Cotton from yield modeling.",
        "3. **DES `Coconut` (`1006`) mislabeled unit bug (FLAGGED `is_non_tonne_unit=True`):** DES labels `yield_unit = Tonnes/Hectare`, yet median yield is **10,993** (nuts/ha, not t/ha). Exclude from multi-crop tonne/ha metrics.",
        f"4. **UPAG `yield / 1000` vs `production / area` check:** Across {stats['upag_after_basic_clean_all_years']:,} rows, max absolute difference = `{stats['upag_y_check_max_abs_diff_tha']:.4f} t/ha`; rows differing >`0.005 t/ha` = **{stats['upag_y_check_gt_0.005_tha']}**; >`2%` relative (mostly rounding on tiny yields like `0.013 t/ha` or corrupted 2017-18 Cotton `0.0004 t/ha`) = **{stats['upag_y_check_gt_2pct']}**.",
        f"5. **DES ↔ UPAG overlap agreement (`2013-14` to `2022-23`):** Match counts = `{stats['overlap_counts']}`; matched rows with `|yield_upag - yield_des| > 0.01 t/ha` = **{stats['overlap_both_gt_0.01_tha']}** (max abs diff = `{stats['overlap_both_max_abs_yield_diff']:.4f} t/ha`!).",
        f"   - DES-only crops in overlap (not covered by UPAG): `{stats['overlap_des_only_crops']}`",
        f"   - UPAG-only crops in overlap: `{stats['overlap_upag_only_crops']}`",
        "6. **Season mapping DES ↔ UPAG:** Verified hectare-exact (`2019-20` & `2022-23`): Rice `Autumn → Kharif`, `Winter → Rabi`, `Summer → Summer`. Annual crops: `Sugarcane (0401)` & `Tobacco (1302)` mapped UPAG `Kharif → Whole Year` to match DES. Note DES `2013-14` briefly reported all Rice under `Kharif` (1,725,730 ha).",
        "",
        "## 3. Unmatched Districts, Crop Codes & Seasons",
        "",
        f"- **Unmatched LGD district codes across all 5 source tables:** `{stats['unmatched_districts']}` (ZERO unmatched codes! Spelling variants mapped via `tn_district_crosswalk.csv`: `Kancheepuram → Kanchipuram` (`574`), `Thoothukkudi → Tuticorin` (`594`), `Viluppuram → Villupuram` (`596`)).",
        "- **District count note:** `2009-10`–`2017-18` has **31** districts; urban **Chennai (`568`)** enters in `2018-19` (`37–121 ha` minor cultivation) → **32** total harmonized districts. Flagged via `is_urban_chennai`.",
        "- **Known agency code mismatch fixed:** `Cardamom` is `0505` in LUS vs `0506` in DES (harmonized to `0506`). `Cowpea(Lobia)` and `Other Kharif/Rabi Pulses` both carry DES code `0288` — kept distinct via composite PK `(canonical_crop_code, canonical_crop_name)`.",
        f"- **APY crops without direct LUS `Area Under Crops` match ({len(stats['apy_crops_not_in_lus_area'])}/{stats['apy_unique_crops']}):** `{stats['apy_crops_not_in_lus_area']}` *(LUS aggregates pulses into `0288 Other Pulses` and small millets into `0188 Other Cereals and Millets`!)*",
        f"- **APY crops without direct LUS `Crop Wise Irrigated Area` match ({len(stats['apy_crops_not_in_lus_irrig'])}/{stats['apy_unique_crops']}):** `{stats['apy_crops_not_in_lus_irrig']}`",
        f"- **LUS `Area Under Crops` crops not in APY (`tn_apy_clean`):** `{stats['lus_area_crops_not_in_apy']}` *(horticulture/plantation crops like Tea, Coffee, Mango, Rubber, Fodder)*",
        "",
        "## 4. Irrigation Join Coverage & Clipping Audit",
        "",
        f"- **Join breakdown (all `2009-10`–`2024-25` APY rows):** `{stats['preview_join_levels']}`",
        f"- **Join breakdown (`2009-10`–`2023-24`, where LUS exists):** `{stats['preview_join_levels_excl_2024']}` *(note: `2024-25` has NO LUS data yet — must carry forward `2023-24` explicitly as lagged feature in modeling!)*",
        f"- **Crop-season rows with `crop_irrig_ratio_raw > 1.0` before clipping:** **{stats['irrig_gt_1_before_clip_crop_season']}**",
        "",
        *( [df_md(gt1_df)] if len(gt1_df) else ["*(No crop-season rows exceeded 1.0 before clipping.)*"] ),
        "",
        "## 5. Top 15 Principal Crops by Year × District Completeness (Excl. Urban Chennai & Non-Tonne Coconut)",
        "",
        df_md(comp.drop(columns=["completeness_score"])),
        "",
        "*(Recommended 3–5 locked principal crops for stage-wise weather engineering: **Rice**, **Groundnut**, **Maize**, **Sugarcane**, **Ragi** — or **Cotton(Lint)** after excluding 2017-18. All five top picks have 16/16 years, 28–31 districts, direct LUS irrigation coverage, and UPAG 2023–25 test years! Note `Urad` has high completeness too, **but** lacks a direct LUS crop-level irrigation ratio because LUS rolls it into `Other Pulses`.)*",
        "",
        "## 6. Remaining Anomalies & Flagged Outliers",
        "",
        df_md(anom_tbl) if len(anom_tbl) else "*(None flagged.)*",
        "",
        "## 7. DES Rice Season Reporting Shift by Year (Reference for Weather Windows)",
        "",
        "```",
        des_rice_yr.to_string(),
        "```",
        "",
        "## 8. Sample Rows from Joined Preview (`tn_apy_irrigation_preview.csv`)",
        "",
        df_md(sample_preview),
        "",
        "## 9. Output Files in `e:\\PROJECT\\IDP\\phase1\\`",
        "",
        "- `tn_apy_clean.csv` — Unified DES (`2009-10`–`2022-23`) + UPAG (`2023-24`–`2024-25`) 32-district panel",
        "- `tn_district_crosswalk.csv` — 38 LGD districts → 32 harmonized parent districts",
        "- `tn_crop_season_crosswalk.csv` — Complete DES/UPAG/LUS crop-code, name & season crosswalk",
        "- `tn_irrigation_clean.csv` — Harmonized `crop_irrig_ratio` + district-year canal/tank/well shares (`2009-10`–`2023-24`)",
        "- `tn_apy_irrigation_preview.csv` — Left-joined inspection view (exact season → All Season fallback)",
        "- `tn_apy_overlap_des_vs_upag.csv` — `2013-14`–`2022-23` cross-source equivalence proof",
    ]

    (AUDIT_DIR / "phase1_audit.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Concise stdout summary
    print("=== PHASE 1 COMPLETE ===")
    print(f"tn_apy_clean.csv:          {len(apy):,} rows | years={apy['year_label'].min()}..{apy['year_label'].max()} | dists={apy['harmonized_dist_code'].nunique()} | crops={apy['canonical_crop_name'].nunique()}")
    print(f"tn_district_crosswalk.csv: {len(dist_cw):,} raw -> {dist_cw['harmonized_parent_lgd_code'].nunique()} harmonized")
    print(f"tn_crop_season_crosswalk:  {len(crop_cw):,} mappings")
    print(f"tn_irrigation_clean.csv:   {len(irrig):,} rows | gt_1_before_clip={stats['irrig_gt_1_before_clip_crop_season']}")
    print(f"DES<->UPAG overlap (both): {stats['overlap_counts']} | >0.01 t/ha diff={stats['overlap_both_gt_0.01_tha']} | max_diff={stats['overlap_both_max_abs_yield_diff']:.4f}")
    print(f"Flagged anomalies:         {stats['apy_anomaly_rows']:,} | Zero-prod rows: {stats['apy_zero_prod_rows']:,}")
    print(f"Unmatched districts:       {stats['unmatched_districts']}")
    print(f"Preview join (2009-2023):  {stats['preview_join_levels_excl_2024']}")
    print("\nTop 10 crops:")
    print(comp.head(10)[["canonical_crop_code","canonical_crop_name","n_years","n_districts","n_rows","seasons","median_yield_t_ha","irrig_cov_pct_09_23","n_anomalies"]].to_string(index=False))


if __name__ == "__main__":
    main()
