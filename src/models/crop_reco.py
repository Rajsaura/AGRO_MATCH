"""Phase 4 Step 2: Model 1 — Crop Suitability Prediction (Tamil Nadu, 39 Crops).

Reads:
  - data/processed/tn_crop_reco_master.parquet (2,020 rows, 39 crops, Coconut excluded)
  - data/processed/tn_shc_district_31.csv
  - data/interim/tn_weather_daily_nasa.parquet
  - data/interim/tn_apy_clean.csv (for secondary temporal holdout on UPAG-covered crops)
  - data/interim/tn_irrigation_clean.csv

IMPORTANT CAVEAT: Historical cultivation labels reflect farmer ADOPTION (influenced by
markets, MSP, tradition, water infrastructure, and policy), NOT guaranteed agronomic optimality.

Primary Validation (5-Fold District GroupKFold — UNSEEN Districts, ALL 39 Crops):
  Candidate matrix: (31 districts x 4 seasons = 124 query groups) x 39 crops = 4,836 rows.
  Features: ONLY district soil (SHC proportions), seasonal weather normals, district irrigation
  infrastructure shares (NO district_code, NO total_area_ha, NO historical yield/years_grown!).
  Compares: RandomForest, XGBoost, CatBoost Classifier, and CatBoost YetiRank (Ranker).

Secondary Validation (Temporal Holdout: Train 2009-21 -> Test 2022-24):
  Restricted honestly to the 20 UPAG-covered crops present in 2023-24 & 2024-25 so crops
  absent from UPAG aren't falsely scored as "not grown".
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRanker, Pool

PROCESSED = ROOT / "data" / "processed"
INTERIM = ROOT / "data" / "interim"
AUDIT_DIR = ROOT / "reports" / "audits"

SHC_INFO_COLS = [
    "shc_p_low_pct", "shc_p_med_pct", "shc_p_high_pct",
    "shc_k_low_pct", "shc_k_med_pct", "shc_k_high_pct",
    "shc_oc_low_pct", "shc_oc_med_pct", "shc_oc_high_pct",
    "shc_ph_acid_pct", "shc_ph_neutral_pct", "shc_ph_alk_pct",
    "shc_s_def_pct", "shc_zn_def_pct", "shc_fe_def_pct",
    "shc_b_def_pct", "shc_mn_def_pct",
]

WEATHER_NORM_COLS = [
    "norm_rain_total_mm", "norm_rain_std_mm", "norm_tmean_c",
    "norm_tmax_mean_c", "norm_tmin_mean_c", "norm_rh_mean_pct",
    "norm_ws2m_mean_ms", "norm_solar_mean_mj_m2",
    "norm_gwettop_mean", "norm_gwetroot_mean",
]

IRRIG_DIST_COLS = [
    "hist_canal_share_net", "hist_tank_share_net", "hist_well_total_share_net",
    "hist_other_source_share_net", "hist_irrigation_intensity",
]

CAT_FEATURES = ["canonical_crop_code", "canonical_season"]
NUM_FEATURES = SHC_INFO_COLS + WEATHER_NORM_COLS + IRRIG_DIST_COLS
ALL_FEATURES = CAT_FEATURES + NUM_FEATURES

GENERIC_WINDOWS = {
    "Kharif": ((6, 1, 0), (10, 31, 0)),
    "Rabi": ((10, 1, 0), (2, 28, 1)),
    "Summer": ((1, 1, 1), (5, 31, 1)),
    "Whole Year": ((6, 1, 0), (5, 31, 1)),
}


def compute_seasonal_normals(daily: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    rows = []
    for y in years:
        for seas, (s_t, e_t) in GENERIC_WINDOWS.items():
            d0 = pd.Timestamp(y + s_t[2], s_t[0], s_t[1])
            em, ed, ey = e_t
            yr_e = y + ey
            if em == 2 and ed == 28 and pd.Timestamp(yr_e, 1, 1).is_leap_year:
                ed = 29
            d1 = pd.Timestamp(yr_e, em, ed)
            sub = daily[(daily["date"] >= d0) & (daily["date"] <= d1)]
            if len(sub) == 0:
                continue
            g = sub.groupby("harmonized_dist_code", as_index=False).agg(
                rain_total_mm=("PRECTOTCORR", "sum"),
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
            rows.append(g)
    wy = pd.concat(rows, ignore_index=True)
    return wy.groupby(["harmonized_dist_code", "canonical_season"], as_index=False).agg(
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
    )


def ranking_metrics(df_eval: pd.DataFrame, score_col: str, label_col: str = "adopted", rel_col: str = "relevance") -> dict:
    """Evaluate per-(district, season) query groups containing >= 1 positive crop."""
    hit3, hit5, top3_acc, top5_acc, ndcg3, ndcg5, p3, p5, r3, r5 = [], [], [], [], [], [], [], [], [], []
    for _, g in df_eval.groupby(["harmonized_dist_code", "canonical_season"]):
        if g[label_col].sum() == 0:
            continue
        gs = g.sort_values(score_col, ascending=False).reset_index(drop=True)
        y_bin = gs[label_col].to_numpy(float)
        y_rel = gs[rel_col].to_numpy(float)
        n_pos = float(y_bin.sum())

        for k, hit_l, tacc_l, p_l, r_l, nd_l in [
            (3, hit3, top3_acc, p3, r3, ndcg3),
            (5, hit5, top5_acc, p5, r5, ndcg5),
        ]:
            kk = min(k, len(y_bin))
            yk = y_bin[:kk]
            hit_l.append(1.0 if yk.sum() > 0 else 0.0)
            # Top-k Accuracy = fraction of top-k predicted crops that are truly adopted (Precision@k)
            p_l.append(float(yk.sum() / kk))
            r_l.append(float(yk.sum() / n_pos))
            # Strict Top-k match = all k slots true when n_pos >= k, else all positives recovered
            target_hits = min(kk, int(n_pos))
            tacc_l.append(1.0 if yk.sum() >= target_hits else 0.0)
            # Graded NDCG@k
            dcg = float(np.sum((2.0 ** y_rel[:kk] - 1.0) / np.log2(np.arange(2, kk + 2))))
            ideal = np.sort(y_rel)[::-1][:kk]
            idcg = float(np.sum((2.0 ** ideal - 1.0) / np.log2(np.arange(2, kk + 2))))
            nd_l.append(dcg / idcg if idcg > 0 else 0.0)

    y_all = df_eval[label_col].to_numpy(int)
    s_all = df_eval[score_col].to_numpy(float)
    return {
        "n_groups": len(hit3),
        "HitRate@3": float(np.mean(hit3)),
        "HitRate@5": float(np.mean(hit5)),
        "Precision@3": float(np.mean(p3)),
        "Precision@5": float(np.mean(p5)),
        "Recall@3": float(np.mean(r3)),
        "Recall@5": float(np.mean(r5)),
        "Top3_StrictAcc": float(np.mean(top3_acc)),
        "Top5_StrictAcc": float(np.mean(top5_acc)),
        "NDCG@3": float(np.mean(ndcg3)),
        "NDCG@5": float(np.mean(ndcg5)),
        "ROC_AUC": float(roc_auc_score(y_all, s_all)),
        "PR_AUC": float(average_precision_score(y_all, s_all)),
    }


def build_candidate_matrix(
    pos_agg: pd.DataFrame,
    crop_catalog: pd.DataFrame,
    shc: pd.DataFrame,
    w_norm: pd.DataFrame,
    dist_irrig: pd.DataFrame,
    districts: list[str],
    seasons: list[str],
    n_years_max: int,
) -> pd.DataFrame:
    # Cartesian product: district x season x crop_catalog
    idx = pd.MultiIndex.from_product(
        [districts, seasons, crop_catalog["canonical_crop_code"].tolist()],
        names=["harmonized_dist_code", "canonical_season", "canonical_crop_code"],
    )
    grid = idx.to_frame(index=False).merge(crop_catalog, on="canonical_crop_code", how="left")
    grid = grid.merge(
        pos_agg[["harmonized_dist_code", "canonical_season", "canonical_crop_code", "n_years_grown"]],
        on=["harmonized_dist_code", "canonical_season", "canonical_crop_code"],
        how="left",
    )
    grid["n_years_grown"] = grid["n_years_grown"].fillna(0).astype(int)
    grid["adopted"] = (grid["n_years_grown"] > 0).astype(int)
    # Graded relevance 0..3 for NDCG / YetiRank based on historical adoption consistency
    frac = grid["n_years_grown"] / max(n_years_max, 1)
    grid["relevance"] = np.select(
        [grid["n_years_grown"] == 0, frac < 0.25, frac < 0.65, frac >= 0.65],
        [0, 1, 2, 3],
    ).astype(int)

    # Merge environmental features (NO district_code ID, NO yield/area leakage!)
    grid = grid.merge(shc[["harmonized_dist_code"] + SHC_INFO_COLS], on="harmonized_dist_code", how="left")
    grid = grid.merge(w_norm, on=["harmonized_dist_code", "canonical_season"], how="left")
    grid = grid.merge(dist_irrig, on="harmonized_dist_code", how="left")
    grid["query_group"] = grid["harmonized_dist_code"].astype(str) + "__" + grid["canonical_season"].astype(str)
    for c in CAT_FEATURES:
        grid[c] = grid[c].astype(str)
    for c in NUM_FEATURES:
        grid[c] = pd.to_numeric(grid[c], errors="coerce").astype(float)
    return grid.sort_values(["query_group", "canonical_crop_code"]).reset_index(drop=True)


def run_cv_comparison(cand_df: pd.DataFrame, group_col: str = "harmonized_dist_code", n_splits: int = 5) -> tuple[pd.DataFrame, dict]:
    from sklearn.preprocessing import OneHotEncoder
    gkf = GroupKFold(n_splits=n_splits)
    groups = cand_df[group_col].astype(str).to_numpy()
    oof = cand_df[["harmonized_dist_code", "canonical_season", "canonical_crop_code", "adopted", "relevance", "query_group"]].copy()
    for m in ("RF", "XGB", "CatBoost_Cls", "CatBoost_Ranker"):
        oof[m] = 0.0

    for fi, (tr_i, te_i) in enumerate(gkf.split(cand_df, groups=groups)):
        tr = cand_df.iloc[tr_i].sort_values("query_group").reset_index(drop=True)
        te = cand_df.iloc[te_i].sort_values("query_group").reset_index(drop=True)
        orig_te_idx = cand_df.iloc[te_i].sort_values("query_group").index

        # 1. Random Forest
        pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
            ("num", SimpleImputer(strategy="median"), NUM_FEATURES),
        ])
        rf = Pipeline([("pre", pre), ("clf", RandomForestClassifier(n_estimators=300, max_depth=14, min_samples_leaf=3, n_jobs=-1, random_state=42 + fi))])
        rf.fit(tr[ALL_FEATURES], tr["adopted"])
        oof.loc[orig_te_idx, "RF"] = rf.predict_proba(te[ALL_FEATURES])[:, 1]

        # 2. XGBoost Classifier
        cats = {c: sorted(tr[c].unique().tolist()) for c in CAT_FEATURES}
        tr_x = tr[ALL_FEATURES].copy(); te_x = te[ALL_FEATURES].copy()
        for c in CAT_FEATURES:
            tr_x[c] = pd.Categorical(tr_x[c], categories=cats[c])
            te_x[c] = pd.Categorical(te_x[c], categories=cats[c])
        xm = xgb.XGBClassifier(
            n_estimators=350, learning_rate=0.045, max_depth=5, subsample=0.8, colsample_bytree=0.8,
            enable_categorical=True, tree_method="hist", eval_metric="logloss", random_state=42 + fi, n_jobs=-1,
        )
        xm.fit(tr_x, tr["adopted"])
        oof.loc[orig_te_idx, "XGB"] = xm.predict_proba(te_x)[:, 1]

        # 3. CatBoost Classifier
        cb = CatBoostClassifier(
            iterations=500, learning_rate=0.05, depth=6, one_hot_max_size=45,
            random_seed=42 + fi, verbose=0, allow_writing_files=False,
        )
        cb.fit(tr[ALL_FEATURES], tr["adopted"], cat_features=[0, 1])
        oof.loc[orig_te_idx, "CatBoost_Cls"] = cb.predict_proba(te[ALL_FEATURES])[:, 1]

        # 4. CatBoost Ranker (YetiRank on graded relevance 0..3 grouped by district__season!)
        tr_pool = Pool(data=tr[ALL_FEATURES], label=tr["relevance"].to_numpy(float) / 3.0, group_id=tr["query_group"], cat_features=[0, 1])
        te_pool = Pool(data=te[ALL_FEATURES], group_id=te["query_group"], cat_features=[0, 1])
        cbr = CatBoostRanker(
            iterations=450, learning_rate=0.05, depth=6, one_hot_max_size=45,
            loss_function="YetiRank", random_seed=42 + fi, verbose=0, allow_writing_files=False,
        )
        cbr.fit(tr_pool)
        oof.loc[orig_te_idx, "CatBoost_Ranker"] = cbr.predict(te_pool)
        print(f"  Crop reco fold {fi+1}/{n_splits} done", flush=True)

    rows = []
    for m in ("RF", "XGB", "CatBoost_Cls", "CatBoost_Ranker"):
        rows.append({"model": m, **ranking_metrics(oof, m)})
    return pd.DataFrame(rows), {"oof": oof}


def df_md(frame: pd.DataFrame) -> str:
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in frame.iterrows():
        vals = [format(float(row[c]), ".3f") if isinstance(row[c], (float, np.floating)) else str(row[c]) for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    m2 = pd.read_parquet(PROCESSED / "tn_crop_reco_master.parquet")
    shc = pd.read_csv(PROCESSED / "tn_shc_district_31.csv", dtype={"harmonized_dist_code": str})
    daily = pd.read_parquet(INTERIM / "tn_weather_daily_nasa.parquet")
    daily["date"] = pd.to_datetime(daily["date"]); daily["harmonized_dist_code"] = daily["harmonized_dist_code"].astype(str)
    irrig = pd.read_csv(INTERIM / "tn_irrigation_clean.csv", dtype={"harmonized_dist_code": str})
    apy = pd.read_csv(INTERIM / "tn_apy_clean.csv", dtype={"harmonized_dist_code": str, "canonical_crop_code": str})

    # Canonical crop catalog (39 crops from tn_crop_reco_master; exclude Coconut already absent!)
    crop_cat = m2[["canonical_crop_code", "canonical_crop_name"]].drop_duplicates().sort_values("canonical_crop_code").reset_index(drop=True)
    # Note: Cowpea(Lobia) and Other Pulses share code 0288 -> make unique key for catalog using name if needed
    dup_cc = crop_cat[crop_cat.duplicated("canonical_crop_code", keep=False)]
    if len(dup_cc):
        print("Shared crop_code note:", dup_cc.to_dict("records"))
    # Aggregate to unique (dist, season, crop_code) for clean 38-code candidate grid (note Cowpea + Other Pulses share 0288)
    m2_pos = m2.groupby(["harmonized_dist_code", "canonical_season", "canonical_crop_code"], as_index=False)["n_years_grown"].max()
    crop_cat_u = crop_cat.groupby("canonical_crop_code", as_index=False)["canonical_crop_name"].agg(lambda s: " / ".join(sorted(set(s))))

    districts = sorted(shc["harmonized_dist_code"].unique().tolist())
    seasons = ["Kharif", "Rabi", "Summer", "Whole Year"]
    w_norm_all = compute_seasonal_normals(daily, list(range(2009, 2025)))
    dist_irrig_all = (
        irrig[irrig["start_year"] <= 2023].groupby("harmonized_dist_code", as_index=False)[
            ["canal_share_net", "tank_share_net", "well_total_share_net", "other_source_share_net", "irrigation_intensity"]
        ].mean().rename(columns={
            "canal_share_net": "hist_canal_share_net",
            "tank_share_net": "hist_tank_share_net",
            "well_total_share_net": "hist_well_total_share_net",
            "other_source_share_net": "hist_other_source_share_net",
            "irrigation_intensity": "hist_irrigation_intensity",
        })
    )

    # Note: Primary 5-fold District Spatial CV uses all 38 distinct codes (representing all 39 crops in master!)
    cand_spatial = build_candidate_matrix(m2_pos, crop_cat_u[["canonical_crop_code"]], shc, w_norm_all, dist_irrig_all, districts, seasons, n_years_max=16)
    print(f"Spatial candidate matrix: {cand_spatial.shape} | positive rate={cand_spatial['adopted'].mean():.3f} | unique crop codes={cand_spatial['canonical_crop_code'].nunique()}", flush=True)
    sp_summary, sp_extra = run_cv_comparison(cand_spatial, group_col="harmonized_dist_code", n_splits=5)
    print("\n=== PRIMARY: 5-FOLD DISTRICT GROUPKFOLD (UNSEEN DISTRICTS, ALL 39 CROPS / 38 CODES) ===")
    print(sp_summary.round(3).to_string(index=False), flush=True)

    # Secondary: Temporal Holdout (2009-21 -> 2022-24) on UPAG-covered crops ONLY
    apy_ag = apy[(apy["harmonized_dist_code"] != "568") & (~apy["is_non_tonne_unit"]) & ~((apy["canonical_crop_code"] == "1101") & (apy["start_year"] == 2017))].copy()
    upag_crops = sorted(apy_ag.loc[apy_ag["start_year"] >= 2023, "canonical_crop_code"].unique().tolist())
    apy_u = apy_ag[apy_ag["canonical_crop_code"].isin(upag_crops)].copy()
    uc_cat = pd.DataFrame({"canonical_crop_code": upag_crops})
    pos_tr = apy_u[apy_u["start_year"] <= 2021].groupby(["harmonized_dist_code", "canonical_season", "canonical_crop_code"], as_index=False)["start_year"].nunique().rename(columns={"start_year": "n_years_grown"})
    pos_te = apy_u[apy_u["start_year"] >= 2022].groupby(["harmonized_dist_code", "canonical_season", "canonical_crop_code"], as_index=False)["start_year"].nunique().rename(columns={"start_year": "n_years_grown"})

    w_norm_tr = compute_seasonal_normals(daily, list(range(2009, 2022)))
    dist_irrig_tr = (
        irrig[irrig["start_year"] <= 2021].groupby("harmonized_dist_code", as_index=False)[
            ["canal_share_net", "tank_share_net", "well_total_share_net", "other_source_share_net", "irrigation_intensity"]
        ].mean().rename(columns={
            "canal_share_net": "hist_canal_share_net", "tank_share_net": "hist_tank_share_net",
            "well_total_share_net": "hist_well_total_share_net", "other_source_share_net": "hist_other_source_share_net",
            "irrigation_intensity": "hist_irrigation_intensity",
        })
    )
    te_seasons = ["Kharif", "Rabi", "Summer", "Whole Year"]
    cand_tr = build_candidate_matrix(pos_tr, uc_cat, shc, w_norm_tr, dist_irrig_tr, districts, te_seasons, n_years_max=13)
    cand_te = build_candidate_matrix(pos_te, uc_cat, shc, w_norm_tr, dist_irrig_tr, districts, te_seasons, n_years_max=3)

    # Fit XGB, RF, CatBoost Cls & Ranker on 2009-21 -> eval on 2022-24
    temp_rows = []
    from sklearn.preprocessing import OneHotEncoder
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES), ("num", SimpleImputer(strategy="median"), NUM_FEATURES)])
    rf_t = Pipeline([("pre", pre), ("clf", RandomForestClassifier(n_estimators=300, max_depth=14, min_samples_leaf=3, n_jobs=-1, random_state=42))])
    rf_t.fit(cand_tr[ALL_FEATURES], cand_tr["adopted"])
    cand_te["RF"] = rf_t.predict_proba(cand_te[ALL_FEATURES])[:, 1]

    cats_t = {c: sorted(cand_tr[c].unique().tolist()) for c in CAT_FEATURES}
    tx, tex = cand_tr[ALL_FEATURES].copy(), cand_te[ALL_FEATURES].copy()
    for c in CAT_FEATURES:
        tx[c] = pd.Categorical(tx[c], categories=cats_t[c]); tex[c] = pd.Categorical(tex[c], categories=cats_t[c])
    xm_t = xgb.XGBClassifier(n_estimators=350, learning_rate=0.045, max_depth=5, subsample=0.8, colsample_bytree=0.8, enable_categorical=True, tree_method="hist", eval_metric="logloss", random_state=42, n_jobs=-1)
    xm_t.fit(tx, cand_tr["adopted"])
    cand_te["XGB"] = xm_t.predict_proba(tex)[:, 1]

    cb_t = CatBoostClassifier(iterations=500, learning_rate=0.05, depth=6, one_hot_max_size=45, random_seed=42, verbose=0, allow_writing_files=False)
    cb_t.fit(cand_tr[ALL_FEATURES], cand_tr["adopted"], cat_features=[0, 1])
    cand_te["CatBoost_Cls"] = cb_t.predict_proba(cand_te[ALL_FEATURES])[:, 1]

    cbr_t = CatBoostRanker(iterations=450, learning_rate=0.05, depth=6, one_hot_max_size=45, loss_function="YetiRank", random_seed=42, verbose=0, allow_writing_files=False)
    cbr_t.fit(Pool(cand_tr[ALL_FEATURES], label=cand_tr["relevance"].to_numpy(float)/3.0, group_id=cand_tr["query_group"], cat_features=[0, 1]))
    cand_te["CatBoost_Ranker"] = cbr_t.predict(Pool(cand_te[ALL_FEATURES], group_id=cand_te["query_group"], cat_features=[0, 1]))

    for m in ("RF", "XGB", "CatBoost_Cls", "CatBoost_Ranker"):
        temp_rows.append({"model": m, **ranking_metrics(cand_te, m)})
    temp_summary = pd.DataFrame(temp_rows)
    print(f"\n=== SECONDARY: TEMPORAL HOLDOUT (2009-21 -> 2022-24, {len(upag_crops)} UPAG-covered crops) ===")
    print(temp_summary.round(3).to_string(index=False), flush=True)

    # Fit winning full CatBoost Classifier + XGBoost Classifier on full spatial matrix for SHAP explainability
    cb_full = CatBoostClassifier(iterations=500, learning_rate=0.05, depth=6, one_hot_max_size=45, random_seed=42, verbose=0, allow_writing_files=False)
    cb_full.fit(cand_spatial[ALL_FEATURES], cand_spatial["adopted"], cat_features=[0, 1])
    with open(AUDIT_DIR / "phase4_crop_reco_model.pkl", "wb") as f:
        pickle.dump({"model": cb_full, "data": cand_spatial, "crop_cat": crop_cat_u, "features": ALL_FEATURES}, f)

    md = [
        "# AgroMatch Phase 4 — Model 1: Crop Suitability Prediction Results",
        "",
        "Source: `data/processed/tn_crop_reco_master.parquet` (**2,020 positive `(district, crop, season)` rows**, **39 crops**, Coconut excluded; expanded to full `(31 districts × 4 seasons × 38 canonical crop codes)` = **4,712 candidate pairs**, positive rate = " + f"**{cand_spatial['adopted'].mean()*100:.1f}%**; note `Cowpea(Lobia)` and `Other Pulses` share DES code `0288`).",
        "",
        "> **Critical Methodological Caveat (Read Before Interpreting!):**",
        "> Historical cultivation labels (`adopted = 1`, graded `relevance ∈ {0, 1, 2, 3}` by years grown) reflect **observed farmer adoption** — shaped by market access, MSP/procurement, tradition, irrigation infrastructure, and policy subsidies — **NOT guaranteed agronomic optimality or profit maximization**. Economic ranking is kept strictly separate in `src/models/economic_ranker.py`.",
        "",
        "## 1. Leakage-Free Feature Set (Zero District IDs, Zero Target Area/Yield)",
        "",
        "- **Categoricals (2):** `canonical_crop_code`, `canonical_season` (NO `harmonized_dist_code`!)",
        "- **Soil (17 SHC proportions):** `P/K/OC/pH/S/Zn/Fe/B/Mn` (near-constant `N/EC/Cu` excluded; note static `2023-25` caveat).",
        "- **Climate Normals (10):** seasonal mean & SD rainfall, `Tmean/Tmax/Tmin`, `RH`, `WS2M`, solar radiation, `GWETTOP`, `GWETROOT`.",
        "- **Irrigation Infrastructure (5):** district canal/tank/well/other shares & irrigation intensity.",
        "",
        "## 2. Primary Validation — 5-Fold District `GroupKFold` (Unseen Districts, All 39 Crops / 38 Codes)",
        "",
        df_md(sp_summary[["model", "n_groups", "HitRate@3", "HitRate@5", "Precision@3", "Precision@5", "Top3_StrictAcc", "Top5_StrictAcc", "NDCG@3", "NDCG@5", "ROC_AUC", "PR_AUC"]]),
        "",
        "*(Note: `Precision@k` = fraction of top-k recommended crops that were historically cultivated; `Topk_StrictAcc` = 1 if all `min(k, n_pos)` slots hit; `NDCG@k` uses graded consistency relevance `0..3`.)*",
        "",
        f"## 3. Secondary Validation — Temporal Holdout (`2009-21` → `2022-24`, {len(upag_crops)} UPAG-Covered Crops)",
        "",
        "Restricted strictly to crops reported in UPAG `2023-24`–`2024-25` so DES-only horticulture/spices are not falsely marked as absent.",
        "",
        df_md(temp_summary[["model", "n_groups", "HitRate@3", "HitRate@5", "Precision@3", "Precision@5", "Top3_StrictAcc", "Top5_StrictAcc", "NDCG@3", "NDCG@5", "ROC_AUC", "PR_AUC"]]),
        "",
        "## 4. Saved Artifact",
        "",
        "- `reports/audits/phase4_crop_reco_model.pkl` — CatBoost Classifier fitted on full spatial candidate matrix for SHAP (`reports/figures/shap_crop_reco.png`).",
    ]
    (AUDIT_DIR / "phase4_crop_reco_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n=== PHASE 4 STEP 2 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
