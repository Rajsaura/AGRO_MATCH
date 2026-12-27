"""Phase 3 Evaluation Pipeline: Yield Baselines (E1-E6), AAYC Ablations, Stress Tests & Spatial CV.

Reads:  data/processed/tn_yield_aayc_master.parquet
Writes:
  - reports/audits/phase3_predictions.parquet
  - reports/audits/phase3_aayc_results.md
  - reports/figures/fig1_e1_e6_rmse.png
  - reports/figures/fig2_missing_data_degradation.png
  - reports/figures/fig3_lambda_vs_ood.png
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

from src.features.yield_features import (
    CAT_COLS,
    RAW_WEATHER_COLS,
    IRRIG_COLS,
    GW_COLS,
    SHC_COLS_ALL,
    SHC_COLS_INFORMATIVE,
    LAG_COLS,
    STRESS_ENV_COLS,
    FoldFeatureState,
)
from src.models.aayc import (
    AAYCModel,
    encode_cats_for_xgb,
    make_catboost,
    make_rf_pipeline,
    make_ridge_pipeline,
    make_xgb,
)

MASTER_PATH = ROOT / "data" / "processed" / "tn_yield_aayc_master.parquet"
AUDIT_DIR = ROOT / "reports" / "audits"
FIG_DIR = ROOT / "reports" / "figures"

SEED = 42


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred)) if np.var(y_true) > 0 else np.nan
    denom = np.where(np.abs(y_true) > 1e-6, np.abs(y_true), np.nan)
    mape = float(np.nanmean(np.abs(y_true - y_pred) / denom) * 100.0)
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape}


def compute_macro_and_per_crop(df: pd.DataFrame, y_pred: np.ndarray) -> tuple[dict, pd.DataFrame]:
    y_true = df["yield_t_ha"].to_numpy(dtype=float)
    crops = df["canonical_crop_name"].astype(str).to_numpy()
    overall = compute_metrics(y_true, y_pred)

    rows = []
    nrmse_list, r2_list, mape_list = [], [], []
    for cname in sorted(set(crops)):
        m = crops == cname
        cm = compute_metrics(y_true[m], y_pred[m])
        mean_y = float(np.mean(y_true[m]))
        nrmse = cm["RMSE"] / max(mean_y, 1e-6) * 100.0
        rows.append({
            "crop": cname,
            "n": int(m.sum()),
            "mean_y": mean_y,
            "MAE": cm["MAE"],
            "RMSE": cm["RMSE"],
            "nRMSE_pct": nrmse,
            "R2": cm["R2"],
            "MAPE": cm["MAPE"],
        })
        nrmse_list.append(nrmse)
        if np.isfinite(cm["R2"]):
            r2_list.append(cm["R2"])
        mape_list.append(cm["MAPE"])

    overall["macro_nRMSE_pct"] = float(np.mean(nrmse_list))
    overall["macro_R2"] = float(np.mean(r2_list)) if r2_list else np.nan
    overall["macro_MAPE"] = float(np.mean(mape_list))
    # Also compute non-Sugarcane pooled RMSE (so Sugarcane ~99 t/ha doesn't hide 5 food/fiber crops!)
    ns = crops != "Sugarcane"
    overall["non_cane_RMSE"] = float(root_mean_squared_error(y_true[ns], y_pred[ns]))
    overall["non_cane_MAE"] = float(mean_absolute_error(y_true[ns], y_pred[ns]))
    overall["non_cane_R2"] = float(r2_score(y_true[ns], y_pred[ns]))
    return overall, pd.DataFrame(rows)


def prep_numeric_types(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    d = df.copy()
    for c in cols:
        d[c] = pd.to_numeric(d[c], errors="coerce").astype(float)
    return d


def fit_eval_baselines_and_aayc(
    train_raw: pd.DataFrame,
    val_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    shc_cols: list[str],
    seed: int = SEED,
) -> dict:
    """Fit FoldFeatureState strictly on train_raw; fit E1-E6; evaluate on test_raw."""
    state = FoldFeatureState(base_year=2009).fit(train_raw)
    comp_cols = RAW_WEATHER_COLS + [
        "crop_irrig_ratio", "canal_share_net", "tank_share_net",
        "tubewell_share_net", "other_well_share_net", "well_total_share_net",
        "other_source_share_net", "irrigation_intensity",
        "gw_depth_preseason_m", "gw_depth_season_m",
    ] + shc_cols

    tr = state.transform(train_raw, env_completeness_cols=comp_cols)
    va = state.transform(val_raw, env_completeness_cols=comp_cols)
    te = state.transform(test_raw, env_completeness_cols=comp_cols)

    anom_cols = list(state.anom_cols)
    env_num_cols = RAW_WEATHER_COLS + anom_cols + IRRIG_COLS + GW_COLS + ["gw_depth_season_anom_m"] + shc_cols
    all_num_cols = LAG_COLS + env_num_cols
    # Deduplicate preserving order
    all_num_cols = list(dict.fromkeys(all_num_cols))
    env_num_cols = list(dict.fromkeys(env_num_cols))

    tr = prep_numeric_types(tr, all_num_cols)
    va = prep_numeric_types(va, all_num_cols)
    te = prep_numeric_types(te, all_num_cols)

    y_tr = tr["yield_t_ha"].to_numpy(dtype=float)
    y_va = va["yield_t_ha"].to_numpy(dtype=float)

    # Crop-mean normalization (u = y / mu_c, mean 1.0 per crop) avoids the 60,000:1 Hessian distortion
    # that sample_weight = 1/mu^2 creates against L2 regularization between Cotton (0.41) and Sugarcane (99 t/ha).
    scale_tr = np.array([state.crop_mean_y[str(c)] for c in tr["canonical_crop_code"]])
    scale_te = np.array([state.crop_mean_y.get(str(c), 1.0) for c in te["canonical_crop_code"]])
    u_tr = y_tr / scale_tr

    # E1: Ridge on log1p(y) (scale-safe across 0.4..146 t/ha crops; unweighted!)
    e1 = make_ridge_pipeline(CAT_COLS, all_num_cols, alpha=10.0)
    e1.fit(tr[CAT_COLS + all_num_cols], np.log1p(y_tr))
    p_e1 = np.clip(np.expm1(e1.predict(te[CAT_COLS + all_num_cols])), 0.0, None)

    # E2: Random Forest (crop-mean-normalized target -> rescaled to t/ha)
    e2 = make_rf_pipeline(CAT_COLS, all_num_cols, seed=seed)
    e2.fit(tr[CAT_COLS + all_num_cols], u_tr)
    p_e2 = np.clip(e2.predict(te[CAT_COLS + all_num_cols]) * scale_te, 0.0, None)

    # E3: XGBoost (native categorical + native NaN, crop-mean-normalized target)
    tr_x, [va_x, te_x] = encode_cats_for_xgb(tr[CAT_COLS + all_num_cols], [va[CAT_COLS + all_num_cols], te[CAT_COLS + all_num_cols]])
    e3 = make_xgb(seed=seed)
    e3.fit(tr_x, u_tr)
    p_e3 = np.clip(e3.predict(te_x) * scale_te, 0.0, None)

    # E4: CatBoost (primary benchmark, crop-mean-normalized target)
    tr_cb = tr[CAT_COLS + all_num_cols].copy()
    te_cb = te[CAT_COLS + all_num_cols].copy()
    for c in CAT_COLS:
        tr_cb[c] = tr_cb[c].astype(str)
        te_cb[c] = te_cb[c].astype(str)
    cat_idx = [tr_cb.columns.get_loc(c) for c in CAT_COLS]
    e4 = make_catboost(seed=seed)
    e4.fit(tr_cb, u_tr, cat_features=cat_idx)
    p_e4 = np.clip(e4.predict(te_cb) * scale_te, 0.0, None)

    # E5: Fixed-weight 50/50 Ensemble (CatBoost + XGBoost)
    p_e5 = 0.5 * p_e3 + 0.5 * p_e4

    # E6: AAYC (Stage 1: dist/crop/season/granularity + lagged history; Stage 2: environmental residual ensemble; Stage 3: reliability gate)
    s1_cols = CAT_COLS + LAG_COLS
    s2_cat_cols = ["canonical_crop_code", "canonical_season"]  # allow crop/season interaction on weather residuals!
    aayc = AAYCModel(
        stage1_cols=s1_cols,
        stage2_num_cols=env_num_cols,
        stage2_cat_cols=s2_cat_cols,
        n_residual_models=5,
        seed=seed,
    )
    s1_info = aayc.fit_stages(tr, y_tr, group_col="start_year")
    gate_info = aayc.tune_gate(va, y_va)
    p_e6, comp_te = aayc.predict(te, mode="full")

    # Save ablation predictions on test
    ablation_preds = {}
    for mode in ("lam0", "lam1", "const", "comp_only", "ood_only", "unc_only", "full"):
        lam_m = aayc.compute_lambda(comp_te, mode=mode)
        ablation_preds[mode] = np.clip(comp_te["yb"] + lam_m * comp_te["re"], 0.0, None)

    return {
        "state": state,
        "comp_cols": comp_cols,
        "all_num_cols": all_num_cols,
        "env_num_cols": env_num_cols,
        "tr": tr,
        "va": va,
        "te": te,
        "models": {"E1": e1, "E2": e2, "E3": e3, "E4": e4, "E6": aayc},
        "preds": {"E1_Ridge": p_e1, "E2_RF": p_e2, "E3_XGB": p_e3, "E4_CatBoost": p_e4, "E5_Ensemble": p_e5, "E6_AAYC": p_e6},
        "aayc_comp_te": comp_te,
        "aayc_ablation_preds": ablation_preds,
        "gate_info": gate_info,
        "stage1_oof_nrmse": s1_info["stage1_oof_nrmse"],
    }


def run_missing_data_stress_test(res: dict, test_raw: pd.DataFrame, rates=(0.0, 0.10, 0.25, 0.40), n_reps: int = 5) -> pd.DataFrame:
    state: FoldFeatureState = res["state"]
    comp_cols = res["comp_cols"]
    all_num_cols = res["all_num_cols"]
    tr = res["tr"]
    e3, e4, aayc = res["models"]["E3"], res["models"]["E4"], res["models"]["E6"]
    # Consistent XGB categories from tr
    cats = {c: sorted(tr[c].astype(str).unique().tolist()) for c in CAT_COLS}

    rows = []
    # Restrict masking to environmental cols actually present in this run's comp_cols
    mask_pool = [c for c in STRESS_ENV_COLS if c in comp_cols]
    for rate in rates:
        for rep in range(n_reps if rate > 0 else 1):
            te_m = test_raw.copy()
            if rate > 0:
                rng = np.random.default_rng(1000 + int(rate * 100) * 17 + rep)
                mat = rng.random((len(te_m), len(mask_pool))) < rate
                for j, col in enumerate(mask_pool):
                    vals = te_m[col].to_numpy(dtype=float).copy()
                    vals[mat[:, j]] = np.nan
                    te_m[col] = vals
            te_t = prep_numeric_types(state.transform(te_m, env_completeness_cols=comp_cols), all_num_cols)
            scale_te = np.array([state.crop_mean_y.get(str(c), 1.0) for c in te_t["canonical_crop_code"]])

            # E3 XGB
            te_x = te_t[CAT_COLS + all_num_cols].copy()
            for c in CAT_COLS:
                te_x[c] = pd.Categorical(te_x[c].astype(str), categories=cats[c])
            p_xgb = np.clip(e3.predict(te_x) * scale_te, 0.0, None)

            # E4 CatBoost
            te_cb = te_t[CAT_COLS + all_num_cols].copy()
            for c in CAT_COLS:
                te_cb[c] = te_cb[c].astype(str)
            p_cb = np.clip(e4.predict(te_cb) * scale_te, 0.0, None)

            # E6 AAYC (full) + AAYC (lam=1) for diagnostic comparison
            p_aayc, comp_m = aayc.predict(te_t, mode="full")
            p_lam1 = np.clip(comp_m["yb"] + comp_m["re"], 0.0, None)

            for mname, pred in [("E3_XGB", p_xgb), ("E4_CatBoost", p_cb), ("E6_AAYC_full", p_aayc), ("AAYC_lam1", p_lam1)]:
                ov, _ = compute_macro_and_per_crop(te_t, pred)
                rows.append({
                    "mask_rate": rate,
                    "rep": rep,
                    "model": mname,
                    "RMSE": ov["RMSE"],
                    "non_cane_RMSE": ov["non_cane_RMSE"],
                    "macro_nRMSE_pct": ov["macro_nRMSE_pct"],
                    "mean_lambda": float(comp_m["lambda"].mean()) if "AAYC" in mname else np.nan,
                    "mean_comp": float(comp_m["c_comp"].mean()),
                })

    raw_df = pd.DataFrame(rows)
    agg = (
        raw_df.groupby(["mask_rate", "model"], as_index=False)
        .agg(
            RMSE_mean=("RMSE", "mean"),
            RMSE_std=("RMSE", "std"),
            non_cane_RMSE_mean=("non_cane_RMSE", "mean"),
            macro_nRMSE_mean=("macro_nRMSE_pct", "mean"),
            macro_nRMSE_std=("macro_nRMSE_pct", "std"),
            mean_lambda=("mean_lambda", "mean"),
            mean_comp=("mean_comp", "mean"),
        )
    )
    return agg


def run_spatial_cv(df: pd.DataFrame, shc_cols: list[str], n_splits: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """5-fold Leave-District-Group-Out CV (unseen districts!). Tunes alpha/beta on inner held-out district."""
    gkf = GroupKFold(n_splits=n_splits)
    groups = df["harmonized_dist_code"].astype(str).to_numpy()
    oof_records = []

    for fold_i, (trval_idx, te_idx) in enumerate(gkf.split(df, groups=groups)):
        trval = df.iloc[trval_idx].copy()
        te = df.iloc[te_idx].copy()

        # Inner district-grouped val split (20% of training districts) for leak-free lambda tuning
        inner_gkf = GroupKFold(n_splits=5)
        tr_sub_idx, va_sub_idx = next(inner_gkf.split(trval, groups=trval["harmonized_dist_code"].astype(str).to_numpy()))
        tr = trval.iloc[tr_sub_idx].copy()
        va = trval.iloc[va_sub_idx].copy()

        res = fit_eval_baselines_and_aayc(tr, va, te, shc_cols=shc_cols, seed=SEED + fold_i)
        fold_df = pd.DataFrame({
            "fold": fold_i,
            "start_year": te["start_year"].to_numpy(),
            "harmonized_dist_code": te["harmonized_dist_code"].astype(str).to_numpy(),
            "canonical_crop_name": te["canonical_crop_name"].astype(str).to_numpy(),
            "yield_t_ha": te["yield_t_ha"].to_numpy(dtype=float),
            "lambda": res["aayc_comp_te"]["lambda"],
            "d_ood": res["aayc_comp_te"]["d_ood"],
            "yb": res["aayc_comp_te"]["yb"],
            "re": res["aayc_comp_te"]["re"],
        })
        for mname, p in res["preds"].items():
            fold_df[mname] = p
        oof_records.append(fold_df)
        print(f"  Spatial fold {fold_i + 1}/{n_splits}: n_test={len(te)}, alpha={res['gate_info']['full_alpha']}, beta={res['gate_info']['full_beta']}")

    oof = pd.concat(oof_records, ignore_index=True)
    summ_rows = []
    for mname in ("E1_Ridge", "E2_RF", "E3_XGB", "E4_CatBoost", "E5_Ensemble", "E6_AAYC"):
        ov, _ = compute_macro_and_per_crop(oof, oof[mname].to_numpy())
        summ_rows.append({"model": mname, **ov})
    return pd.DataFrame(summ_rows), oof


def make_figures(temp_summary: pd.DataFrame, stress_df: pd.DataFrame, pred_df: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # --- Figure 1: E1-E6 Comparison (Macro nRMSE %, Non-Sugarcane RMSE, Pooled RMSE) ---
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    models = temp_summary["model"].tolist()
    labels = [m.replace("_", "\n") for m in models]
    colors = ["#7f8c8d", "#3498db", "#e67e22", "#9b59b6", "#16a085", "#c0392b"]

    for ax, col, title, ylabel in [
        (axes[0], "macro_nRMSE_pct", "Macro Per-Crop nRMSE (%)\n(Equal weight across 6 crops)", "Mean RMSE / Mean Yield (%)"),
        (axes[1], "non_cane_RMSE", "Non-Sugarcane Pooled RMSE\n(Rice, Maize, Ragi, Groundnut, Cotton)", "RMSE (t/ha)"),
        (axes[2], "RMSE", "Overall Pooled RMSE\n(Dominated by Sugarcane ~99 t/ha)", "RMSE (t/ha)"),
    ]:
        vals = temp_summary[col].to_numpy()
        bars = ax.bar(labels, vals, color=colors, edgecolor="black", linewidth=0.6)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", labelsize=8.5)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("AgroMatch Phase 3 — Temporal Test Set (2022-23 to 2024-25): E1–E6 Comparison", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_e1_e6_rmse.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Missing-Data Degradation Curve (0 / 10 / 25 / 40%) ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    style = {
        "E3_XGB": ("#e67e22", "o-", "E3 XGBoost"),
        "E4_CatBoost": ("#9b59b6", "s-", "E4 CatBoost"),
        "E6_AAYC_full": ("#c0392b", "^-", "E6 AAYC (Adaptive λ)"),
        "AAYC_lam1": ("#7f8c8d", "--", "AAYC (λ = 1, Unweighted)"),
    }
    for mkey, (col, fmt, lab) in style.items():
        sub = stress_df[stress_df["model"] == mkey].sort_values("mask_rate")
        xs = sub["mask_rate"].to_numpy() * 100.0
        axes[0].errorbar(xs, sub["macro_nRMSE_mean"], yerr=sub["macro_nRMSE_std"].fillna(0), fmt=fmt, color=col, label=lab, capsize=3, linewidth=2)
        axes[1].errorbar(xs, sub["RMSE_mean"], yerr=sub["RMSE_std"].fillna(0), fmt=fmt, color=col, label=lab, capsize=3, linewidth=2)

    axes[0].set_title("Macro Per-Crop nRMSE (%) vs Missingness", fontweight="bold")
    axes[0].set_xlabel("Randomly Masked Environmental Features (%)")
    axes[0].set_ylabel("Macro nRMSE (%)")
    axes[0].set_xticks([0, 10, 25, 40])
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8.5)

    axes[1].set_title("Pooled RMSE (t/ha) vs Missingness", fontweight="bold")
    axes[1].set_xlabel("Randomly Masked Environmental Features (%)")
    axes[1].set_ylabel("RMSE (t/ha)")
    axes[1].set_xticks([0, 10, 25, 40])
    axes[1].grid(True, linestyle="--", alpha=0.4)

    fig.suptitle("Stress Test A — Environmental Feature Missingness Degradation (5-seed mean ± SD)", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_missing_data_degradation.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: Lambda Distribution & Scatter vs OOD Distance ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    sc = axes[0].scatter(
        pred_df["d_ood"],
        pred_df["lambda"],
        c=pred_df["c_completeness"],
        cmap="viridis",
        alpha=0.65,
        s=22,
        edgecolor="none",
    )
    q80 = float(pred_df["d_ood"].quantile(0.80))
    axes[0].axvline(q80, color="#c0392b", linestyle="--", linewidth=1.4, label=f"Top-20% OOD cutoff ({q80:.2f})")
    cb = fig.colorbar(sc, ax=axes[0])
    cb.set_label("c_completeness")
    axes[0].set_title("Reliability Gate λ vs OOD Weather Distance", fontweight="bold")
    axes[0].set_xlabel("d_OOD (dim-normalized Mahalanobis)")
    axes[0].set_ylabel("Reliability Factor λ ∈ [0, 1]")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8.5)

    in_dist = pred_df.loc[pred_df["d_ood"] < q80, "lambda"]
    ood_top = pred_df.loc[pred_df["d_ood"] >= q80, "lambda"]
    axes[1].hist(in_dist, bins=20, alpha=0.65, color="#2980b9", label=f"In-dist (<p80, n={len(in_dist)}, μ={in_dist.mean():.3f})", density=True)
    axes[1].hist(ood_top, bins=20, alpha=0.70, color="#c0392b", label=f"Top-20% OOD (≥p80, n={len(ood_top)}, μ={ood_top.mean():.3f})", density=True)
    axes[1].set_title("Distribution of λ: In-Dist vs Top-20% OOD", fontweight="bold")
    axes[1].set_xlabel("Reliability Factor λ")
    axes[1].set_ylabel("Density")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8.5)

    fig.suptitle("AAYC Reliability Gate Diagnostics — Temporal Test Set (2022-23 to 2024-25)", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_lambda_vs_ood.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def df_md(frame: pd.DataFrame, float_fmt: str = ".3f") -> str:
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in frame.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                vals.append("NaN" if pd.isna(v) else format(float(v), float_fmt))
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(MASTER_PATH)
    df["harmonized_dist_code"] = df["harmonized_dist_code"].astype(str)
    df["canonical_crop_code"] = df["canonical_crop_code"].astype(str)
    df["canonical_season"] = df["canonical_season"].astype(str)
    df["season_granularity"] = df["season_granularity"].astype(str)
    print(f"Loaded master: {df.shape} | years={df['start_year'].min()}..{df['start_year'].max()}")

    # Primary Temporal Split
    tr_raw = df[df["start_year"] <= 2020].copy()
    va_raw = df[df["start_year"] == 2021].copy()
    te_raw = df[df["start_year"] >= 2022].copy()
    print(f"Temporal split: train={len(tr_raw)} (2009-20), val={len(va_raw)} (2021), test={len(te_raw)} (2022-24)")

    print("\n--- Running Primary Temporal Split (E1-E6, SHC_COLS_INFORMATIVE) ---")
    main_res = fit_eval_baselines_and_aayc(tr_raw, va_raw, te_raw, shc_cols=SHC_COLS_INFORMATIVE, seed=SEED)
    print("AAYC tuned gate (on 2021-22 val):", main_res["gate_info"])

    # Overall E1-E6 summary table
    temp_rows = []
    per_crop_dict = {}
    for mname, pred in main_res["preds"].items():
        ov, pc = compute_macro_and_per_crop(main_res["te"], pred)
        temp_rows.append({"model": mname, **ov})
        per_crop_dict[mname] = pc
    temp_summary = pd.DataFrame(temp_rows)
    print("\n=== TEMPORAL TEST SUMMARY (2022-23..2024-25) ===")
    print(temp_summary[["model", "MAE", "RMSE", "R2", "MAPE", "non_cane_RMSE", "macro_nRMSE_pct", "macro_R2"]].round(3).to_string(index=False))

    # Ablation 1: Lambda gate variants
    abl_rows = []
    for mode, pred in main_res["aayc_ablation_preds"].items():
        ov, _ = compute_macro_and_per_crop(main_res["te"], pred)
        lam_m = main_res["aayc_comp_te"]
        if mode == "lam0":
            mean_l = 0.0
        elif mode == "lam1":
            mean_l = 1.0
        elif mode == "const":
            mean_l = main_res["gate_info"]["const_lambda"]
        elif mode == "comp_only":
            mean_l = float(lam_m["c_comp"].mean())
        elif mode == "ood_only":
            mean_l = float(np.exp(-main_res["gate_info"]["ood_only_alpha"] * lam_m["d_ood"]).mean())
        elif mode == "unc_only":
            mean_l = float((1.0 / (1.0 + main_res["gate_info"]["unc_only_beta"] * lam_m["var_norm"])).mean())
        else:
            mean_l = float(lam_m["lambda"].mean())
        abl_rows.append({"gate_mode": mode, "mean_lambda": mean_l, **ov})
    abl_df = pd.DataFrame(abl_rows)
    print("\n=== AAYC GATE ABLATION ===")
    print(abl_df[["gate_mode", "mean_lambda", "RMSE", "non_cane_RMSE", "macro_nRMSE_pct", "R2", "MAPE"]].round(3).to_string(index=False))

    # Stress Test A: Missing Data (0 / 10 / 25 / 40%)
    print("\n--- Running Stress Test A (Missing Environmental Data, 5 seeds) ---")
    stress_df = run_missing_data_stress_test(main_res, te_raw)
    print(stress_df[["mask_rate", "model", "RMSE_mean", "non_cane_RMSE_mean", "macro_nRMSE_mean", "mean_lambda"]].round(3).to_string(index=False))

    # Stress Test B: Top 20% highest d_OOD test observations
    te_d_ood = main_res["aayc_comp_te"]["d_ood"]
    q80 = float(np.quantile(te_d_ood, 0.80))
    ood_mask = te_d_ood >= q80
    ood_rows = []
    for label, pred in [
        ("E3_XGB", main_res["preds"]["E3_XGB"]),
        ("E4_CatBoost", main_res["preds"]["E4_CatBoost"]),
        ("E5_Ensemble", main_res["preds"]["E5_Ensemble"]),
        ("E6_lam0_BaseOnly", main_res["aayc_ablation_preds"]["lam0"]),
        ("E6_lam1_Unweighted", main_res["aayc_ablation_preds"]["lam1"]),
        ("E6_AAYC_full", main_res["preds"]["E6_AAYC"]),
    ]:
        ov_ood, _ = compute_macro_and_per_crop(main_res["te"].iloc[ood_mask], pred[ood_mask])
        ov_in, _ = compute_macro_and_per_crop(main_res["te"].iloc[~ood_mask], pred[~ood_mask])
        ood_rows.append({
            "model": label,
            "ood_RMSE": ov_ood["RMSE"],
            "ood_non_cane_RMSE": ov_ood["non_cane_RMSE"],
            "ood_macro_nRMSE_pct": ov_ood["macro_nRMSE_pct"],
            "indist_macro_nRMSE_pct": ov_in["macro_nRMSE_pct"],
        })
    ood_df = pd.DataFrame(ood_rows)
    print(f"\n=== STRESS TEST B: TOP 20% OOD (d_ood >= {q80:.3f}, n={ood_mask.sum()}) ===")
    print(ood_df.round(3).to_string(index=False))

    # SHC Ablation (all 22 vs informative 17 vs no SHC)
    print("\n--- Running SHC Ablation ---")
    shc_rows = []
    for s_label, s_cols in [
        ("all_22_SHC", SHC_COLS_ALL),
        ("informative_17_SHC", SHC_COLS_INFORMATIVE),
        ("no_SHC", []),
    ]:
        r_s = main_res if s_label == "informative_17_SHC" else fit_eval_baselines_and_aayc(tr_raw, va_raw, te_raw, shc_cols=s_cols, seed=SEED)
        ov_e4, _ = compute_macro_and_per_crop(r_s["te"], r_s["preds"]["E4_CatBoost"])
        ov_e6, _ = compute_macro_and_per_crop(r_s["te"], r_s["preds"]["E6_AAYC"])
        shc_rows.append({
            "shc_config": s_label,
            "E4_CatBoost_RMSE": ov_e4["RMSE"],
            "E4_macro_nRMSE_pct": ov_e4["macro_nRMSE_pct"],
            "E6_AAYC_RMSE": ov_e6["RMSE"],
            "E6_macro_nRMSE_pct": ov_e6["macro_nRMSE_pct"],
            "E6_alpha": r_s["gate_info"]["full_alpha"],
            "E6_beta": r_s["gate_info"]["full_beta"],
        })
    shc_abl_df = pd.DataFrame(shc_rows)
    print(shc_abl_df.round(3).to_string(index=False))

    # Groundnut outlier sensitivity check (drop 2016-17 Cuddalore Groundnut Rabi = 8.507 t/ha)
    print("\n--- Running Groundnut Outlier Sensitivity Check ---")
    drop_gn = (tr_raw["year_label"] == "2016-2017") & (tr_raw["harmonized_dist_name"] == "Cuddalore") & (tr_raw["canonical_crop_name"] == "Groundnut") & (tr_raw["canonical_season"] == "Rabi")
    tr_no_gn = tr_raw[~drop_gn].copy()
    r_gn = fit_eval_baselines_and_aayc(tr_no_gn, va_raw, te_raw, shc_cols=SHC_COLS_INFORMATIVE, seed=SEED)
    gn_rows = []
    for tag, r_obj in [("with_outlier_8.507", main_res), ("excl_outlier_8.507", r_gn)]:
        for mname in ("E4_CatBoost", "E6_AAYC"):
            ov, pc = compute_macro_and_per_crop(r_obj["te"], r_obj["preds"][mname])
            g_row = pc[pc["crop"] == "Groundnut"].iloc[0]
            gn_rows.append({
                "train_set": tag, "model": mname,
                "overall_RMSE": ov["RMSE"], "macro_nRMSE_pct": ov["macro_nRMSE_pct"],
                "groundnut_RMSE": g_row["RMSE"], "groundnut_R2": g_row["R2"],
            })
    gn_sens_df = pd.DataFrame(gn_rows)
    print(gn_sens_df.round(3).to_string(index=False))

    # Secondary Spatial Split: 5-fold Leave-District-Group-Out CV
    print("\n--- Running Secondary Spatial 5-Fold District CV ---")
    spatial_summary, spatial_oof = run_spatial_cv(df, shc_cols=SHC_COLS_INFORMATIVE, n_splits=5)
    print(spatial_summary[["model", "MAE", "RMSE", "R2", "MAPE", "non_cane_RMSE", "macro_nRMSE_pct", "macro_R2"]].round(3).to_string(index=False))

    # Save row-level predictions for Phase 4 SHAP explainability
    pred_out = main_res["te"].copy()
    for mname, p in main_res["preds"].items():
        pred_out[f"pred_{mname}"] = p
    for mode, p in main_res["aayc_ablation_preds"].items():
        pred_out[f"pred_AAYC_{mode}"] = p
    comp_te = main_res["aayc_comp_te"]
    pred_out["aayc_yb"] = comp_te["yb"]
    pred_out["aayc_re"] = comp_te["re"]
    pred_out["aayc_var_raw"] = comp_te["var_raw"]
    pred_out["aayc_var_norm"] = comp_te["var_norm"]
    pred_out["aayc_lambda"] = comp_te["lambda"]
    pred_out["aayc_c_comp"] = comp_te["c_completeness"] if "c_completeness" in comp_te else comp_te["c_comp"]
    pred_out["aayc_d_ood"] = comp_te["d_ood"]
    pred_out.to_parquet(AUDIT_DIR / "phase3_predictions.parquet", index=False)

    # Also build per-crop side-by-side table for E3, E4, E5, E6
    pc_e3 = per_crop_dict["E3_XGB"][["crop", "n", "mean_y", "RMSE", "R2", "MAPE"]].rename(columns={"RMSE": "E3_RMSE", "R2": "E3_R2", "MAPE": "E3_MAPE"})
    pc_e4 = per_crop_dict["E4_CatBoost"][["crop", "RMSE", "R2", "MAPE"]].rename(columns={"RMSE": "E4_RMSE", "R2": "E4_R2", "MAPE": "E4_MAPE"})
    pc_e5 = per_crop_dict["E5_Ensemble"][["crop", "RMSE", "R2", "MAPE"]].rename(columns={"RMSE": "E5_RMSE", "R2": "E5_R2", "MAPE": "E5_MAPE"})
    pc_e6 = per_crop_dict["E6_AAYC"][["crop", "RMSE", "R2", "MAPE"]].rename(columns={"RMSE": "E6_RMSE", "R2": "E6_R2", "MAPE": "E6_MAPE"})
    pc_merged = pc_e3.merge(pc_e4, on="crop").merge(pc_e5, on="crop").merge(pc_e6, on="crop")

    # Generate 3 publication-ready PNG figures (avoid duplicate column names!)
    fig_df = pd.DataFrame({
        "d_ood": pred_out["aayc_d_ood"].to_numpy(dtype=float),
        "lambda": pred_out["aayc_lambda"].to_numpy(dtype=float),
        "c_completeness": pred_out["aayc_c_comp"].to_numpy(dtype=float),
    })
    make_figures(temp_summary, stress_df, fig_df)

    # Write honest, comprehensive Markdown report
    best_macro_model = temp_summary.sort_values("macro_nRMSE_pct").iloc[0]["model"]
    best_raw_model = temp_summary.sort_values("RMSE").iloc[0]["model"]
    e6_row = temp_summary[temp_summary["model"] == "E6_AAYC"].iloc[0]
    e4_row = temp_summary[temp_summary["model"] == "E4_CatBoost"].iloc[0]
    e5_row = temp_summary[temp_summary["model"] == "E5_Ensemble"].iloc[0]
    gi = main_res["gate_info"]
    in_lam_mean = float(pred_out.loc[pred_out["aayc_d_ood"] < q80, "aayc_lambda"].mean())
    ood_lam_mean = float(pred_out.loc[pred_out["aayc_d_ood"] >= q80, "aayc_lambda"].mean())

    md = [
        "# AgroMatch Phase 3 — Yield Baselines (E1–E6) & AAYC Ablation Report",
        "",
        "Dataset: `data/processed/tn_yield_aayc_master.parquet` (**4,436 rows**, 6 locked crops, 31 Tamil Nadu districts, `2009-10`–`2024-25`, Cotton `2017-18` & Chennai `568` excluded).",
        "",
        "## 1. Experimental Protocol & Leakage Controls",
        "",
        f"- **Primary Temporal Split:** Train = `2009-10`–`2020-21` (**{len(tr_raw):,}** rows), Validation = `2021-22` (**{len(va_raw):,}** rows — tunes AAYC `alpha`, `beta`), Test = `2022-23`–`2024-25` (**{len(te_raw):,}** rows).",
        "- **Secondary Spatial Split:** 5-fold `GroupKFold` by `harmonized_dist_code` (unseen districts; tunes `alpha`, `beta` strictly on an inner district-grouped val fold).",
        "- **Scale-Balancing Note (Critical):** Because Sugarcane averages **~99 t/ha** while Cotton averages **~0.41 t/ha**, standard pooled MSE allocates >99.9% of gradient to Sugarcane, while inverse-variance `sample_weight = 1/μ²` creates a `60,000 : 1` Hessian distortion against `l2_leaf_reg` (crushing Sugarcane predictions in an initial debug run!). Instead, tree models (E2–E4, AAYC Stage 1 & 2) fit on **crop-mean-normalized yield** `u = Y / μ_c` (mean 1.0 per crop, computed strictly on the training fold) and rescale outputs back to original `Tonnes/Hectare` (`Y_hat = Y_b + λ · R_e`). E1 Ridge uses `log1p(y)`. We report **both** raw pooled metrics (`RMSE`, `MAE`, `R²`, `MAPE`) **and** scale-invariant metrics (`macro_nRMSE_pct`, `macro_R2`, `non_cane_RMSE`).",
        "- **AAYC Tuning Details (strictly on `2021-22` val, objective = `macro_nRMSE`):**",
        f"  - Stage 1 year-grouped OOF `macro_nRMSE`: **`{main_res['stage1_oof_nrmse'] * 100:.2f}%`**",
        f"  - Tuned Full AAYC: **`alpha = {gi['full_alpha']}`**, **`beta = {gi['full_beta']}`** | OOD-only `alpha = {gi['ood_only_alpha']}` | Uncertainty-only `beta = {gi['unc_only_beta']}` | Constant `λ = {gi['const_lambda']:.3f}`",
        "  - `var_pred` in Stage 3 is normalized per crop by Stage 1's training-fold OOF residual variance (`var_norm = var_k5 / var_oof_crop`) so `beta` is dimensionless across Cotton through Sugarcane.",
        "- **In-Fold Only:** Weather z-scores, CGWB medians, lagged historical yield priors (`year < t`, train-only history), Ledoit-Wolf OOD covariance, and scalers are ALL fitted strictly inside each training fold.",
        "",
        "## 2. Primary Temporal Test Results (E1–E6, `2022-23`–`2024-25`)",
        "",
        df_md(temp_summary[["model", "MAE", "RMSE", "R2", "MAPE", "non_cane_RMSE", "non_cane_R2", "macro_nRMSE_pct", "macro_R2"]]),
        "",
        f"- **Best on scale-invariant `macro_nRMSE_pct`:** **`{best_macro_model}`** (E6 AAYC = `{e6_row['macro_nRMSE_pct']:.2f}%` vs E4 CatBoost = `{e4_row['macro_nRMSE_pct']:.2f}%`, E5 Ensemble = `{e5_row['macro_nRMSE_pct']:.2f}%`)",
        f"- **Best on raw pooled `RMSE` (Sugarcane-heavy):** **`{best_raw_model}`** (E6 AAYC = `{e6_row['RMSE']:.3f}` vs E4 CatBoost = `{e4_row['RMSE']:.3f}`, E5 Ensemble = `{e5_row['RMSE']:.3f}`)",
        "",
        "### Per-Crop Breakdown (Temporal Test Set: `2022-23`–`2024-25`)",
        "",
        df_md(pc_merged),
        "",
        "## 3. Secondary Spatial Split (5-Fold Leave-District-Group-Out CV — Unseen Districts)",
        "",
        df_md(spatial_summary[["model", "MAE", "RMSE", "R2", "MAPE", "non_cane_RMSE", "non_cane_R2", "macro_nRMSE_pct", "macro_R2"]]),
        "",
        "## 4. AAYC Gate Ablation (Temporal Test Set)",
        "",
        df_md(abl_df[["gate_mode", "mean_lambda", "MAE", "RMSE", "non_cane_RMSE", "macro_nRMSE_pct", "R2", "MAPE"]]),
        "",
        "## 5. Stress Test A — Random Environmental Missingness (0 / 10 / 25 / 40%, 5-Seed Mean ± SD)",
        "",
        df_md(stress_df[["mask_rate", "model", "RMSE_mean", "RMSE_std", "non_cane_RMSE_mean", "macro_nRMSE_mean", "macro_nRMSE_std", "mean_lambda", "mean_comp"]]),
        "",
        "## 6. Stress Test B — Top 20% Highest `d_OOD` Weather Observations",
        "",
        f"Cutoff: `d_OOD ≥ {q80:.3f}` (**n = {int(ood_mask.sum())}** OOD test rows vs **{int((~ood_mask).sum())}** in-distribution rows). Mean `λ` on **in-dist** = **`{in_lam_mean:.3f}`** vs **top-20% OOD** = **`{ood_lam_mean:.3f}`**.",
        "",
        df_md(ood_df),
        "",
        "## 7. Static `2023-25` SHC Temporal-Mismatch Ablation",
        "",
        df_md(shc_abl_df),
        "",
        "## 8. Groundnut Outlier Sensitivity Check (`2016-17 Cuddalore Rabi = 8.507 t/ha`)",
        "",
        df_md(gn_sens_df),
        "",
        "## 9. Figures & Saved Artifacts",
        "",
        "- `reports/figures/fig1_e1_e6_rmse.png` — E1–E6 macro nRMSE %, non-Sugarcane RMSE, and pooled RMSE",
        "- `reports/figures/fig2_missing_data_degradation.png` — Missing-data degradation curve (0/10/25/40%)",
        "- `reports/figures/fig3_lambda_vs_ood.png` — Reliability factor `λ` vs `d_OOD` and in-dist vs OOD histograms",
        "- `reports/audits/phase3_predictions.parquet` — Row-level test predictions + AAYC internals for Phase 4 SHAP",
    ]
    (AUDIT_DIR / "phase3_aayc_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n=== PHASE 3 COMPLETE — SAVED REPORT, PREDICTIONS & 3 FIGURES ===")


if __name__ == "__main__":
    main()
