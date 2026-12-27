"""Phase 4 Step 1: AAYC v2 — Multi-Year Rolling Validation & Hinged OOD Penalty.

Improvements over Phase 3:
1. Tunes (alpha, beta, tau) via 3-year rolling validation (2019-20, 2020-21, 2021-22)
   instead of single-year 2021-22 validation.
2. Uses hinged OOD penalty: exp(-alpha * max(0, d_ood - tau)) so ordinary weather
   (d_ood <= tau) keeps full residual weight before uncertainty/completeness gating.
3. Trains final E1-E6 on all pre-test years (2009-10..2021-22) and evaluates on untouched
   temporal test years (2022-23..2024-25).
4. Fixes Stress Test A logging so AAYC_lam1 records mean_lambda = 1.0 accurately.
5. Saves fitted models + artifacts to reports/audits/phase4_aayc_v2.pkl for SHAP explainability.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.features.yield_features import (
    CAT_COLS,
    RAW_WEATHER_COLS,
    IRRIG_COLS,
    GW_COLS,
    SHC_COLS_INFORMATIVE,
    LAG_COLS,
    STRESS_ENV_COLS,
    FoldFeatureState,
)
from src.models.aayc import (
    AAYCModel,
    crop_normalized_rmse,
    encode_cats_for_xgb,
    make_catboost,
    make_rf_pipeline,
    make_ridge_pipeline,
    make_xgb,
)
from src.eval.run_phase3 import compute_macro_and_per_crop, df_md, prep_numeric_types

MASTER_PATH = ROOT / "data" / "processed" / "tn_yield_aayc_master.parquet"
AUDIT_DIR = ROOT / "reports" / "audits"
FIG_DIR = ROOT / "reports" / "figures"

SEED = 42
ROLLING_VAL_YEARS = [2019, 2020, 2021]


def build_fold_data(train_raw: pd.DataFrame, eval_raws: list[pd.DataFrame], shc_cols: list[str]):
    state = FoldFeatureState(base_year=2009).fit(train_raw)
    comp_cols = RAW_WEATHER_COLS + [
        "crop_irrig_ratio", "canal_share_net", "tank_share_net",
        "tubewell_share_net", "other_well_share_net", "well_total_share_net",
        "other_source_share_net", "irrigation_intensity",
        "gw_depth_preseason_m", "gw_depth_season_m",
    ] + shc_cols
    tr = state.transform(train_raw, env_completeness_cols=comp_cols)
    evals = [state.transform(e, env_completeness_cols=comp_cols) for e in eval_raws]
    anom_cols = list(state.anom_cols)
    env_num_cols = list(dict.fromkeys(RAW_WEATHER_COLS + anom_cols + IRRIG_COLS + GW_COLS + ["gw_depth_season_anom_m"] + shc_cols))
    all_num_cols = list(dict.fromkeys(LAG_COLS + env_num_cols))
    tr = prep_numeric_types(tr, all_num_cols)
    evals = [prep_numeric_types(e, all_num_cols) for e in evals]
    return state, comp_cols, env_num_cols, all_num_cols, tr, evals


def run_rolling_val(pre_test: pd.DataFrame, shc_cols: list[str]) -> tuple[dict, pd.DataFrame]:
    """Expanding-window rolling validation across 2019-20, 2020-21, 2021-22."""
    all_yb, all_re, all_cc, all_ood, all_vn, all_y, all_crops, all_yr = [], [], [], [], [], [], [], []
    for i, val_yr in enumerate(ROLLING_VAL_YEARS):
        tr_r = pre_test[pre_test["start_year"] < val_yr].copy()
        va_r = pre_test[pre_test["start_year"] == val_yr].copy()
        state, comp_cols, env_num_cols, all_num_cols, tr, [va] = build_fold_data(tr_r, [va_r], shc_cols)
        y_tr = tr["yield_t_ha"].to_numpy(float)
        y_va = va["yield_t_ha"].to_numpy(float)

        m = AAYCModel(
            stage1_cols=CAT_COLS + LAG_COLS,
            stage2_num_cols=env_num_cols,
            stage2_cat_cols=["canonical_crop_code", "canonical_season"],
            n_residual_models=5,
            seed=SEED + 10 * i,
        )
        s1 = m.fit_stages(tr, y_tr, group_col="start_year")
        comp = m.predict_components(va)
        print(
            f"  Rolling val {val_yr}-{val_yr+1}: n_tr={len(tr)}, n_va={len(va)}, "
            f"S1_OOF={s1['stage1_oof_nrmse']*100:.2f}%, "
            f"lam0={crop_normalized_rmse(y_va, comp['yb'], va['canonical_crop_code'].to_numpy(), m.crop_train_means)*100:.2f}%, "
            f"lam1={crop_normalized_rmse(y_va, np.clip(comp['yb']+comp['re'],0,None), va['canonical_crop_code'].to_numpy(), m.crop_train_means)*100:.2f}%, "
            f"d_ood_med={np.median(comp['d_ood']):.2f}, p80={np.quantile(comp['d_ood'],0.8):.2f}",
            flush=True,
        )
        all_yb.append(comp["yb"]); all_re.append(comp["re"])
        all_cc.append(comp["c_comp"]); all_ood.append(comp["d_ood"]); all_vn.append(comp["var_norm"])
        all_y.append(y_va); all_crops.append(va["canonical_crop_code"].astype(str).to_numpy())
        all_yr.append(np.full(len(va), val_yr))

    arr_yb = np.concatenate(all_yb)
    arr_re = np.concatenate(all_re)
    arr_cc = np.concatenate(all_cc)
    arr_ood = np.concatenate(all_ood)
    arr_vn = np.concatenate(all_vn)
    arr_y = np.concatenate(all_y)
    arr_crops = np.concatenate(all_crops)
    arr_yr = np.concatenate(all_yr)

    # Crop means across pre-test rolling val y_true (for consistent tuning objective)
    crop_means = {c: float(arr_y[arr_crops == c].mean()) for c in sorted(set(arr_crops))}

    tuner = AAYCModel(stage1_cols=[], stage2_num_cols=[], stage2_cat_cols=[])
    gate = tuner.tune_gate_from_arrays(
        arr_yb, arr_re, arr_cc, arr_ood, arr_vn, arr_y, arr_crops, crop_means,
        tau_grid=(0.8, 1.0, 1.25, 1.5, 1.75),
        alpha_grid=(0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0),
        beta_grid=(0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0),
        fixed_tau=None,
    )

    # Build alpha sensitivity table at fixed tau=1.0, beta=gate['tau1_beta'] (transparency!)
    sens_rows = []
    b_fix = gate["tau1_beta"]
    for a in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
        lam = np.clip(arr_cc * np.exp(-a * np.maximum(0.0, arr_ood - 1.0)) * (1.0 / (1.0 + b_fix * arr_vn)), 0.0, 1.0)
        q80_v = float(np.quantile(arr_ood, 0.80))
        yhat = np.clip(arr_yb + lam * arr_re, 0.0, None)
        sens_rows.append({
            "tau": 1.0, "alpha": a, "beta": b_fix,
            "val_nrmse_pct": crop_normalized_rmse(arr_y, yhat, arr_crops, crop_means) * 100.0,
            "val_lam_indist": float(lam[arr_ood < q80_v].mean()),
            "val_lam_top20_ood": float(lam[arr_ood >= q80_v].mean()),
            "val_lam_mean": float(lam.mean()),
        })
    sens_df = pd.DataFrame(sens_rows)

    # Print rolling-val summary
    gate["n_rolling_rows"] = len(arr_y)
    gate["rolling_years"] = [f"{y}-{y+1}" for y in ROLLING_VAL_YEARS]
    return gate, sens_df


def run_stress_test_a(
    e3, e4, aayc: AAYCModel, state: FoldFeatureState, comp_cols: list[str],
    all_num_cols: list[str], tr: pd.DataFrame, te_raw: pd.DataFrame,
    rates=(0.0, 0.10, 0.25, 0.40), n_reps: int = 5,
) -> pd.DataFrame:
    cats = {c: sorted(tr[c].astype(str).unique().tolist()) for c in CAT_COLS}
    mask_pool = [c for c in STRESS_ENV_COLS if c in comp_cols]
    rows = []
    for rate in rates:
        for rep in range(n_reps if rate > 0 else 1):
            te_m = te_raw.copy()
            if rate > 0:
                rng = np.random.default_rng(2000 + int(rate * 100) * 19 + rep)
                mat = rng.random((len(te_m), len(mask_pool))) < rate
                for j, col in enumerate(mask_pool):
                    vals = te_m[col].to_numpy(float).copy()
                    vals[mat[:, j]] = np.nan
                    te_m[col] = vals
            te_t = prep_numeric_types(state.transform(te_m, env_completeness_cols=comp_cols), all_num_cols)
            scale_te = np.array([state.crop_mean_y.get(str(c), 1.0) for c in te_t["canonical_crop_code"]])

            te_x = te_t[CAT_COLS + all_num_cols].copy()
            for c in CAT_COLS:
                te_x[c] = pd.Categorical(te_x[c].astype(str), categories=cats[c])
            p_xgb = np.clip(e3.predict(te_x) * scale_te, 0.0, None)

            te_cb = te_t[CAT_COLS + all_num_cols].copy()
            for c in CAT_COLS:
                te_cb[c] = te_cb[c].astype(str)
            p_cb = np.clip(e4.predict(te_cb) * scale_te, 0.0, None)

            comp_m = aayc.predict_components(te_t)
            lam_full = aayc.compute_lambda(comp_m, mode="full")
            p_aayc = np.clip(comp_m["yb"] + lam_full * comp_m["re"], 0.0, None)
            p_lam1 = np.clip(comp_m["yb"] + comp_m["re"], 0.0, None)

            for mname, pred, ml in [
                ("E3_XGB", p_xgb, np.nan),
                ("E4_CatBoost", p_cb, np.nan),
                ("E6_AAYC_v2", p_aayc, float(lam_full.mean())),
                ("AAYC_lam1", p_lam1, 1.0),  # Fixed logging bug from Phase 3!
            ]:
                ov, _ = compute_macro_and_per_crop(te_t, pred)
                rows.append({
                    "mask_rate": rate, "rep": rep, "model": mname,
                    "RMSE": ov["RMSE"], "non_cane_RMSE": ov["non_cane_RMSE"],
                    "macro_nRMSE_pct": ov["macro_nRMSE_pct"],
                    "mean_lambda": ml, "mean_comp": float(comp_m["c_comp"].mean()),
                })
    raw_df = pd.DataFrame(rows)
    return raw_df.groupby(["mask_rate", "model"], as_index=False).agg(
        RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"),
        non_cane_RMSE_mean=("non_cane_RMSE", "mean"),
        macro_nRMSE_mean=("macro_nRMSE_pct", "mean"), macro_nRMSE_std=("macro_nRMSE_pct", "std"),
        mean_lambda=("mean_lambda", "mean"), mean_comp=("mean_comp", "mean"),
    )


def make_figures_v2(temp_summary: pd.DataFrame, stress_df: pd.DataFrame, fig_df: pd.DataFrame, gate: dict) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # Fig 1: E1-E6 Comparison
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.6))
    labels = [m.replace("_", "\n") for m in temp_summary["model"]]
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
        ax.tick_params(axis="x", labelsize=8.3)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle(
        f"AgroMatch Phase 4 — AAYC v2 (Rolling Val 2019–22, Hinged τ={gate['full_tau']}, α={gate['full_alpha']}, β={gate['full_beta']}) vs E1–E5",
        fontsize=11.5, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_e1_e6_rmse.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Missing-Data Degradation
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    style = {
        "E3_XGB": ("#e67e22", "o-", "E3 XGBoost"),
        "E4_CatBoost": ("#9b59b6", "s-", "E4 CatBoost"),
        "E6_AAYC_v2": ("#c0392b", "^-", f"E6 AAYC v2 (μ_λ={stress_df.loc[(stress_df['model']=='E6_AAYC_v2')&(stress_df['mask_rate']==0),'mean_lambda'].iloc[0]:.2f})"),
        "AAYC_lam1": ("#7f8c8d", "--", "AAYC (λ = 1.0, Unweighted)"),
    }
    for mkey, (col, fmt, lab) in style.items():
        sub = stress_df[stress_df["model"] == mkey].sort_values("mask_rate")
        xs = sub["mask_rate"].to_numpy() * 100.0
        axes[0].errorbar(xs, sub["macro_nRMSE_mean"], yerr=sub["macro_nRMSE_std"].fillna(0), fmt=fmt, color=col, label=lab, capsize=3, linewidth=2)
        axes[1].errorbar(xs, sub["RMSE_mean"], yerr=sub["RMSE_std"].fillna(0), fmt=fmt, color=col, label=lab, capsize=3, linewidth=2)
    axes[0].set_title("Macro Per-Crop nRMSE (%) vs Missingness", fontweight="bold")
    axes[0].set_xlabel("Randomly Masked Environmental Features (%)")
    axes[0].set_ylabel("Macro nRMSE (%)")
    axes[0].set_xticks([0, 10, 25, 40]); axes[0].grid(True, linestyle="--", alpha=0.4); axes[0].legend(fontsize=8.5)
    axes[1].set_title("Pooled RMSE (t/ha) vs Missingness", fontweight="bold")
    axes[1].set_xlabel("Randomly Masked Environmental Features (%)")
    axes[1].set_ylabel("RMSE (t/ha)")
    axes[1].set_xticks([0, 10, 25, 40]); axes[1].grid(True, linestyle="--", alpha=0.4)
    fig.suptitle("Stress Test A — Environmental Feature Missingness (AAYC v2, 5-seed mean ± SD)", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_missing_data_degradation.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Fig 3: Lambda vs OOD distance (hinged tau visible!)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))
    sc = axes[0].scatter(fig_df["d_ood"], fig_df["lambda"], c=fig_df["var_norm"], cmap="plasma", alpha=0.65, s=22, vmin=0, vmax=float(np.quantile(fig_df["var_norm"], 0.95)))
    q80 = float(fig_df["d_ood"].quantile(0.80))
    axes[0].axvline(gate["full_tau"], color="#27ae60", linestyle=":", linewidth=1.6, label=f"Hinge τ = {gate['full_tau']:.2f}")
    axes[0].axvline(q80, color="#c0392b", linestyle="--", linewidth=1.4, label=f"Top-20% OOD ({q80:.2f})")
    cb = fig.colorbar(sc, ax=axes[0]); cb.set_label("var_norm (epistemic uncertainty)")
    axes[0].set_title("AAYC v2 Gate λ vs OOD Weather Distance", fontweight="bold")
    axes[0].set_xlabel("d_OOD (dim-normalized Mahalanobis)")
    axes[0].set_ylabel("Reliability Factor λ ∈ [0, 1]")
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].grid(True, linestyle="--", alpha=0.4); axes[0].legend(fontsize=8.2)

    in_d = fig_df.loc[fig_df["d_ood"] < q80, "lambda"]
    oo_d = fig_df.loc[fig_df["d_ood"] >= q80, "lambda"]
    axes[1].hist(in_d, bins=22, range=(0, 1), alpha=0.65, color="#2980b9", label=f"In-dist (<p80, n={len(in_d)}, μ={in_d.mean():.3f})", density=True)
    axes[1].hist(oo_d, bins=22, range=(0, 1), alpha=0.72, color="#c0392b", label=f"Top-20% OOD (≥p80, n={len(oo_d)}, μ={oo_d.mean():.3f})", density=True)
    axes[1].set_title("Distribution of λ: In-Dist vs Top-20% OOD", fontweight="bold")
    axes[1].set_xlabel("Reliability Factor λ"); axes[1].set_ylabel("Density")
    axes[1].grid(True, linestyle="--", alpha=0.4); axes[1].legend(fontsize=8.2)
    fig.suptitle("AAYC v2 Hinged Reliability Gate Diagnostics — Test Set (2022-23 to 2024-25)", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_lambda_vs_ood.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df = pd.read_parquet(MASTER_PATH)
    for c in CAT_COLS:
        df[c] = df[c].astype(str)

    pre_test = df[df["start_year"] <= 2021].copy()
    te_raw = df[df["start_year"] >= 2022].copy()
    print(f"Pre-test (2009-21): {len(pre_test)} | Untouched test (2022-24): {len(te_raw)}", flush=True)

    print("\n--- Step 1a: Multi-Year Rolling Validation (2019-20, 2020-21, 2021-22) ---", flush=True)
    gate, sens_df = run_rolling_val(pre_test, SHC_COLS_INFORMATIVE)
    print("\nRolling-Val Tuned Gate:", gate, flush=True)
    print("\nHinged tau=1.0 Alpha Sensitivity on Rolling Val:")
    print(sens_df.round(3).to_string(index=False), flush=True)

    print("\n--- Step 1b: Fit Final E1-E6 on 2009-21, Test on 2022-24 ---", flush=True)
    state, comp_cols, env_num_cols, all_num_cols, tr, [te] = build_fold_data(pre_test, [te_raw], SHC_COLS_INFORMATIVE)
    y_tr = tr["yield_t_ha"].to_numpy(float)
    scale_tr = np.array([state.crop_mean_y[str(c)] for c in tr["canonical_crop_code"]])
    scale_te = np.array([state.crop_mean_y.get(str(c), 1.0) for c in te["canonical_crop_code"]])
    u_tr = y_tr / scale_tr

    e1 = make_ridge_pipeline(CAT_COLS, all_num_cols, alpha=10.0)
    e1.fit(tr[CAT_COLS + all_num_cols], np.log1p(y_tr))
    p_e1 = np.clip(np.expm1(e1.predict(te[CAT_COLS + all_num_cols])), 0.0, None)

    e2 = make_rf_pipeline(CAT_COLS, all_num_cols, seed=SEED)
    e2.fit(tr[CAT_COLS + all_num_cols], u_tr)
    p_e2 = np.clip(e2.predict(te[CAT_COLS + all_num_cols]) * scale_te, 0.0, None)

    tr_x, [te_x] = encode_cats_for_xgb(tr[CAT_COLS + all_num_cols], [te[CAT_COLS + all_num_cols]])
    e3 = make_xgb(seed=SEED)
    e3.fit(tr_x, u_tr)
    p_e3 = np.clip(e3.predict(te_x) * scale_te, 0.0, None)

    tr_cb = tr[CAT_COLS + all_num_cols].copy(); te_cb = te[CAT_COLS + all_num_cols].copy()
    for c in CAT_COLS:
        tr_cb[c] = tr_cb[c].astype(str); te_cb[c] = te_cb[c].astype(str)
    cat_idx = [tr_cb.columns.get_loc(c) for c in CAT_COLS]
    e4 = make_catboost(seed=SEED)
    e4.fit(tr_cb, u_tr, cat_features=cat_idx)
    p_e4 = np.clip(e4.predict(te_cb) * scale_te, 0.0, None)

    p_e5 = 0.5 * p_e3 + 0.5 * p_e4

    aayc = AAYCModel(
        stage1_cols=CAT_COLS + LAG_COLS,
        stage2_num_cols=env_num_cols,
        stage2_cat_cols=["canonical_crop_code", "canonical_season"],
        n_residual_models=5,
        seed=SEED,
    )
    s1_info = aayc.fit_stages(tr, y_tr, group_col="start_year")
    aayc.gate_params = gate
    aayc.alpha = gate["full_alpha"]
    aayc.beta = gate["full_beta"]
    aayc.tau = gate["full_tau"]
    aayc.const_lambda = gate["const_lambda"]

    p_e6, comp_te = aayc.predict(te, mode="full")
    p_e6_tau1, comp_t1 = aayc.predict(te, mode="tau1")

    preds = {
        "E1_Ridge": p_e1, "E2_RF": p_e2, "E3_XGB": p_e3,
        "E4_CatBoost": p_e4, "E5_Ensemble": p_e5, "E6_AAYC_v2": p_e6,
    }
    temp_rows, pc_dict = [], {}
    for mname, p in preds.items():
        ov, pc = compute_macro_and_per_crop(te, p)
        temp_rows.append({"model": mname, **ov})
        pc_dict[mname] = pc
    temp_summary = pd.DataFrame(temp_rows)
    print("\n=== PHASE 4 TEMPORAL TEST (Train 2009-21 -> Test 2022-24) ===")
    print(temp_summary[["model", "MAE", "RMSE", "R2", "MAPE", "non_cane_RMSE", "macro_nRMSE_pct", "macro_R2"]].round(3).to_string(index=False), flush=True)

    # Gate ablation
    abl_rows = []
    for mode in ("lam0", "lam1", "const", "comp_only", "ood_only", "unc_only", "tau1", "full"):
        lm = aayc.compute_lambda(comp_te, mode=mode)
        pred_m = np.clip(comp_te["yb"] + lm * comp_te["re"], 0.0, None)
        ov, _ = compute_macro_and_per_crop(te, pred_m)
        abl_rows.append({"gate_mode": mode, "mean_lambda": float(lm.mean()), **ov})
    abl_df = pd.DataFrame(abl_rows)
    print("\n=== AAYC v2 GATE ABLATION ===")
    print(abl_df[["gate_mode", "mean_lambda", "MAE", "RMSE", "non_cane_RMSE", "macro_nRMSE_pct", "R2", "MAPE"]].round(3).to_string(index=False), flush=True)

    # Stress Test A
    print("\n--- Stress Test A (0/10/25/40%, 5 seeds) ---", flush=True)
    stress_df = run_stress_test_a(e3, e4, aayc, state, comp_cols, all_num_cols, tr, te_raw)
    print(stress_df[["mask_rate", "model", "RMSE_mean", "non_cane_RMSE_mean", "macro_nRMSE_mean", "mean_lambda"]].round(3).to_string(index=False), flush=True)

    # Stress Test B: Top 20% OOD
    d_ood = comp_te["d_ood"]
    q80 = float(np.quantile(d_ood, 0.80))
    om = d_ood >= q80
    ood_rows = []
    for lab, pred in [
        ("E3_XGB", p_e3), ("E4_CatBoost", p_e4), ("E5_Ensemble", p_e5),
        ("E6_lam0", comp_te["yb"]),
        ("E6_lam1", np.clip(comp_te["yb"] + comp_te["re"], 0.0, None)),
        ("E6_unc_only", np.clip(comp_te["yb"] + aayc.compute_lambda(comp_te, "unc_only") * comp_te["re"], 0.0, None)),
        ("E6_tau1", p_e6_tau1),
        ("E6_AAYC_v2_full", p_e6),
    ]:
        ov_o, _ = compute_macro_and_per_crop(te.iloc[om], pred[om])
        ov_i, _ = compute_macro_and_per_crop(te.iloc[~om], pred[~om])
        ood_rows.append({"model": lab, "ood_RMSE": ov_o["RMSE"], "ood_non_cane_RMSE": ov_o["non_cane_RMSE"], "ood_macro_nRMSE_pct": ov_o["macro_nRMSE_pct"], "indist_macro_nRMSE_pct": ov_i["macro_nRMSE_pct"]})
    ood_df = pd.DataFrame(ood_rows)
    print(f"\n=== STRESS TEST B: TOP 20% OOD (d_ood >= {q80:.3f}, n={om.sum()}) ===")
    print(ood_df.round(3).to_string(index=False), flush=True)

    in_lam = float(comp_te["lambda"][~om].mean())
    oo_lam = float(comp_te["lambda"][om].mean())
    in_lam_t1 = float(comp_t1["lambda"][~om].mean())
    oo_lam_t1 = float(comp_t1["lambda"][om].mean())
    print(f"\nFull λ: in-dist={in_lam:.3f}, top-20% OOD={oo_lam:.3f} | τ=1.0 λ: in-dist={in_lam_t1:.3f}, top-20% OOD={oo_lam_t1:.3f}")

    # Per-crop comparison
    pc_m = pc_dict["E3_XGB"][["crop", "n", "mean_y", "RMSE", "R2", "MAPE"]].rename(columns={"RMSE": "E3_RMSE", "R2": "E3_R2", "MAPE": "E3_MAPE"})
    for key, pref in [("E4_CatBoost", "E4"), ("E5_Ensemble", "E5"), ("E6_AAYC_v2", "E6")]:
        pc_m = pc_m.merge(pc_dict[key][["crop", "RMSE", "R2", "MAPE"]].rename(columns={"RMSE": f"{pref}_RMSE", "R2": f"{pref}_R2", "MAPE": f"{pref}_MAPE"}), on="crop")

    # Save predictions, model bundle (for SHAP + Economic Ranker demo!), figures, and report
    pred_out = te.copy()
    for mname, p in preds.items():
        pred_out[f"pred_{mname}"] = p
    pred_out["pred_AAYC_v2_tau1"] = p_e6_tau1
    pred_out["aayc_yb"] = comp_te["yb"]; pred_out["aayc_re"] = comp_te["re"]
    pred_out["aayc_var_norm"] = comp_te["var_norm"]; pred_out["aayc_lambda"] = comp_te["lambda"]
    pred_out["aayc_c_comp"] = comp_te["c_comp"]; pred_out["aayc_d_ood"] = comp_te["d_ood"]
    pred_out.to_parquet(AUDIT_DIR / "phase4_aayc_predictions.parquet", index=False)

    with open(AUDIT_DIR / "phase4_aayc_v2.pkl", "wb") as f:
        pickle.dump({"aayc": aayc, "state": state, "tr": tr, "te": te, "env_num_cols": env_num_cols, "all_num_cols": all_num_cols}, f)

    fig_df = pd.DataFrame({"d_ood": comp_te["d_ood"], "lambda": comp_te["lambda"], "var_norm": comp_te["var_norm"], "c_completeness": comp_te["c_comp"]})
    make_figures_v2(temp_summary, stress_df, fig_df, gate)

    md = [
        "# AgroMatch Phase 4 — AAYC v2 Report (Multi-Year Rolling Validation & Hinged OOD Gate)",
        "",
        "## 1. Upgrades Over Phase 3",
        "",
        f"- **Multi-year rolling validation:** Tuned `(α, β, τ)` on **{gate['n_rolling_rows']}** pooled expanding-window OOF rows spanning **3 agricultural years** (`2019-20`, `2020-21`, `2021-22`) instead of a single `2021-22` year.",
        "- **Hinged OOD penalty:** `λ = c_completeness · exp(−α · max(0, d_OOD − τ)) · (1 / (1 + β · var_norm))` — ordinary weather (`d_OOD ≤ τ`) receives zero OOD penalty.",
        f"- **Final training set:** All pre-test years `2009-10`–`2021-22` (**{len(pre_test):,}** rows) → untouched temporal test `2022-23`–`2024-25` (**{len(te_raw):,}** rows). Stage 1 OOF `macro_nRMSE` = **`{s1_info['stage1_oof_nrmse']*100:.2f}%`**.",
        f"- **Tuned gate (rolling val argmin):** **`τ = {gate['full_tau']}`**, **`α = {gate['full_alpha']}`**, **`β = {gate['full_beta']}`** (val `macro_nRMSE = {gate['val_nrmse_full']*100:.2f}%`, mean val `λ = {gate['mean_lam_full_val']:.3f}`).",
        f"- **Fixed `τ = 1.0` gate:** **`α = {gate['tau1_alpha']}`**, **`β = {gate['tau1_beta']}`** (val `macro_nRMSE = {gate['val_nrmse_tau1']*100:.2f}%`, mean val `λ = {gate['mean_lam_tau1_val']:.3f}`).",
        f"- **Other rolling-val optima:** `const_lambda = {gate['const_lambda']:.3f}` | `ood_only α = {gate['ood_only_alpha']}` (τ={gate['ood_only_tau']}) | `unc_only β = {gate['unc_only_beta']}`.",
        "- **Logging fix:** Stress Test A now records `AAYC_lam1`'s true `mean_lambda = 1.000`.",
        "",
        "## 2. Temporal Test Results (`2022-23`–`2024-25`, E1–E6)",
        "",
        df_md(temp_summary[["model", "MAE", "RMSE", "R2", "MAPE", "non_cane_RMSE", "non_cane_R2", "macro_nRMSE_pct", "macro_R2"]]),
        "",
        "### Per-Crop Breakdown (`E3–E6`)",
        "",
        df_md(pc_m),
        "",
        "## 3. AAYC v2 Gate Ablation (Temporal Test Set)",
        "",
        df_md(abl_df[["gate_mode", "mean_lambda", "MAE", "RMSE", "non_cane_RMSE", "macro_nRMSE_pct", "R2", "MAPE"]]),
        "",
        "## 4. Rolling-Val Hinged OOD Sensitivity (`τ = 1.0` Fixed, `β` Fixed at Rolling Optimum)",
        "",
        df_md(sens_df),
        "",
        "## 5. Stress Test A — Random Environmental Missingness (0/10/25/40%, 5-Seed Mean ± SD)",
        "",
        df_md(stress_df[["mask_rate", "model", "RMSE_mean", "RMSE_std", "non_cane_RMSE_mean", "macro_nRMSE_mean", "macro_nRMSE_std", "mean_lambda", "mean_comp"]]),
        "",
        "## 6. Stress Test B — Top 20% Highest `d_OOD` Weather Observations",
        "",
        f"Cutoff: `d_OOD ≥ {q80:.3f}` (**n = {int(om.sum())}** OOD rows vs **{int((~om).sum())}** in-dist rows).",
        f"- **Full AAYC v2 (`τ={gate['full_tau']}`):** mean `λ` in-dist = **`{in_lam:.3f}`**, top-20% OOD = **`{oo_lam:.3f}`**.",
        f"- **Fixed `τ=1.0` AAYC v2:** mean `λ` in-dist = **`{in_lam_t1:.3f}`**, top-20% OOD = **`{oo_lam_t1:.3f}`**.",
        "",
        df_md(ood_df),
        "",
        "## 7. Updated Artifacts",
        "",
        "- `reports/figures/fig1_e1_e6_rmse.png`",
        "- `reports/figures/fig2_missing_data_degradation.png`",
        "- `reports/figures/fig3_lambda_vs_ood.png`",
        "- `reports/audits/phase4_aayc_predictions.parquet` & `phase4_aayc_v2.pkl`",
    ]
    (AUDIT_DIR / "phase4_aayc_v2.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n=== PHASE 4 STEP 1 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
