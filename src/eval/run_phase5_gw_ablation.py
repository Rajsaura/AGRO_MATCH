"""Phase 5 Step 1: Ablation of CGWB groundwater (gw_*) columns in AAYC v2 Stage 2.

Why: In Phase 4 SHAP (shap_aayc_residual.png), gw_depth_preseason_m ranked #2 largely
because post-March 2023 CGWB data is NaN — acting partly as a 2023-25 regime proxy.

Runs E6 AAYC v2 with identical rolling-val tuning (2019-20..2021-22) and final fit
(2009-10..2021-22 -> test 2022-23..2024-25) WITHOUT gw_* features in Stage 2, compares
directly against Phase 4 (with gw_*), saves shap_aayc_residual_no_gw.png, and appends
the concise comparison table to reports/audits/phase4_aayc_v2.md.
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
import shap

from src.features.yield_features import (
    CAT_COLS,
    RAW_WEATHER_COLS,
    IRRIG_COLS,
    SHC_COLS_INFORMATIVE,
    LAG_COLS,
    STRESS_ENV_COLS,
    FoldFeatureState,
)
from src.models.aayc import AAYCModel, crop_normalized_rmse
from src.eval.run_phase3 import compute_macro_and_per_crop, df_md, prep_numeric_types

MASTER_PATH = ROOT / "data" / "processed" / "tn_yield_aayc_master.parquet"
AUDIT_DIR = ROOT / "reports" / "audits"
FIG_DIR = ROOT / "reports" / "figures"
SEED = 42
ROLLING_VAL_YEARS = [2019, 2020, 2021]

GW_DROP_SET = {"gw_depth_preseason_m", "gw_depth_season_m", "gw_missing_flag", "gw_depth_season_anom_m"}


def build_no_gw_fold(train_raw: pd.DataFrame, eval_raws: list[pd.DataFrame]):
    state = FoldFeatureState(base_year=2009).fit(train_raw)
    comp_cols = RAW_WEATHER_COLS + [
        "crop_irrig_ratio", "canal_share_net", "tank_share_net",
        "tubewell_share_net", "other_well_share_net", "well_total_share_net",
        "other_source_share_net", "irrigation_intensity",
    ] + SHC_COLS_INFORMATIVE
    tr = state.transform(train_raw, env_completeness_cols=comp_cols)
    evals = [state.transform(e, env_completeness_cols=comp_cols) for e in eval_raws]
    anom_cols = list(state.anom_cols)
    env_num_cols = list(dict.fromkeys(
        [c for c in (RAW_WEATHER_COLS + anom_cols + IRRIG_COLS + SHC_COLS_INFORMATIVE) if c not in GW_DROP_SET]
    ))
    all_num_cols = list(dict.fromkeys(LAG_COLS + env_num_cols))
    tr = prep_numeric_types(tr, all_num_cols)
    evals = [prep_numeric_types(e, all_num_cols) for e in evals]
    return state, comp_cols, env_num_cols, all_num_cols, tr, evals


def main() -> None:
    df = pd.read_parquet(MASTER_PATH)
    for c in CAT_COLS:
        df[c] = df[c].astype(str)
    pre_test = df[df["start_year"] <= 2021].copy()
    te_raw = df[df["start_year"] >= 2022].copy()

    # Load Phase 4 (with gw_*) baseline numbers for exact apples-to-apples table
    with open(AUDIT_DIR / "phase4_aayc_v2.pkl", "rb") as f:
        p4_bundle = pickle.load(f)
    p4_aayc: AAYCModel = p4_bundle["aayc"]
    p4_te: pd.DataFrame = p4_bundle["te"]
    p4_pred, p4_comp = p4_aayc.predict(p4_te, mode="full")
    p4_ov, _ = compute_macro_and_per_crop(p4_te, p4_pred)
    p4_q80 = float(np.quantile(p4_comp["d_ood"], 0.80))
    p4_ood_m = p4_comp["d_ood"] >= p4_q80
    p4_ood_ov, _ = compute_macro_and_per_crop(p4_te.iloc[p4_ood_m], p4_pred[p4_ood_m])

    # Rolling val tuning WITHOUT gw_*
    all_yb, all_re, all_cc, all_ood, all_vn, all_y, all_crops = [], [], [], [], [], [], []
    for i, val_yr in enumerate(ROLLING_VAL_YEARS):
        tr_r = pre_test[pre_test["start_year"] < val_yr].copy()
        va_r = pre_test[pre_test["start_year"] == val_yr].copy()
        state, comp_cols, env_num_cols, all_num_cols, tr, [va] = build_no_gw_fold(tr_r, [va_r])
        y_tr = tr["yield_t_ha"].to_numpy(float)
        y_va = va["yield_t_ha"].to_numpy(float)
        m = AAYCModel(
            stage1_cols=CAT_COLS + LAG_COLS,
            stage2_num_cols=env_num_cols,
            stage2_cat_cols=["canonical_crop_code", "canonical_season"],
            n_residual_models=5,
            seed=SEED + 10 * i,
        )
        m.fit_stages(tr, y_tr, group_col="start_year")
        comp = m.predict_components(va)
        all_yb.append(comp["yb"]); all_re.append(comp["re"])
        all_cc.append(comp["c_comp"]); all_ood.append(comp["d_ood"]); all_vn.append(comp["var_norm"])
        all_y.append(y_va); all_crops.append(va["canonical_crop_code"].astype(str).to_numpy())
        print(f"  no-gw rolling val {val_yr}-{val_yr+1} done", flush=True)

    arr_yb, arr_re = np.concatenate(all_yb), np.concatenate(all_re)
    arr_cc, arr_ood, arr_vn = np.concatenate(all_cc), np.concatenate(all_ood), np.concatenate(all_vn)
    arr_y, arr_crops = np.concatenate(all_y), np.concatenate(all_crops)
    crop_means = {c: float(arr_y[arr_crops == c].mean()) for c in sorted(set(arr_crops))}

    tuner = AAYCModel(stage1_cols=[], stage2_num_cols=[], stage2_cat_cols=[])
    gate = tuner.tune_gate_from_arrays(
        arr_yb, arr_re, arr_cc, arr_ood, arr_vn, arr_y, arr_crops, crop_means,
        tau_grid=(0.8, 1.0, 1.25, 1.5, 1.75),
        alpha_grid=(0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0),
        beta_grid=(0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0),
    )
    print("no-gw tuned gate:", {k: gate[k] for k in ("full_tau", "full_alpha", "full_beta", "mean_lam_full_val")}, flush=True)

    # Fit final AAYC v2 WITHOUT gw_* on 2009-21 -> test 2022-24
    state, comp_cols, env_num_cols, all_num_cols, tr, [te] = build_no_gw_fold(pre_test, [te_raw])
    y_tr = tr["yield_t_ha"].to_numpy(float)
    aayc_ng = AAYCModel(
        stage1_cols=CAT_COLS + LAG_COLS,
        stage2_num_cols=env_num_cols,
        stage2_cat_cols=["canonical_crop_code", "canonical_season"],
        n_residual_models=5,
        seed=SEED,
    )
    aayc_ng.fit_stages(tr, y_tr, group_col="start_year")
    aayc_ng.gate_params = gate
    aayc_ng.alpha, aayc_ng.beta, aayc_ng.tau = gate["full_alpha"], gate["full_beta"], gate["full_tau"]
    aayc_ng.const_lambda = gate["const_lambda"]

    ng_pred, ng_comp = aayc_ng.predict(te, mode="full")
    ng_ov, _ = compute_macro_and_per_crop(te, ng_pred)
    ng_q80 = float(np.quantile(ng_comp["d_ood"], 0.80))
    ng_ood_m = ng_comp["d_ood"] >= ng_q80
    ng_ood_ov, _ = compute_macro_and_per_crop(te.iloc[ng_ood_m], ng_pred[ng_ood_m])

    # Stress Test A comparison at 0% and 40% missingness (5 seeds)
    mask_pool_ng = [c for c in STRESS_ENV_COLS if c in comp_cols]
    mask_pool_p4 = [c for c in STRESS_ENV_COLS if c in p4_bundle["env_num_cols"]]
    def stress_at_40(aayc_m, st, c_cols, a_cols, m_pool):
        rmses, nrmses, lams = [], [], []
        for rep in range(5):
            te_m = te_raw.copy()
            rng = np.random.default_rng(2000 + 40 * 19 + rep)
            mat = rng.random((len(te_m), len(m_pool))) < 0.40
            for j, col in enumerate(m_pool):
                vals = te_m[col].to_numpy(float).copy()
                vals[mat[:, j]] = np.nan
                te_m[col] = vals
            te_t = prep_numeric_types(st.transform(te_m, env_completeness_cols=c_cols), a_cols)
            p_m, cm = aayc_m.predict(te_t, mode="full")
            ov, _ = compute_macro_and_per_crop(te_t, p_m)
            rmses.append(ov["RMSE"]); nrmses.append(ov["macro_nRMSE_pct"]); lams.append(float(cm["lambda"].mean()))
        return float(np.mean(rmses)), float(np.mean(nrmses)), float(np.mean(lams))

    p4_comp_cols = [c for c in p4_bundle["env_num_cols"] if not c.endswith("_z") and c not in ("gw_missing_flag", "gw_depth_season_anom_m", "irrig_is_carried_forward")]
    p4_s40_rmse, p4_s40_nrmse, p4_s40_lam = stress_at_40(p4_aayc, p4_bundle["state"], p4_comp_cols, p4_bundle["all_num_cols"], mask_pool_p4)
    ng_s40_rmse, ng_s40_nrmse, ng_s40_lam = stress_at_40(aayc_ng, state, comp_cols, all_num_cols, mask_pool_ng)

    # Save SHAP beeswarm for Stage 2 WITHOUT gw_*
    X2_cols = aayc_ng.stage2_cat_cols + aayc_ng.stage2_num_cols
    X2 = te[X2_cols].copy()
    for c in aayc_ng.stage2_cat_cols:
        X2[c] = pd.Categorical(X2[c].astype(str), categories=aayc_ng.stage2_cats[c])
    sv_list = [shap.TreeExplainer(mk).shap_values(X2) for mk in aayc_ng.stage2_models]
    sv_mean = np.mean(sv_list, axis=0)
    X2_disp = X2.copy()
    for c in aayc_ng.stage2_cat_cols:
        X2_disp[c] = X2_disp[c].cat.codes.astype(float)

    top_feats = pd.Series(np.abs(sv_mean).mean(axis=0), index=X2_cols).sort_values(ascending=False).head(8)
    print("\nTop 8 SHAP drivers (no gw_*):", {k: round(float(v), 4) for k, v in top_feats.items()}, flush=True)

    plt.figure(figsize=(10.5, 6.2))
    shap.summary_plot(sv_mean, X2_disp, plot_type="dot", max_display=18, show=False)
    plt.title("SHAP Summary — AAYC v2 Stage 2 Residual R_e (WITHOUT gw_*; Mean of 5 XGBoost models)", fontsize=11.0, fontweight="bold", pad=12)
    plt.tight_layout()
    out_fig = FIG_DIR / "shap_aayc_residual_no_gw.png"
    plt.savefig(out_fig, dpi=180, bbox_inches="tight")
    plt.close("all")
    print(f"Saved {out_fig}", flush=True)

    # Save clean no-gw bundle too (usable in app.py!)
    with open(AUDIT_DIR / "phase5_aayc_v2_no_gw.pkl", "wb") as f:
        pickle.dump({"aayc": aayc_ng, "state": state, "comp_cols": comp_cols, "tr": tr, "te": te, "env_num_cols": env_num_cols, "all_num_cols": all_num_cols}, f)

    cmp = pd.DataFrame([
        {
            "variant": f"With CGWB gw_* (τ={p4_aayc.tau}, α={p4_aayc.alpha}, β={p4_aayc.beta})",
            "RMSE": p4_ov["RMSE"], "MAE": p4_ov["MAE"], "macro_nRMSE_pct": p4_ov["macro_nRMSE_pct"],
            "non_cane_RMSE": p4_ov["non_cane_RMSE"], "ood_RMSE": p4_ood_ov["RMSE"],
            "stress40_RMSE": p4_s40_rmse, "stress40_macro_nRMSE": p4_s40_nrmse,
            "mean_lam_indist": float(p4_comp["lambda"][~p4_ood_m].mean()),
            "mean_lam_ood": float(p4_comp["lambda"][p4_ood_m].mean()),
        },
        {
            "variant": f"Without gw_* (τ={aayc_ng.tau}, α={aayc_ng.alpha}, β={aayc_ng.beta})",
            "RMSE": ng_ov["RMSE"], "MAE": ng_ov["MAE"], "macro_nRMSE_pct": ng_ov["macro_nRMSE_pct"],
            "non_cane_RMSE": ng_ov["non_cane_RMSE"], "ood_RMSE": ng_ood_ov["RMSE"],
            "stress40_RMSE": ng_s40_rmse, "stress40_macro_nRMSE": ng_s40_nrmse,
            "mean_lam_indist": float(ng_comp["lambda"][~ng_ood_m].mean()),
            "mean_lam_ood": float(ng_comp["lambda"][ng_ood_m].mean()),
        },
    ])
    print("\n=== GW_* ABLATION COMPARISON ===")
    print(cmp.round(3).to_string(index=False), flush=True)

    # Append concise section to reports/audits/phase4_aayc_v2.md
    top_str = ", ".join([f"`{k}` ({v:.4f})" for k, v in top_feats.head(6).items()])
    md_append = [
        "",
        "## 9. Phase 5 Ablation — Removing CGWB `gw_*` Features from Stage 2",
        "",
        "Because CGWB observations end in March 2023, `gw_depth_preseason_m` (`NaN` on 2023–25 test rows) appeared at #2 in `shap_aayc_residual.png` as a partial post-2023 regime proxy. Below is the exact apples-to-apples re-run with all `gw_*` features removed from Stage 2:",
        "",
        df_md(cmp),
        "",
        f"- **Top 6 mean `|SHAP|` drivers without `gw_*`:** {top_str}.",
        "- **Saved figure:** `reports/figures/shap_aayc_residual_no_gw.png` (and model bundle `reports/audits/phase5_aayc_v2_no_gw.pkl`).",
        "",
    ]
    report_path = AUDIT_DIR / "phase4_aayc_v2.md"
    report_txt = report_path.read_text(encoding="utf-8")
    if "## 9. Phase 5 Ablation" in report_txt:
        report_txt = report_txt.split("## 9. Phase 5 Ablation")[0].rstrip() + "\n"
    report_path.write_text(report_txt + "\n".join(md_append), encoding="utf-8")
    print(f"Updated {report_path}", flush=True)


if __name__ == "__main__":
    main()
