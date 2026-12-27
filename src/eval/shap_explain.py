"""Phase 4 Step 3: SHAP Explainability for AgroMatch.

Generates 3 summary beeswarm PNGs in reports/figures/:
1. shap_crop_reco.png        — Model 1 Crop Suitability (CatBoost Classifier)
2. shap_aayc_baseline.png    — AAYC v2 Stage 1 Baseline (Y_b CatBoost Regressor)
3. shap_aayc_residual.png    — AAYC v2 Stage 2 Residual (R_e XGBoost 5-model ensemble, mean SHAP)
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
from catboost import Pool

from src.features.yield_features import CAT_COLS

AUDIT_DIR = ROOT / "reports" / "audits"
FIG_DIR = ROOT / "reports" / "figures"


def _save_beeswarm(shap_vals: np.ndarray, X_disp: pd.DataFrame, title: str, out_path: Path, max_display: int = 16) -> None:
    plt.figure(figsize=(10.5, 6.2))
    shap.summary_plot(
        shap_vals,
        X_disp,
        plot_type="dot",
        max_display=max_display,
        show=False,
    )
    plt.title(title, fontsize=11.5, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close("all")
    print(f"Saved {out_path}", flush=True)


def explain_crop_reco() -> None:
    with open(AUDIT_DIR / "phase4_crop_reco_model.pkl", "rb") as f:
        bundle = pickle.load(f)
    model = bundle["model"]
    df = bundle["data"].copy()
    feats = bundle["features"]

    # Deterministic subsample of 1,500 rows for crisp, readable beeswarm
    rng = np.random.default_rng(42)
    idx = rng.choice(len(df), size=min(1500, len(df)), replace=False)
    Xs = df.iloc[idx][feats].copy()
    for c in feats[:2]:
        Xs[c] = Xs[c].astype(str)

    # CatBoost native exact TreeSHAP (handles categoricals seamlessly!)
    pool = Pool(Xs, cat_features=[0, 1])
    raw_shap = model.get_feature_importance(pool, type="ShapValues")[:, :-1]

    # Numeric display frame for beeswarm coloring (categoricals encoded cleanly as codes)
    X_disp = Xs.copy()
    for c in feats[:2]:
        X_disp[c] = pd.Categorical(X_disp[c]).codes.astype(float)

    _save_beeswarm(
        raw_shap,
        X_disp,
        "SHAP Summary — Model 1 Crop Suitability (CatBoost, log-odds of adoption)",
        FIG_DIR / "shap_crop_reco.png",
        max_display=16,
    )


def explain_aayc_v2() -> None:
    with open(AUDIT_DIR / "phase4_aayc_v2.pkl", "rb") as f:
        bundle = pickle.load(f)
    aayc = bundle["aayc"]
    te = bundle["te"].copy()

    # 1. Stage 1 Baseline (Y_b CatBoost — normalized units u = Y / mu_c)
    s1_cols = list(aayc.stage1_cols)
    X1 = te[s1_cols].copy()
    cat_idx = []
    for i, c in enumerate(s1_cols):
        if c in CAT_COLS:
            X1[c] = X1[c].astype(str)
            cat_idx.append(i)
    pool1 = Pool(X1, cat_features=cat_idx)
    shap1 = aayc.stage1_model.get_feature_importance(pool1, type="ShapValues")[:, :-1]

    X1_disp = X1.copy()
    for c in s1_cols:
        if c in CAT_COLS:
            X1_disp[c] = pd.Categorical(X1_disp[c]).codes.astype(float)
    _save_beeswarm(
        shap1,
        X1_disp,
        "SHAP Summary — AAYC v2 Stage 1 Baseline Y_b (CatBoost, crop-normalized yield)",
        FIG_DIR / "shap_aayc_baseline.png",
        max_display=11,
    )

    # 2. Stage 2 Residual Ensemble (R_e XGBoost — mean TreeSHAP across K=5 models)
    X2_cols = aayc.stage2_cat_cols + aayc.stage2_num_cols
    X2 = te[X2_cols].copy()
    for c in aayc.stage2_cat_cols:
        X2[c] = pd.Categorical(X2[c].astype(str), categories=aayc.stage2_cats[c])

    shap2_list = []
    for mk in aayc.stage2_models:
        ex = shap.TreeExplainer(mk)
        sv = ex.shap_values(X2)
        shap2_list.append(sv)
    shap2_mean = np.mean(shap2_list, axis=0)

    X2_disp = X2.copy()
    for c in aayc.stage2_cat_cols:
        X2_disp[c] = X2_disp[c].cat.codes.astype(float)
    _save_beeswarm(
        shap2_mean,
        X2_disp,
        "SHAP Summary — AAYC v2 Stage 2 Residual R_e (Mean of 5 XGBoost models, normalized)",
        FIG_DIR / "shap_aayc_residual.png",
        max_display=18,
    )


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    explain_crop_reco()
    explain_aayc_v2()
    print("=== PHASE 4 STEP 3 (SHAP) COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
