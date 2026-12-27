"""AAYC (AgroMatch Adaptive Yield Correction) & baseline model helpers.

AAYC structure:
    Y_hat = Y_b + lambda * R_e
where:
    Stage 1 (Y_b):    CatBoost Regressor on (dist, crop, season, season_granularity) + strictly lagged yield history.
                      Generates leak-free out-of-fold predictions on train_df via year-grouped K-fold CV.
    Stage 2 (R_e):    Ensemble of K=5 seeded/bagged XGBoost Regressors trained on OOF residuals (Y_actual - Y_b_oof)
                      using crop-stage weather deviations, irrigation, SHC proportions, and CGWB depth.
                      Ensemble variance normalized by crop-level OOF residual variance gives scale-invariant var_pred.
    Stage 3 (lambda): c_completeness * exp(-alpha * d_OOD) * (1 / (1 + beta * var_pred_norm))
                      alpha >= 0, beta >= 0 tuned strictly on the validation split (2021-22 in temporal CV).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
from catboost import CatBoostRegressor

from src.features.yield_features import CAT_COLS, LAG_COLS


def encode_cats_for_xgb(train_df: pd.DataFrame, other_dfs: list[pd.DataFrame], cat_cols: list[str] = CAT_COLS):
    """Consistent categorical coding across train/val/test using training-fold categories only."""
    cats = {}
    for c in cat_cols:
        cats[c] = sorted(train_df[c].astype(str).unique().tolist())

    def _apply(df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        for c in cat_cols:
            d[c] = pd.Categorical(d[c].astype(str), categories=cats[c])
        return d

    return _apply(train_df), [_apply(x) for x in other_dfs]


def make_ridge_pipeline(cat_cols: list[str], num_cols: list[str], alpha: float = 10.0) -> Pipeline:
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
        ]), num_cols),
    ])
    return Pipeline([("pre", pre), ("reg", Ridge(alpha=alpha))])


def make_rf_pipeline(cat_cols: list[str], num_cols: list[str], seed: int = 42) -> Pipeline:
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ("num", SimpleImputer(strategy="median"), num_cols),
    ])
    return Pipeline([
        ("pre", pre),
        ("reg", RandomForestRegressor(
            n_estimators=300,
            max_depth=16,
            min_samples_leaf=3,
            n_jobs=-1,
            random_state=seed,
        )),
    ])


def make_xgb(seed: int = 42, **overrides) -> xgb.XGBRegressor:
    params = dict(
        n_estimators=450,
        learning_rate=0.04,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=2.0,
        enable_categorical=True,
        tree_method="hist",
        random_state=seed,
        n_jobs=-1,
    )
    params.update(overrides)
    return xgb.XGBRegressor(**params)


def make_catboost(seed: int = 42, **overrides) -> CatBoostRegressor:
    params = dict(
        iterations=650,
        learning_rate=0.045,
        depth=6,
        l2_leaf_reg=5.0,
        one_hot_max_size=40,  # fast exact splits for low-cardinality (31 dist / 6 crop / 4 season)
        random_seed=seed,
        verbose=0,
        allow_writing_files=False,
    )
    params.update(overrides)
    return CatBoostRegressor(**params)


def crop_normalized_rmse(y_true: np.ndarray, y_pred: np.ndarray, crops: np.ndarray, crop_means: dict[str, float]) -> float:
    """Macro-averaged RMSE/crop_mean_y so tuning treats Cotton & Sugarcane equally."""
    vals = []
    for c in sorted(set(str(x) for x in crops)):
        m = np.array([str(x) == c for x in crops])
        rmse_c = float(np.sqrt(np.mean((y_true[m] - y_pred[m]) ** 2)))
        vals.append(rmse_c / max(crop_means.get(c, float(np.mean(y_true[m]))), 1e-4))
    return float(np.mean(vals))


@dataclass
class AAYCModel:
    """Three-stage AgroMatch Adaptive Yield Correction model."""

    stage1_cols: list[str]
    stage2_num_cols: list[str]
    stage2_cat_cols: list[str]
    n_residual_models: int = 5
    seed: int = 42

    stage1_model: CatBoostRegressor | None = None
    stage2_models: list[xgb.XGBRegressor] | None = None
    stage2_cats: dict | None = None
    crop_oof_resid_var: dict | None = None
    crop_train_means: dict | None = None
    alpha: float = 0.0
    beta: float = 0.0
    tau: float = 1.0  # hinge threshold for OOD penalty: exp(-alpha * max(0, d_ood - tau))
    const_lambda: float = 1.0
    gate_params: dict | None = None  # holds individually tuned ablations too

    def fit_stages(
        self,
        train_df: pd.DataFrame,
        y_train: np.ndarray,
        group_col: str = "start_year",
    ) -> dict:
        """Fit Stage 1 (with year-grouped OOF residuals) and Stage 2 residual ensemble strictly on train_df.

        Fits in crop-mean-normalized yield units (u = y / mu_c, mean 1.0 per crop) so L2/regularization
        acts identically across Cotton (~0.41 t/ha) and Sugarcane (~99 t/ha), then rescales Stage 1/2
        outputs directly back to original Tonnes/Hectare: Y_hat = Y_b + lambda * R_e.
        """
        self.crop_train_means = {
            str(cc): float(max(g["yield_t_ha"].mean(), 1e-4))
            for cc, g in train_df.groupby("canonical_crop_code")
        }
        scale_tr = np.array([self.crop_train_means[str(c)] for c in train_df["canonical_crop_code"]])
        u_train = y_train / scale_tr

        # --- Stage 1 OOF residuals (grouped by year so residuals reflect unseen-year error!) ---
        groups = train_df[group_col].to_numpy()
        n_splits = min(5, len(np.unique(groups)))
        gkf = GroupKFold(n_splits=n_splits)

        ub_oof = np.zeros(len(train_df), dtype=float)
        X1_all = train_df[self.stage1_cols].copy()
        for c in CAT_COLS:
            if c in X1_all.columns:
                X1_all[c] = X1_all[c].astype(str)
        cat_idx = [X1_all.columns.get_loc(c) for c in CAT_COLS if c in X1_all.columns]

        for fold_i, (tr_idx, va_idx) in enumerate(gkf.split(X1_all, u_train, groups=groups)):
            m1 = make_catboost(seed=self.seed + fold_i, iterations=500, depth=5)
            m1.fit(X1_all.iloc[tr_idx], u_train[tr_idx], cat_features=cat_idx)
            ub_oof[va_idx] = np.clip(m1.predict(X1_all.iloc[va_idx]), 0.0, None)

        r_u_oof = u_train - ub_oof
        yb_oof = ub_oof * scale_tr
        r_oof = y_train - yb_oof

        # Crop-level OOF residual variance in normalized units (and t/ha units) for var_pred normalization
        self.crop_oof_resid_var = {}
        for cc in train_df["canonical_crop_code"].astype(str).unique():
            m = train_df["canonical_crop_code"].astype(str).to_numpy() == cc
            self.crop_oof_resid_var[cc] = float(max(np.var(r_oof[m], ddof=1), 1e-6))

        # Fit final Stage 1 on full train_df
        self.stage1_model = make_catboost(seed=self.seed, iterations=600, depth=5)
        self.stage1_model.fit(X1_all, u_train, cat_features=cat_idx)

        # --- Stage 2 residual ensemble (K=5 bagged XGBoost regressors on normalized OOF residuals) ---
        X2_cols = self.stage2_cat_cols + self.stage2_num_cols
        self.stage2_cats = {c: sorted(train_df[c].astype(str).unique().tolist()) for c in self.stage2_cat_cols}
        X2 = train_df[X2_cols].copy()
        for c in self.stage2_cat_cols:
            X2[c] = pd.Categorical(X2[c].astype(str), categories=self.stage2_cats[c])

        rng = np.random.default_rng(self.seed)
        self.stage2_models = []
        for k in range(self.n_residual_models):
            boot_idx = rng.integers(0, len(train_df), size=len(train_df))
            mk = make_xgb(
                seed=self.seed + 100 + k,
                n_estimators=260,
                learning_rate=0.035,
                max_depth=4,
                subsample=0.8,
                colsample_bytree=0.75,
                reg_alpha=0.2,
                reg_lambda=3.0,
            )
            mk.fit(X2.iloc[boot_idx], r_u_oof[boot_idx])
            self.stage2_models.append(mk)

        return {
            "yb_oof": yb_oof,
            "r_oof": r_oof,
            "stage1_oof_nrmse": crop_normalized_rmse(y_train, yb_oof, train_df["canonical_crop_code"].to_numpy(), self.crop_train_means),
        }

    def predict_components(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        scale = np.array([self.crop_train_means.get(str(c), 1.0) for c in df["canonical_crop_code"]])
        X1 = df[self.stage1_cols].copy()
        for c in CAT_COLS:
            if c in X1.columns:
                X1[c] = X1[c].astype(str)
        yb = np.clip(self.stage1_model.predict(X1), 0.0, None) * scale

        X2_cols = self.stage2_cat_cols + self.stage2_num_cols
        X2 = df[X2_cols].copy()
        for c in self.stage2_cat_cols:
            X2[c] = pd.Categorical(X2[c].astype(str), categories=self.stage2_cats[c])

        # Rescale each ensemble residual predictor back to original Tonnes/Hectare
        preds_k = np.vstack([mk.predict(X2) * scale for mk in self.stage2_models])  # (K, N)
        re = preds_k.mean(axis=0)
        var_raw = preds_k.var(axis=0, ddof=1) if preds_k.shape[0] > 1 else np.zeros(len(df))
        # Normalize variance per crop by OOF residual variance -> dimensionless ~[0, 1+]
        denom = np.array([self.crop_oof_resid_var.get(str(c), 1.0) for c in df["canonical_crop_code"]])
        var_norm = var_raw / denom

        return {
            "yb": yb,
            "re": re,
            "var_raw": var_raw,
            "var_norm": var_norm,
            "c_comp": df["c_completeness"].to_numpy(dtype=float),
            "d_ood": df["d_ood"].to_numpy(dtype=float),
        }

    @staticmethod
    def _ood_factor(d_ood: np.ndarray, alpha: float, tau: float) -> np.ndarray:
        return np.exp(-alpha * np.maximum(0.0, d_ood - tau))

    def tune_gate_from_arrays(
        self,
        yb: np.ndarray,
        re: np.ndarray,
        c_comp: np.ndarray,
        d_ood: np.ndarray,
        var_n: np.ndarray,
        y_true: np.ndarray,
        crops: np.ndarray,
        crop_means: dict[str, float],
        tau_grid: tuple[float, ...] = (0.8, 1.0, 1.25, 1.5),
        alpha_grid: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0),
        beta_grid: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0),
        fixed_tau: float | None = None,
    ) -> dict:
        """Tune hinged AAYC gate (alpha, beta, tau) on pooled multi-year rolling validation arrays."""
        def score(lam: np.ndarray) -> float:
            yhat = np.clip(yb + lam * re, 0.0, None)
            return crop_normalized_rmse(y_true, yhat, crops, crop_means)

        # Constant lambda
        best_c, best_cs = 0.0, np.inf
        for lam_val in np.linspace(0.0, 1.0, 41):
            sc = score(np.full(len(y_true), lam_val))
            if sc < best_cs:
                best_cs, best_c = sc, float(lam_val)

        # OOD-only hinged (using fixed_tau or 1.0)
        ood_tau = fixed_tau if fixed_tau is not None else 1.0
        best_a_only, best_as = 0.0, np.inf
        for a in alpha_grid:
            sc = score(self._ood_factor(d_ood, a, ood_tau))
            if sc < best_as:
                best_as, best_a_only = sc, float(a)

        # Uncertainty-only beta
        best_b_only, best_bs = 0.0, np.inf
        for b in beta_grid:
            sc = score(1.0 / (1.0 + b * var_n))
            if sc < best_bs:
                best_bs, best_b_only = sc, float(b)

        # Full hinged AAYC (alpha, beta, tau)
        t_candidates = (fixed_tau,) if fixed_tau is not None else tau_grid
        best_a, best_b, best_t, best_fs = 0.0, 0.0, float(t_candidates[0]), np.inf
        for t in t_candidates:
            for a in alpha_grid:
                w_ood = self._ood_factor(d_ood, a, t)
                for b in beta_grid:
                    lam = np.clip(c_comp * w_ood * (1.0 / (1.0 + b * var_n)), 0.0, 1.0)
                    sc = score(lam)
                    if sc < best_fs:
                        best_fs, best_a, best_b, best_t = sc, float(a), float(b), float(t)

        # Fixed tau=1.0 sub-optimum (for diagnostic comparison)
        best_a_t1, best_b_t1, best_s_t1 = 0.0, 0.0, np.inf
        for a in alpha_grid:
            w_ood = self._ood_factor(d_ood, a, 1.0)
            for b in beta_grid:
                lam = np.clip(c_comp * w_ood * (1.0 / (1.0 + b * var_n)), 0.0, 1.0)
                sc = score(lam)
                if sc < best_s_t1:
                    best_s_t1, best_a_t1, best_b_t1 = sc, float(a), float(b)

        self.alpha = best_a
        self.beta = best_b
        self.tau = best_t
        self.const_lambda = best_c
        self.gate_params = {
            "const_lambda": best_c,
            "ood_only_alpha": best_a_only,
            "ood_only_tau": float(ood_tau),
            "unc_only_beta": best_b_only,
            "full_alpha": best_a,
            "full_beta": best_b,
            "full_tau": best_t,
            "tau1_alpha": best_a_t1,
            "tau1_beta": best_b_t1,
            "val_nrmse_lam0": score(np.zeros(len(y_true))),
            "val_nrmse_lam1": score(np.ones(len(y_true))),
            "val_nrmse_const": best_cs,
            "val_nrmse_comp_only": score(c_comp),
            "val_nrmse_ood_only": best_as,
            "val_nrmse_unc_only": best_bs,
            "val_nrmse_full": best_fs,
            "val_nrmse_tau1": best_s_t1,
            "mean_lam_full_val": float(np.clip(c_comp * self._ood_factor(d_ood, best_a, best_t) * (1.0 / (1.0 + best_b * var_n)), 0.0, 1.0).mean()),
            "mean_lam_tau1_val": float(np.clip(c_comp * self._ood_factor(d_ood, best_a_t1, 1.0) * (1.0 / (1.0 + best_b_t1 * var_n)), 0.0, 1.0).mean()),
        }
        return self.gate_params

    def tune_gate(self, val_df: pd.DataFrame, y_val: np.ndarray, fixed_tau: float | None = 0.0) -> dict:
        """Backward-compatible single-split tuner (default fixed_tau=0.0 matches Phase 3)."""
        comp = self.predict_components(val_df)
        return self.tune_gate_from_arrays(
            comp["yb"], comp["re"], comp["c_comp"], comp["d_ood"], comp["var_norm"],
            y_val, val_df["canonical_crop_code"].to_numpy(), self.crop_train_means,
            fixed_tau=fixed_tau,
        )

    def compute_lambda(self, comp: dict[str, np.ndarray], mode: str = "full") -> np.ndarray:
        if mode == "lam0":
            return np.zeros(len(comp["yb"]))
        if mode == "lam1":
            return np.ones(len(comp["yb"]))
        if mode == "const":
            return np.full(len(comp["yb"]), self.gate_params["const_lambda"])
        if mode == "comp_only":
            return np.clip(comp["c_comp"], 0.0, 1.0)
        if mode == "ood_only":
            return self._ood_factor(comp["d_ood"], self.gate_params["ood_only_alpha"], self.gate_params.get("ood_only_tau", self.tau))
        if mode == "unc_only":
            return 1.0 / (1.0 + self.gate_params["unc_only_beta"] * comp["var_norm"])
        if mode == "tau1":
            return np.clip(
                comp["c_comp"]
                * self._ood_factor(comp["d_ood"], self.gate_params["tau1_alpha"], 1.0)
                * (1.0 / (1.0 + self.gate_params["tau1_beta"] * comp["var_norm"])),
                0.0,
                1.0,
            )
        if mode == "full":
            return np.clip(
                comp["c_comp"]
                * self._ood_factor(comp["d_ood"], self.alpha, self.tau)
                * (1.0 / (1.0 + self.beta * comp["var_norm"])),
                0.0,
                1.0,
            )
        raise ValueError(f"Unknown lambda mode: {mode}")

    def predict(self, df: pd.DataFrame, mode: str = "full") -> tuple[np.ndarray, dict[str, np.ndarray]]:
        comp = self.predict_components(df)
        lam = self.compute_lambda(comp, mode=mode)
        yhat = np.clip(comp["yb"] + lam * comp["re"], 0.0, None)
        comp["lambda"] = lam
        comp["yhat"] = yhat
        return yhat, comp
