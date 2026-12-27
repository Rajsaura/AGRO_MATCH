"""Leak-free fold-wise feature engineering for AgroMatch Phase 3 Yield & AAYC modeling.

ALL statistics (climatology means/stds, lagged historical yield priors, CGWB medians,
imputers, scalers, Ledoit-Wolf OOD covariance) are fitted STRICTLY on the training fold.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler

CAT_COLS = [
    "harmonized_dist_code",
    "canonical_crop_code",
    "canonical_season",
    "season_granularity",
]

RAW_WEATHER_COLS = [
    "rain_total_mm",
    "rain_veg_mm",
    "rain_flower_mm",
    "heavy_rain_days_ge50mm",
    "max_dry_spell_days",
    "tmean_c",
    "tmax_mean_c",
    "tmin_mean_c",
    "gdd_season",
    "heat_days_gt35c",
    "rh_mean_pct",
    "ws2m_mean_ms",
    "solar_mean_mj_m2",
    "gwettop_mean",
    "gwetroot_mean",
    "gwetroot_veg_mean",
    "gwetroot_flower_mean",
]

ANOM_BASE_COLS = [
    "rain_total_mm",
    "rain_veg_mm",
    "rain_flower_mm",
    "max_dry_spell_days",
    "tmax_mean_c",
    "tmin_mean_c",
    "gdd_season",
    "heat_days_gt35c",
    "rh_mean_pct",
    "gwetroot_mean",
    "gwetroot_veg_mean",
    "gwetroot_flower_mean",
]

IRRIG_COLS = [
    "crop_irrig_ratio",
    "canal_share_net",
    "tank_share_net",
    "tubewell_share_net",
    "other_well_share_net",
    "well_total_share_net",
    "other_source_share_net",
    "irrigation_intensity",
    "irrig_is_carried_forward",
]

GW_COLS = [
    "gw_depth_preseason_m",
    "gw_depth_season_m",
    "gw_missing_flag",
]

SHC_COLS_ALL = [
    "shc_n_low_pct", "shc_n_med_pct", "shc_n_high_pct",
    "shc_p_low_pct", "shc_p_med_pct", "shc_p_high_pct",
    "shc_k_low_pct", "shc_k_med_pct", "shc_k_high_pct",
    "shc_oc_low_pct", "shc_oc_med_pct", "shc_oc_high_pct",
    "shc_ph_acid_pct", "shc_ph_neutral_pct", "shc_ph_alk_pct",
    "shc_ec_saline_pct",
    "shc_s_def_pct", "shc_zn_def_pct", "shc_fe_def_pct",
    "shc_cu_def_pct", "shc_b_def_pct", "shc_mn_def_pct",
]

# Drop near-constant SHC cols (std < 0.05 across TN districts)
SHC_NEAR_CONST = {"shc_n_low_pct", "shc_n_med_pct", "shc_n_high_pct", "shc_ec_saline_pct", "shc_cu_def_pct"}
SHC_COLS_INFORMATIVE = [c for c in SHC_COLS_ALL if c not in SHC_NEAR_CONST]

LAG_COLS = [
    "year_idx",
    "hist_mean_y",
    "hist_last_y",
    "hist_slope_y",
    "hist_std_y",
    "hist_n_years",
    "hist_crop_seas_mean_y",
]

# Columns masked during Stress Test A (environmental features only; never IDs/target/lags)
STRESS_ENV_COLS = RAW_WEATHER_COLS + [
    "crop_irrig_ratio", "canal_share_net", "tank_share_net",
    "tubewell_share_net", "other_well_share_net", "well_total_share_net",
    "other_source_share_net", "irrigation_intensity",
    "gw_depth_preseason_m", "gw_depth_season_m",
] + SHC_COLS_ALL


def _fit_slope(years: np.ndarray, ys: np.ndarray) -> float:
    if len(years) < 2 or np.std(years) == 0:
        return 0.0
    xc = years - years.mean()
    denom = float(np.sum(xc * xc))
    if denom <= 0:
        return 0.0
    return float(np.sum(xc * (ys - ys.mean())) / denom)


@dataclass
class FoldFeatureState:
    """All parameters learned strictly from one training fold."""

    base_year: int
    clim_dcs: dict = field(default_factory=dict)
    clim_cs: dict = field(default_factory=dict)
    clim_c: dict = field(default_factory=dict)
    clim_global_std: dict = field(default_factory=dict)
    gw_dist_med: dict = field(default_factory=dict)
    gw_global_med: float = 0.0
    hist_dcs_series: dict = field(default_factory=dict)   # (dist,crop,seas) -> sorted (yr, y)
    hist_dc_series: dict = field(default_factory=dict)    # (dist,crop) -> sorted (yr, y)
    hist_cs_series: dict = field(default_factory=dict)    # (crop,seas) -> sorted (yr, y)
    hist_c_series: dict = field(default_factory=dict)     # crop -> sorted (yr, y)
    crop_mean_y: dict = field(default_factory=dict)
    crop_std_y: dict = field(default_factory=dict)
    ood_scaler: StandardScaler | None = None
    ood_cov: LedoitWolf | None = None
    ood_medians: np.ndarray | None = None
    ood_cols: list[str] = field(default_factory=list)
    ood_scale_p: float = 1.0
    anom_cols: list[str] = field(default_factory=list)

    def fit(self, train_df: pd.DataFrame) -> "FoldFeatureState":
        df = train_df.copy()
        self.base_year = int(df["start_year"].min())

        # Crop target scale stats (used for crop-balanced loss weighting & residual variance normalization)
        for cc, g in df.groupby("canonical_crop_code"):
            self.crop_mean_y[str(cc)] = float(g["yield_t_ha"].mean())
            self.crop_std_y[str(cc)] = float(max(g["yield_t_ha"].std(ddof=1), 1e-4))

        # Climatology for weather anomalies (train fold ONLY)
        for col in ANOM_BASE_COLS:
            gstd = float(df[col].std(ddof=1)) if df[col].notna().sum() > 1 else 1.0
            self.clim_global_std[col] = max(gstd, 1e-4)

        for key, g in df.groupby(["harmonized_dist_code", "canonical_crop_code", "canonical_season"]):
            k = tuple(str(x) for x in key)
            self.clim_dcs[k] = {
                c: (float(g[c].mean()), float(g[c].std(ddof=1)) if g[c].notna().sum() > 1 else np.nan, int(g[c].notna().sum()))
                for c in ANOM_BASE_COLS
            }
        for key, g in df.groupby(["canonical_crop_code", "canonical_season"]):
            k = tuple(str(x) for x in key)
            self.clim_cs[k] = {
                c: (float(g[c].mean()), float(g[c].std(ddof=1)) if g[c].notna().sum() > 1 else np.nan, int(g[c].notna().sum()))
                for c in ANOM_BASE_COLS
            }
        for cc, g in df.groupby("canonical_crop_code"):
            self.clim_c[str(cc)] = {
                c: (float(g[c].mean()), float(g[c].std(ddof=1)) if g[c].notna().sum() > 1 else np.nan, int(g[c].notna().sum()))
                for c in ANOM_BASE_COLS
            }

        # Groundwater station/district baseline (train fold ONLY)
        self.gw_global_med = float(df["gw_depth_season_m"].median()) if df["gw_depth_season_m"].notna().any() else 0.0
        for dc, g in df.groupby("harmonized_dist_code"):
            if g["gw_depth_season_m"].notna().any():
                self.gw_dist_med[str(dc)] = float(g["gw_depth_season_m"].median())

        # Historical yield series strictly from train_df (for year < t lookup)
        for key, g in df.groupby(["harmonized_dist_code", "canonical_crop_code", "canonical_season"]):
            k = tuple(str(x) for x in key)
            gs = g.groupby("start_year")["yield_t_ha"].mean().sort_index()
            self.hist_dcs_series[k] = (gs.index.to_numpy(dtype=float), gs.to_numpy(dtype=float))
        for key, g in df.groupby(["harmonized_dist_code", "canonical_crop_code"]):
            k = tuple(str(x) for x in key)
            gs = g.groupby("start_year")["yield_t_ha"].mean().sort_index()
            self.hist_dc_series[k] = (gs.index.to_numpy(dtype=float), gs.to_numpy(dtype=float))
        for key, g in df.groupby(["canonical_crop_code", "canonical_season"]):
            k = tuple(str(x) for x in key)
            gs = g.groupby("start_year")["yield_t_ha"].mean().sort_index()
            self.hist_cs_series[k] = (gs.index.to_numpy(dtype=float), gs.to_numpy(dtype=float))
        for cc, g in df.groupby("canonical_crop_code"):
            gs = g.groupby("start_year")["yield_t_ha"].mean().sort_index()
            self.hist_c_series[str(cc)] = (gs.index.to_numpy(dtype=float), gs.to_numpy(dtype=float))

        # Fit OOD covariance (Ledoit-Wolf shrinkage Mahalanobis on crop-season weather anomalies)
        tr_t = self._transform_core(df, is_train=True)
        self.anom_cols = [f"{c}_z" for c in ANOM_BASE_COLS]
        self.ood_cols = list(self.anom_cols)
        X_ood = tr_t[self.ood_cols].to_numpy(dtype=float)
        self.ood_medians = np.nanmedian(X_ood, axis=0)
        self.ood_medians = np.where(np.isnan(self.ood_medians), 0.0, self.ood_medians)
        X_imp = np.where(np.isnan(X_ood), self.ood_medians, X_ood)
        self.ood_scaler = StandardScaler().fit(X_imp)
        X_std = self.ood_scaler.transform(X_imp)
        self.ood_cov = LedoitWolf().fit(X_std)
        self.ood_scale_p = float(np.sqrt(len(self.ood_cols)))
        return self

    def _lookup_clim(self, dc: str, cc: str, ss: str, col: str) -> tuple[float, float]:
        floor_std = 0.10 * self.clim_global_std[col]
        d_entry = self.clim_dcs.get((dc, cc, ss), {}).get(col)
        if d_entry is not None and d_entry[2] >= 3 and np.isfinite(d_entry[1]):
            return d_entry[0], max(d_entry[1], floor_std)
        cs_entry = self.clim_cs.get((cc, ss), {}).get(col)
        if cs_entry is not None and cs_entry[2] >= 3 and np.isfinite(cs_entry[1]):
            return cs_entry[0], max(cs_entry[1], floor_std)
        c_entry = self.clim_c.get(cc, {}).get(col)
        if c_entry is not None and c_entry[2] >= 2 and np.isfinite(c_entry[1]):
            return c_entry[0], max(c_entry[1], floor_std)
        return 0.0, self.clim_global_std[col]

    def _transform_core(self, df: pd.DataFrame, is_train: bool = False) -> pd.DataFrame:
        out = df.copy()
        for c in ("irrig_is_carried_forward", "gw_missing_flag"):
            if c in out.columns:
                out[c] = out[c].astype(float)

        # Weather z-score anomalies strictly from training fold climatology
        dcs = out["harmonized_dist_code"].astype(str).to_numpy()
        ccs = out["canonical_crop_code"].astype(str).to_numpy()
        sss = out["canonical_season"].astype(str).to_numpy()

        for col in ANOM_BASE_COLS:
            vals = out[col].to_numpy(dtype=float)
            z = np.full(len(out), np.nan, dtype=float)
            for i in range(len(out)):
                if np.isnan(vals[i]):
                    continue
                mu, sd = self._lookup_clim(dcs[i], ccs[i], sss[i], col)
                z[i] = np.clip((vals[i] - mu) / sd, -6.0, 6.0)
            out[f"{col}_z"] = z

        # In-fold CGWB depth anomaly (preserves NaN where CGWB is missing)
        gw_vals = out["gw_depth_season_m"].to_numpy(dtype=float)
        gw_anom = np.full(len(out), np.nan, dtype=float)
        for i in range(len(out)):
            if not np.isnan(gw_vals[i]):
                ref = self.gw_dist_med.get(dcs[i], self.gw_global_med)
                gw_anom[i] = gw_vals[i] - ref
        out["gw_depth_season_anom_m"] = gw_anom

        # Strictly lagged historical yield features (year < row.start_year using ONLY train_df history)
        yrs = out["start_year"].to_numpy(dtype=float)
        out["year_idx"] = yrs - float(self.base_year)

        h_mean = np.full(len(out), np.nan, dtype=float)
        h_last = np.full(len(out), np.nan, dtype=float)
        h_slope = np.full(len(out), np.nan, dtype=float)
        h_std = np.full(len(out), np.nan, dtype=float)
        h_n = np.zeros(len(out), dtype=float)
        h_cs_mean = np.full(len(out), np.nan, dtype=float)

        for i in range(len(out)):
            y_cur = yrs[i]
            dc, cc, ss = dcs[i], ccs[i], sss[i]

            # Crop-season regional prior (strictly year < y_cur inside train_df)
            cs_ser = self.hist_cs_series.get((cc, ss))
            if cs_ser is not None:
                m = cs_ser[0] < y_cur
                if m.any():
                    h_cs_mean[i] = float(cs_ser[1][m].mean())
            if np.isnan(h_cs_mean[i]):
                c_ser = self.hist_c_series.get(cc)
                if c_ser is not None:
                    m = c_ser[0] < y_cur
                    h_cs_mean[i] = float(c_ser[1][m].mean()) if m.any() else float(c_ser[1].mean())

            # District-crop-season history (fallback to district-crop when season_granularity splits!)
            ser = self.hist_dcs_series.get((dc, cc, ss))
            if ser is not None:
                m = ser[0] < y_cur
                hy, hv = ser[0][m], ser[1][m]
            else:
                hy, hv = np.array([]), np.array([])

            if len(hv) == 0:
                ser_dc = self.hist_dc_series.get((dc, cc))
                if ser_dc is not None:
                    m = ser_dc[0] < y_cur
                    hy, hv = ser_dc[0][m], ser_dc[1][m]

            if len(hv) > 0:
                h_mean[i] = float(hv.mean())
                h_last[i] = float(hv[-1])
                h_n[i] = float(len(hv))
                h_std[i] = float(hv.std(ddof=1)) if len(hv) > 1 else 0.0
                h_slope[i] = _fit_slope(hy, hv)
            else:
                # No prior district history (e.g., 2009 or unseen spatial-CV district) -> fallback to crop-season prior
                h_mean[i] = h_cs_mean[i]
                h_last[i] = h_cs_mean[i]
                h_slope[i] = 0.0
                h_std[i] = np.nan
                h_n[i] = 0.0

        out["hist_mean_y"] = h_mean
        out["hist_last_y"] = h_last
        out["hist_slope_y"] = h_slope
        out["hist_std_y"] = h_std
        out["hist_n_years"] = h_n
        out["hist_crop_seas_mean_y"] = h_cs_mean
        return out

    def transform(self, df: pd.DataFrame, env_completeness_cols: list[str] | None = None) -> pd.DataFrame:
        out = self._transform_core(df, is_train=False)

        # Compute OOD Mahalanobis distance (dimension-normalized: ~1.0 for average in-dist row)
        X_ood = out[self.ood_cols].to_numpy(dtype=float)
        X_imp = np.where(np.isnan(X_ood), self.ood_medians, X_ood)
        X_std = self.ood_scaler.transform(X_imp)
        maha_sq = self.ood_cov.mahalanobis(X_std)
        out["d_ood"] = np.sqrt(np.maximum(maha_sq, 0.0)) / self.ood_scale_p

        # Recompute completeness dynamically (crucial for Stress Test A missing-feature masking!)
        comp_cols = env_completeness_cols if env_completeness_cols is not None else (
            RAW_WEATHER_COLS + [
                "crop_irrig_ratio", "canal_share_net", "tank_share_net",
                "tubewell_share_net", "other_well_share_net", "well_total_share_net",
                "other_source_share_net", "irrigation_intensity",
                "gw_depth_preseason_m", "gw_depth_season_m",
            ] + SHC_COLS_INFORMATIVE
        )
        out["c_completeness"] = out[comp_cols].notna().mean(axis=1)
        return out

    def crop_sample_weights(self, df: pd.DataFrame) -> np.ndarray:
        """Inverse crop-mean-squared weights so Cotton (0.4 t/ha) & Sugarcane (99 t/ha) get balanced gradient."""
        raw = np.array([1.0 / (max(self.crop_mean_y.get(str(c), 1.0), 0.1) ** 2) for c in df["canonical_crop_code"]])
        return raw / raw.mean()
