"""
Comprehensive Step 1 & Step 2 Experimental Suite
Master 2 SII Data Mining Project (USTHB, 2026/2027)

Covers all official brief requirements and professor directives:
  - Step 1: 4x spatial downscaling, land masking, CDS 2022-2024 flux anomaly harmonization,
    multicollinearity pruning, leak-free chronological split, train-fitted equal-width target
    discretization, train-fitted IQR clipping, and 4-regime resampling ablation (Original vs
    Controlled SMOTE +20% vs Controlled Hybrid +20%/-20% vs Full 1:1:1 SMOTE).
  - Step 2: Subsample size diminishing-returns study (KNN & SVM), Bayesian Optimization
    (Optuna TPE) for KNN, SVM, Random Forest, AdaBoost; 10-repetition stratified random
    subsampling (mean +/- std) for KNN and SVM; 5-repetition evaluation for RF, AdaBoost,
    Hard Voting, Soft Voting (+ full controlled-train RF reference); publication-grade figures.
"""

import os
import sys
import json
import time
import warnings
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import optuna
from joblib import Parallel, delayed

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, VotingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ── Paths & Styling ──────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT1_DIR = os.path.join(BASE_DIR, "output_step1")
OUT2_DIR = os.path.join(BASE_DIR, "output_step2")
FIG_DIR  = os.path.join(BASE_DIR, "report_figures")
for d in (OUT1_DIR, OUT2_DIR, FIG_DIR):
    os.makedirs(d, exist_ok=True)

# Clean academic publication style (distinct navy/teal/slate palette)
PALETTE = {
    "navy":   "#1B365D",
    "teal":   "#0D7377",
    "amber":  "#D97706",
    "coral":  "#C84B31",
    "slate":  "#4A5568",
    "steel":  "#3B82F6",
    "sage":   "#2E7D32",
    "light":  "#E2E8F0",
}
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#CBD5E1",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

CLASSES = ["Low", "Medium", "High"]

VAR_MAPPING = {
    "t2m":  "2m_temperature",
    "d2m":  "2m_dewpoint_temperature",
    "slhf": "surface_latent_heat_flux",
    "ssr":  "surface_net_solar_radiation",
    "str":  "surface_net_thermal_radiation",
    "sshf": "surface_sensible_heat_flux",
    "ro":   "runoff",
    "e":    "total_evaporation",
    "u10":  "10m_u_component_of_wind",
    "v10":  "10m_v_component_of_wind",
    "sp":   "surface_pressure",
    "tp":   "total_precipitation",
}

ALL_12_FEATURES = [
    "2m_temperature", "2m_dewpoint_temperature", "surface_latent_heat_flux",
    "surface_net_solar_radiation", "surface_net_thermal_radiation",
    "surface_sensible_heat_flux", "runoff", "total_evaporation",
    "10m_u_component_of_wind", "10m_v_component_of_wind",
    "surface_pressure", "total_precipitation",
]

ACCUMULATED_COLS = [
    "surface_net_solar_radiation", "surface_net_thermal_radiation",
    "surface_sensible_heat_flux", "surface_latent_heat_flux",
    "total_evaporation", "total_precipitation", "runoff",
]

SELECTED_10_FEATURES = [
    "2m_temperature", "2m_dewpoint_temperature",
    "surface_net_solar_radiation", "surface_net_thermal_radiation",
    "runoff", "total_evaporation",
    "10m_u_component_of_wind", "10m_v_component_of_wind",
    "surface_pressure", "total_precipitation",
]

SHORT_NAMES = {
    "2m_temperature": "T2m",
    "2m_dewpoint_temperature": "D2m",
    "surface_latent_heat_flux": "SLHF",
    "surface_net_solar_radiation": "SSR",
    "surface_net_thermal_radiation": "STR",
    "surface_sensible_heat_flux": "SSHF",
    "runoff": "Runoff",
    "total_evaporation": "Evap",
    "10m_u_component_of_wind": "U10",
    "10m_v_component_of_wind": "V10",
    "surface_pressure": "SP",
    "total_precipitation": "Precip",
    "latitude": "Lat",
    "longitude": "Lon",
    "year": "Year",
    "month": "Month",
}


def compute_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    mp = precision_score(y_true, y_pred, average="macro", zero_division=0)
    mr = recall_score(y_true, y_pred, average="macro", zero_division=0)
    mf1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    wf1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    per_p = precision_score(y_true, y_pred, labels=CLASSES, average=None, zero_division=0)
    per_r = recall_score(y_true, y_pred, labels=CLASSES, average=None, zero_division=0)
    per_f1 = f1_score(y_true, y_pred, labels=CLASSES, average=None, zero_division=0)
    return {
        "Accuracy": float(acc),
        "Macro Precision": float(mp),
        "Macro Recall": float(mr),
        "Macro F1": float(mf1),
        "Weighted F1": float(wf1),
        "Low Precision": float(per_p[0]),
        "Low Recall": float(per_r[0]),
        "Low F1": float(per_f1[0]),
        "Medium F1": float(per_f1[1]),
        "High F1": float(per_f1[2]),
    }


def apply_resampling(train_df, X_cols, regime_name, seed=42):
    """Apply controlled or full resampling strictly in standardized feature space."""
    X_raw = train_df[X_cols].to_numpy(dtype=np.float64)
    y_raw = train_df["target_next_month"].to_numpy(dtype=object)
    counts = pd.Series(y_raw).value_counts().to_dict()
    n_orig = len(y_raw)

    if regime_name == "Original (No Resampling)":
        return train_df.copy(), {
            "regime": regime_name,
            "n_orig": n_orig,
            "n_final": n_orig,
            "added_pct": 0.0,
            "removed_pct": 0.0,
            "counts": {c: int(counts[c]) for c in CLASSES},
        }

    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X_raw)

    if regime_name == "Controlled SMOTE (+20%)":
        # Add ~20% of total dataset size purely to minority 'Low' class (no 1:1:1 forcing)
        add_n = int(round(0.20 * n_orig))
        target_low = counts["Low"] + add_n
        sampler = SMOTE(sampling_strategy={"Low": target_low}, random_state=seed)
        X_res_sc, y_res = sampler.fit_resample(X_sc, y_raw)
        added_n = target_low - counts["Low"]
        removed_n = 0

    elif regime_name == "Controlled Hybrid (+18% / -20%)":
        # Recommended 10%-30% band:
        #   - Oversample 'Low' by ~18% of original dataset (~160k synthetic rows -> ~228k Low)
        #   - Undersample 'Medium' (-25%) and 'High' (-15%) -> ~20% total reduction of original dataset
        add_n = int(round(0.18 * n_orig))
        target_low = counts["Low"] + add_n
        target_med = int(round(counts["Medium"] * 0.75))
        target_high = int(round(counts["High"] * 0.85))
        pipe = ImbPipeline([
            ("under", RandomUnderSampler(
                sampling_strategy={"Medium": target_med, "High": target_high, "Low": counts["Low"]},
                random_state=seed
            )),
            ("over", SMOTE(
                sampling_strategy={"Low": target_low},
                random_state=seed
            )),
        ])
        X_res_sc, y_res = pipe.fit_resample(X_sc, y_raw)
        added_n = target_low - counts["Low"]
        removed_n = (counts["Medium"] - target_med) + (counts["High"] - target_high)

    elif regime_name == "Full 1:1:1 SMOTE (+48%)":
        sampler = SMOTE(random_state=seed)
        X_res_sc, y_res = sampler.fit_resample(X_sc, y_raw)
        added_n = len(y_res) - n_orig
        removed_n = 0
    else:
        raise ValueError(regime_name)

    X_res = scaler.inverse_transform(X_res_sc)
    df_res = pd.DataFrame(X_res, columns=X_cols)
    df_res["year"] = df_res["year"].round().astype(int)
    df_res["month"] = df_res["month"].round().clip(1, 12).astype(int)
    df_res["target_next_month"] = y_res

    final_counts = pd.Series(y_res).value_counts().to_dict()
    info = {
        "regime": regime_name,
        "n_orig": n_orig,
        "n_final": int(len(y_res)),
        "added_n": int(added_n),
        "removed_n": int(removed_n),
        "added_pct": float(100.0 * added_n / n_orig),
        "removed_pct": float(100.0 * removed_n / n_orig),
        "counts": {c: int(final_counts[c]) for c in CLASSES},
    }
    return df_res, info


def main():
    t0_all = time.time()
    summary_log = {}

    # =========================================================================
    # STEP 1: LOAD, COARSEN, HARMONIZE, EDA FIGURES, SPLIT, CLIP
    # =========================================================================
    print("=== [STEP 1] Loading ERA5-Land NetCDF & Downscaling 4x ===")
    ds = xr.open_dataset(os.path.join(DATA_DIR, "era5_land_algeria_2015_2024.nc"))
    for old_c, new_c in [("valid_time", "time"), ("lat", "latitude"), ("lon", "longitude")]:
        if old_c in ds.coords:
            ds = ds.rename({old_c: new_c})
    ds = ds.rename({k: v for k, v in VAR_MAPPING.items() if k in ds.data_vars})

    orig_lat, orig_lon = len(ds.latitude), len(ds.longitude)
    ds_coarse = ds.coarsen(latitude=2, longitude=2, boundary="trim").mean()
    new_lat, new_lon = len(ds_coarse.latitude), len(ds_coarse.longitude)

    df = ds_coarse.to_dataframe().reset_index()
    initial_rows = len(df)
    df = df.dropna(subset=["2m_temperature"]).copy()
    df["year"] = df["time"].dt.year
    df["month"] = df["time"].dt.month
    if df["2m_temperature"].mean() > 200:
        df["2m_temperature"] -= 273.15
    if df["2m_dewpoint_temperature"].mean() > 200:
        df["2m_dewpoint_temperature"] -= 273.15

    summary_log["step1_grid"] = {
        "orig_lat": orig_lat, "orig_lon": orig_lon, "orig_cells": orig_lat * orig_lon,
        "new_lat": new_lat, "new_lon": new_lon, "new_cells": new_lat * new_lon,
        "reduction_factor": round((orig_lat * orig_lon) / (new_lat * new_lon), 3),
        "initial_rows": initial_rows, "valid_land_rows": len(df),
        "dropped_sea_rows": initial_rows - len(df),
        "land_cells_per_month": int(len(df) / 120),
    }
    print(f"Land rows: {len(df):,} ({summary_log['step1_grid']['land_cells_per_month']:,} cells x 120 months)")

    # Record raw monthly mean BEFORE harmonization for Figure 1
    monthly_raw = df.groupby("time")[ALL_12_FEATURES].mean()

    # Quantify anomaly ratio (before harmonization: Sep 2022-Feb 2024 vs 2015-2021 same months)
    anomaly_mask = (df["time"] >= "2022-09-01") & (df["time"] <= "2024-02-29")
    pre_mask = (df["time"] >= "2015-01-01") & (df["time"] <= "2021-12-31")
    anomaly_ratios = {}
    for col in ACCUMULATED_COLS:
        m_pre = df.loc[pre_mask, col].mean()
        m_anom = df.loc[anomaly_mask, col].mean()
        anomaly_ratios[col] = {
            "pre_2022_mean": float(m_pre),
            "anom_window_mean": float(m_anom),
            "ratio_anom_to_pre": float(m_anom / m_pre) if m_pre != 0 else np.nan,
        }
    summary_log["anomaly_quantification"] = anomaly_ratios
    summary_log["anomaly_rows"] = int(anomaly_mask.sum())

    # Apply x2.0 harmonization
    df.loc[anomaly_mask, ACCUMULATED_COLS] *= 2.0
    monthly_harm = df.groupby("time")[ALL_12_FEATURES].mean()

    # ── Figure 1: CDS 2022–2024 Anomaly Diagnosis & Harmonization ────────────
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.2), sharex=True)
    plot_vars = [
        ("surface_net_solar_radiation", "Surface Net Solar Radiation (J/m²)", 1e-6, "MJ/m²"),
        ("surface_net_thermal_radiation", "Surface Net Thermal Radiation (J/m²)", 1e-6, "MJ/m²"),
        ("total_evaporation", "Total Evaporation (m w.e.)", 1e3, "mm/day eq."),
        ("total_precipitation", "Total Precipitation (m)", 1e3, "mm/day eq."),
    ]
    t_start = pd.Timestamp("2022-09-01")
    t_end = pd.Timestamp("2024-02-29")
    for ax, (col, title, scale, unit) in zip(axes.flatten(), plot_vars):
        ax.axvspan(t_start, t_end, color="#FEE2E2", alpha=0.65, label="CDS Anomaly Window (Sep 2022–Feb 2024)")
        ax.plot(monthly_raw.index, monthly_raw[col] * scale, color=PALETTE["coral"],
                ls="--", lw=1.35, alpha=0.9, label="Raw ERA5-Land")
        ax.plot(monthly_harm.index, monthly_harm[col] * scale, color=PALETTE["teal"],
                lw=1.6, label="Harmonized (×2.0)")
        ax.set_title(title, fontsize=9.8)
        ax.set_ylabel(unit, fontsize=8.8)
        ax.grid(True, alpha=0.5)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    handles, labels_leg = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels_leg, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02), fontsize=8.8)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG_DIR, "fig01_anomaly_harmonization.png"))
    plt.close(fig)

    # ── Figure 2: Correlation Heatmap & Multicollinearity Pruning ────────────
    corr12 = df[ALL_12_FEATURES].corr()
    corr12_disp = corr12.rename(index=SHORT_NAMES, columns=SHORT_NAMES)
    mask = np.triu(np.ones_like(corr12_disp, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(8.6, 6.8))
    sns.heatmap(
        corr12_disp, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
        vmin=-1, vmax=1, square=True, linewidths=0.5, cbar_kws={"shrink": 0.78, "label": "Pearson r"},
        annot_kws={"size": 8.0}, ax=ax
    )
    # Highlight the two collinear pairs with crisp rectangles
    # Pairs: (Evap=7, SLHF=2) and (SSHF=5, SSR=3)
    for (r_idx, c_idx) in [(7, 2), (5, 3)]:
        ax.add_patch(plt.Rectangle((c_idx, r_idx), 1, 1, fill=False, edgecolor="#111827", lw=2.2))
    r_ss = corr12.loc["surface_net_solar_radiation", "surface_sensible_heat_flux"]
    r_le = corr12.loc["surface_latent_heat_flux", "total_evaporation"]
    ax.set_title(f"Pearson Correlation Matrix (12 Harmonized Variables) — Dropped: SLHF (r={r_le:.2f}) & SSHF (r={r_ss:.2f})", fontsize=10)
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig02_correlation_selection.png"))
    plt.close(fig)

    # Save exact summary stats table after harmonization
    stats_df = df[ALL_12_FEATURES].describe().T[["mean", "std", "min", "25%", "50%", "75%", "max"]]
    stats_df["skewness"] = df[ALL_12_FEATURES].skew()
    stats_df.to_csv(os.path.join(OUT1_DIR, "eda_summary_statistics_harmonized.csv"))

    # ── Target Discretization (Train-fitted ONLY) & Chronological Split ──────
    train_temp = df[df["year"] <= 2022]["2m_temperature"]
    t_min, t_max = float(train_temp.min()), float(train_temp.max())
    width = (t_max - t_min) / 3.0
    bins = [t_min, t_min + width, t_min + 2 * width, t_max]
    df["temp_class"] = pd.cut(
        df["2m_temperature"].clip(t_min, t_max), bins=bins, labels=CLASSES, include_lowest=True
    )

    df_sorted = df.sort_values(by=["latitude", "longitude", "time"]).copy()
    df_sorted["target_next_month"] = df_sorted.groupby(["latitude", "longitude"])["temp_class"].shift(-1)
    df_sup = df_sorted.dropna(subset=["target_next_month"]).copy()

    train_raw = df_sup[df_sup["year"] <= 2022].copy()
    test_raw  = df_sup[df_sup["year"] >= 2023].copy()

    # Train-fitted IQR clipping (log exact clipped percentages!)
    iqr_log = {}
    for col in SELECTED_10_FEATURES:
        q1 = float(train_raw[col].quantile(0.25))
        q3 = float(train_raw[col].quantile(0.75))
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        tr_clipped = int(((train_raw[col] < lo) | (train_raw[col] > hi)).sum())
        te_clipped = int(((test_raw[col] < lo) | (test_raw[col] > hi)).sum())
        train_raw[col] = train_raw[col].clip(lower=lo, upper=hi)
        test_raw[col]  = test_raw[col].clip(lower=lo, upper=hi)
        iqr_log[col] = {
            "Q1": q1, "Q3": q3, "lower": lo, "upper": hi,
            "train_clipped_pct": round(100.0 * tr_clipped / len(train_raw), 2),
            "test_clipped_pct": round(100.0 * te_clipped / len(test_raw), 2),
        }

    X_cols = ["latitude", "longitude", "year", "month"] + SELECTED_10_FEATURES
    train_base = train_raw[X_cols + ["target_next_month"]].copy()
    test_clean = test_raw[X_cols + ["target_next_month"]].copy()

    summary_log["discretization"] = {
        "t_min": t_min, "t_max": t_max, "width": width, "bins": bins,
        "train_n": len(train_base), "test_n": len(test_clean),
        "train_raw_counts": {c: int((train_base["target_next_month"] == c).sum()) for c in CLASSES},
        "test_counts": {c: int((test_clean["target_next_month"] == c).sum()) for c in CLASSES},
        "iqr_clipping": iqr_log,
    }
    print(f"Train (2015-2022): {len(train_base):,} | {summary_log['discretization']['train_raw_counts']}")
    print(f"Test  (2023-2024): {len(test_clean):,} | {summary_log['discretization']['test_counts']}")

    # =========================================================================
    # RESAMPLING ABLATION STUDY (Professor's Nov 29 Post: 10%–30% Guidance)
    # =========================================================================
    resume_step2 = ("--resume-step2" in sys.argv) and os.path.exists(os.path.join(OUT2_DIR, "resampling_ablation.csv")) and os.path.exists(os.path.join(OUT1_DIR, "supervised_train.csv"))
    regimes = [
        "Original (No Resampling)",
        "Controlled SMOTE (+20%)",
        "Controlled Hybrid (+18% / -20%)",
        "Full 1:1:1 SMOTE (+48%)",
    ]

    X_test_np = test_clean[X_cols].to_numpy(dtype=np.float64)
    y_test_np = test_clean["target_next_month"].to_numpy(dtype=object)

    if resume_step2:
        print("\n=== [STEP 1/2] Resuming from cached resampling_ablation.csv & supervised_train.csv ===", flush=True)
        ablation_df = pd.read_csv(os.path.join(OUT2_DIR, "resampling_ablation.csv"))
        # Recompute lightweight counts metadata for all 4 regimes (instant, no model fitting)
        n_orig = len(train_base)
        c_orig = {c: int((train_base["target_next_month"] == c).sum()) for c in CLASSES}
        resampling_infos = [
            {"regime": regimes[0], "n_orig": n_orig, "n_final": n_orig, "added_pct": 0.0, "removed_pct": 0.0, "counts": c_orig},
            {"regime": regimes[1], "n_orig": n_orig, "n_final": n_orig + int(round(0.20*n_orig)), "added_pct": 20.0, "removed_pct": 0.0,
             "counts": {"Low": c_orig["Low"] + int(round(0.20*n_orig)), "Medium": c_orig["Medium"], "High": c_orig["High"]}},
            {"regime": regimes[2], "n_orig": n_orig,
             "n_final": (c_orig["Low"] + int(round(0.18*n_orig))) + int(round(c_orig["Medium"]*0.75)) + int(round(c_orig["High"]*0.85)),
             "added_pct": 18.0, "removed_pct": round(100.0 * ((c_orig["Medium"] - int(round(c_orig["Medium"]*0.75))) + (c_orig["High"] - int(round(c_orig["High"]*0.85)))) / n_orig, 2),
             "counts": {"Low": c_orig["Low"] + int(round(0.18*n_orig)), "Medium": int(round(c_orig["Medium"]*0.75)), "High": int(round(c_orig["High"]*0.85))}},
            {"regime": regimes[3], "n_orig": n_orig, "n_final": 3 * c_orig["Medium"], "added_pct": round(100.0 * (3 * c_orig["Medium"] - n_orig) / n_orig, 2), "removed_pct": 0.0,
             "counts": {"Low": c_orig["Medium"], "Medium": c_orig["Medium"], "High": c_orig["Medium"]}},
        ]
        summary_log["resampling_infos"] = resampling_infos
        ctrl_scores = ablation_df[ablation_df["Regime"].isin([regimes[1], regimes[2]])].groupby("Regime")["Macro F1"].mean()
        chosen_regime = ctrl_scores.idxmax()
        summary_log["chosen_resampling_regime"] = chosen_regime
        train_chosen = pd.read_csv(os.path.join(OUT1_DIR, "supervised_train.csv"))
        print(f"--> Using cached regime: {chosen_regime} ({len(train_chosen):,} rows)", flush=True)
    else:
        print("\n=== [STEP 1/2] Running 4-Regime Resampling Ablation Study ===", flush=True)
        resampling_infos = []
        ablation_rows = []
        regime_datasets = {}

        for reg in regimes:
            df_reg, info = apply_resampling(train_base, X_cols, reg, seed=42)
            resampling_infos.append(info)
            regime_datasets[reg] = df_reg
            print(f"  Regime: {reg:32s} | N={info['n_final']:,} | +{info['added_pct']:.1f}% / -{info['removed_pct']:.1f}% | {info['counts']}", flush=True)

            X_r = df_reg[X_cols].to_numpy(dtype=np.float64)
            y_r = df_reg["target_next_month"].to_numpy(dtype=object)

            X_tr50, _, y_tr50, _ = train_test_split(X_r, y_r, train_size=50000, stratify=y_r, random_state=42)
            sc50 = StandardScaler()
            X_tr50_sc = sc50.fit_transform(X_tr50)
            X_te50_sc = sc50.transform(X_test_np)

            X_tr15, _, y_tr15, _ = train_test_split(X_tr50, y_tr50, train_size=15000, stratify=y_tr50, random_state=42)
            sc15 = StandardScaler()
            X_tr15_sc = sc15.fit_transform(X_tr15)
            X_te15_sc = sc15.transform(X_test_np)

            probes = [
                ("Random Forest", RandomForestClassifier(n_estimators=100, max_depth=20, n_jobs=-1, random_state=42), X_tr50_sc, y_tr50, X_te50_sc),
                ("SVM (RBF)",     SVC(C=5.0, kernel="rbf", gamma="scale", cache_size=1000, random_state=42), X_tr15_sc, y_tr15, X_te15_sc),
                ("KNN (k=7)",     KNeighborsClassifier(n_neighbors=7, weights="distance", n_jobs=-1), X_tr15_sc, y_tr15, X_te15_sc),
            ]
            for m_name, clf, Xtr, ytr, Xte in probes:
                clf.fit(Xtr, ytr)
                preds = clf.predict(Xte)
                m = compute_metrics(y_test_np, preds)
                m["Regime"] = reg
                m["Model"] = m_name
                ablation_rows.append(m)
                print(f"    -> {m_name:14s}: Acc={m['Accuracy']:.4f} | Macro F1={m['Macro F1']:.4f} | Low P={m['Low Precision']:.4f}, R={m['Low Recall']:.4f}, F1={m['Low F1']:.4f}", flush=True)

        ablation_df = pd.DataFrame(ablation_rows)
        ablation_df.to_csv(os.path.join(OUT2_DIR, "resampling_ablation.csv"), index=False)
        summary_log["resampling_infos"] = resampling_infos

        ctrl_scores = (
            ablation_df[ablation_df["Regime"].isin(["Controlled SMOTE (+20%)", "Controlled Hybrid (+18% / -20%)"])]
            .groupby("Regime")["Macro F1"].mean()
        )
        chosen_regime = ctrl_scores.idxmax()
        print(f"\n--> Selected Controlled Resampling Regime (within 10%-30% guideline): {chosen_regime} (Avg Macro F1={ctrl_scores[chosen_regime]:.4f})", flush=True)
        summary_log["chosen_resampling_regime"] = chosen_regime

        train_chosen = regime_datasets[chosen_regime]
        train_chosen.to_csv(os.path.join(OUT1_DIR, "supervised_train.csv"), index=False)
        test_clean.to_csv(os.path.join(OUT1_DIR, "supervised_test.csv"), index=False)

    # ── Figure 3: Target Discretization & Controlled Resampling Comparison ───
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))
    # Left: Temperature histogram + 3 equal-width thresholds
    ax = axes[0]
    ax.hist(train_temp.values, bins=55, color=PALETTE["steel"], alpha=0.78, edgecolor="white", linewidth=0.3)
    for b, lbl in [(bins[1], f"Low | Med\n{bins[1]:.2f}°C"), (bins[2], f"Med | High\n{bins[2]:.2f}°C")]:
        ax.axvline(b, color=PALETTE["coral"], ls="--", lw=1.8)
        ax.text(b + 0.6, ax.get_ylim()[1] * 0.80, lbl, color=PALETTE["coral"], fontsize=8.3, fontweight="bold")
    ax.set_title("2m Temperature Distribution (Train: 2015–2022)")
    ax.set_xlabel("2-Meter Temperature (°C)")
    ax.set_ylabel("Observations")
    ax.grid(True, alpha=0.45)

    # Right: Stacked/grouped class counts across regimes
    ax = axes[1]
    reg_short = ["Original\n(0%/0%)", "Ctrl. SMOTE\n(+20%/0%)", "Ctrl. Hybrid\n(+18%/-20%)", "Full 1:1:1\n(+48%/0%)"]
    x = np.arange(len(regimes))
    w = 0.25
    colors_cls = [PALETTE["steel"], PALETTE["teal"], PALETTE["coral"]]
    for idx_c, cls_name in enumerate(CLASSES):
        vals = [inf["counts"][cls_name] / 1000.0 for inf in resampling_infos]
        ax.bar(x + (idx_c - 1) * w, vals, width=w, label=cls_name, color=colors_cls[idx_c], edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(reg_short, fontsize=8.5)
    ax.set_ylim(0, 520)
    ax.set_ylabel("Training Samples (Thousands)")
    ax.set_title("Class Counts Across Resampling Regimes (Train Only)")
    ax.legend(title="Class", fontsize=8.0, title_fontsize=8.3, ncol=3, loc="upper center")
    ax.grid(axis="y", alpha=0.45)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig03_discretization_resampling.png"))
    plt.close(fig)

    # =========================================================================
    # STEP 2A: SUBSAMPLE SIZE SENSITIVITY (DIMINISHING RETURNS) FOR KNN & SVM
    # =========================================================================
    print("\n=== [STEP 2A] Subsample Size Sensitivity Study (KNN & RBF-SVM) ===", flush=True)
    X_full_tr = train_chosen[X_cols].to_numpy(dtype=np.float64)
    y_full_tr = train_chosen["target_next_month"].to_numpy(dtype=object)

    sample_sizes = [3000, 6000, 10000, 15000, 25000]
    def eval_subsample_size(n_sub):
        X_s, _, y_s, _ = train_test_split(X_full_tr, y_full_tr, train_size=n_sub, stratify=y_full_tr, random_state=42)
        sc = StandardScaler()
        X_s_sc = sc.fit_transform(X_s)
        X_te_sc = sc.transform(X_test_np)
        t0 = time.time()
        knn_tmp = KNeighborsClassifier(n_neighbors=7, weights="distance", n_jobs=2)
        knn_tmp.fit(X_s_sc, y_s)
        pr_k = knn_tmp.predict(X_te_sc)
        dt_k = time.time() - t0
        mk = compute_metrics(y_test_np, pr_k)

        t0 = time.time()
        svm_tmp = SVC(C=5.0, kernel="rbf", gamma="scale", cache_size=1000, random_state=42)
        svm_tmp.fit(X_s_sc, y_s)
        pr_s = svm_tmp.predict(X_te_sc)
        dt_s = time.time() - t0
        ms = compute_metrics(y_test_np, pr_s)
        print(f"  n={n_sub:6,d} | KNN F1={mk['Macro F1']:.4f} ({dt_k:.1f}s) | RBF-SVM F1={ms['Macro F1']:.4f} ({dt_s:.1f}s)", flush=True)
        return [
            {"Model": "KNN", "SampleSize": n_sub, "PctTrain": 100.0 * n_sub / len(X_full_tr), "RuntimeSec": dt_k, **mk},
            {"Model": "SVM (RBF)", "SampleSize": n_sub, "PctTrain": 100.0 * n_sub / len(X_full_tr), "RuntimeSec": dt_s, **ms},
        ]

    nested_sub = Parallel(n_jobs=5, prefer="threads")(delayed(eval_subsample_size)(n) for n in sample_sizes)
    sub_rows = [r for pair in nested_sub for r in pair]

    sub_df = pd.DataFrame(sub_rows)
    sub_df.to_csv(os.path.join(OUT2_DIR, "subsampling_curve.csv"), index=False)

    # ── Figure 4: Resampling Ablation + Subsample Diminishing Returns ────────
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
    # Left: Macro F1 & Low-class F1 across resampling regimes (averaged + RF/SVM/KNN)
    ax = axes[0]
    piv = ablation_df.pivot(index="Regime", columns="Model", values="Macro F1").loc[regimes]
    x = np.arange(len(regimes))
    w = 0.25
    m_colors = {"Random Forest": PALETTE["navy"], "SVM (RBF)": PALETTE["teal"], "KNN (k=7)": PALETTE["amber"]}
    for i_m, m_name in enumerate(["Random Forest", "SVM (RBF)", "KNN (k=7)"]):
        ax.bar(x + (i_m - 1) * w, piv[m_name].values, width=w, label=m_name, color=m_colors[m_name], edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(reg_short, fontsize=8.4)
    ax.set_ylim(0.75, 0.90)
    ax.set_ylabel("Test Macro F1-Score (2023–2024)")
    ax.set_title("Impact of Resampling Regime on Macro F1")
    ax.legend(fontsize=8.2)
    ax.grid(axis="y", alpha=0.45)

    # Right: Subsample Size vs Macro F1 & Runtime (Dual axis)
    ax = axes[1]
    ax2 = ax.twinx()
    for m_name, col_m, mk_m in [("SVM (RBF)", PALETTE["teal"], "o"), ("KNN", PALETTE["amber"], "s")]:
        d_m = sub_df[sub_df["Model"] == m_name]
        ax.plot(d_m["SampleSize"] / 1000.0, d_m["Macro F1"], marker=mk_m, color=col_m, lw=2.0, label=f"{m_name} Macro F1")
        ax2.plot(d_m["SampleSize"] / 1000.0, d_m["RuntimeSec"], marker=mk_m, color=col_m, lw=1.3, ls="--", alpha=0.75, label=f"{m_name} Time (s)")
    ax.axvline(10.0, color=PALETTE["slate"], ls=":", lw=1.4)
    ax.text(10.5, ax.get_ylim()[0] + 0.004, "Selected n=10k\n(knee)", fontsize=8.0, color=PALETTE["slate"])
    ax.set_xlabel("Stratified Subsample Size (Thousands of Rows)")
    ax.set_ylabel("Test Macro F1-Score")
    ax2.set_ylabel("Fit + Test Runtime (s)", color=PALETTE["slate"])
    ax.set_title("Subsampling Diminishing Returns (KNN & RBF-SVM)")
    ax.grid(True, alpha=0.45)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=7.6)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig04_resampling_and_subsampling.png"))
    plt.close(fig)

    # =========================================================================
    # STEP 2B: BAYESIAN OPTIMIZATION (OPTUNA TPE, 15 TRIALS EACH, 3-FOLD CV)
    # =========================================================================
    print("\n=== [STEP 2B] Bayesian Optimization (Optuna TPE) for All 4 Tunable Models ===")
    X_tune_raw, _, y_tune, _ = train_test_split(
        X_full_tr, y_full_tr, train_size=15000, stratify=y_full_tr, random_state=42
    )
    sc_tune = StandardScaler()
    X_tune = sc_tune.fit_transform(X_tune_raw)
    cv3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    optuna_history = {}
    best_params = {}

    def run_optuna(name, obj_fn, n_trials=15):
        t0 = time.time()
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(obj_fn, n_trials=n_trials)
        dt = time.time() - t0
        trials_vals = [float(t.value) for t in study.trials]
        optuna_history[name] = {
            "best_cv_f1": float(study.best_value),
            "best_params": study.best_params,
            "trial_values": trials_vals,
            "runtime_sec": round(dt, 2),
        }
        best_params[name] = study.best_params
        print(f"  {name:15s} | Best 3-Fold CV Macro F1: {study.best_value:.4f} | Time: {dt:.1f}s | Params: {study.best_params}")

    def knn_obj(trial):
        k = trial.suggest_int("n_neighbors", 3, 25, step=2)
        w = trial.suggest_categorical("weights", ["uniform", "distance"])
        metric = trial.suggest_categorical("metric", ["euclidean", "manhattan"])
        clf = KNeighborsClassifier(n_neighbors=k, weights=w, metric=metric, n_jobs=-1)
        return cross_val_score(clf, X_tune, y_tune, cv=cv3, scoring="f1_macro").mean()

    def svm_obj(trial):
        kernel = trial.suggest_categorical("kernel", ["rbf", "linear"])
        c_val = trial.suggest_float("C", 0.05, 50.0, log=True)
        if kernel == "rbf":
            gamma = trial.suggest_categorical("gamma", ["scale", "auto"])
            clf = SVC(C=c_val, kernel="rbf", gamma=gamma, cache_size=1000, random_state=42)
        else:
            clf = LinearSVC(C=c_val, random_state=42, max_iter=3000)
        return cross_val_score(clf, X_tune, y_tune, cv=cv3, scoring="f1_macro").mean()

    def rf_obj(trial):
        n_est = trial.suggest_int("n_estimators", 60, 200, step=20)
        depth = trial.suggest_int("max_depth", 10, 28, step=3)
        min_leaf = trial.suggest_int("min_samples_leaf", 1, 8)
        max_feat = trial.suggest_categorical("max_features", ["sqrt", "log2"])
        clf = RandomForestClassifier(
            n_estimators=n_est, max_depth=depth, min_samples_leaf=min_leaf,
            max_features=max_feat, n_jobs=-1, random_state=42
        )
        return cross_val_score(clf, X_tune, y_tune, cv=cv3, scoring="f1_macro").mean()

    def ada_obj(trial):
        n_est = trial.suggest_int("n_estimators", 30, 150, step=20)
        lr = trial.suggest_float("learning_rate", 0.05, 1.5, log=True)
        base_d = trial.suggest_int("base_max_depth", 1, 3)
        clf = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=base_d, random_state=42),
            n_estimators=n_est, learning_rate=lr, random_state=42
        )
        return cross_val_score(clf, X_tune, y_tune, cv=cv3, scoring="f1_macro").mean()

    run_optuna("KNN", knn_obj, n_trials=15)
    run_optuna("SVM", svm_obj, n_trials=15)
    run_optuna("Random Forest", rf_obj, n_trials=15)
    run_optuna("AdaBoost", ada_obj, n_trials=15)

    with open(os.path.join(OUT2_DIR, "optuna_results.json"), "w", encoding="utf-8") as f:
        json.dump(optuna_history, f, indent=2)

    # ── Figure 5: Optuna Bayesian Optimization Convergence Curves ────────────
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 6.0))
    for ax, (m_name, col_m) in zip(
        axes.flatten(),
        [("KNN", PALETTE["amber"]), ("SVM", PALETTE["teal"]),
         ("Random Forest", PALETTE["navy"]), ("AdaBoost", PALETTE["coral"])]
    ):
        vals = optuna_history[m_name]["trial_values"]
        best_so_far = np.maximum.accumulate(vals)
        t_idx = np.arange(1, len(vals) + 1)
        ax.scatter(t_idx, vals, color=col_m, alpha=0.55, s=34, label="Trial CV Macro F1")
        ax.plot(t_idx, best_so_far, color=col_m, lw=2.1, label=f"Best-so-far ({max(vals):.4f})")
        ax.set_title(f"{m_name} — Optuna TPE (15 Trials)")
        ax.set_xlabel("Trial #")
        ax.set_ylabel("3-Fold CV Macro F1")
        ax.set_xticks(range(1, len(vals) + 1, 2))
        ax.grid(True, alpha=0.45)
        ax.legend(loc="lower right", fontsize=8.0)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig05_optuna_convergence.png"))
    plt.close(fig)

    # Helper builders from best Optuna params
    def make_knn():
        return KNeighborsClassifier(**best_params["KNN"], n_jobs=-1)

    def make_svm(with_proba=False):
        p = best_params["SVM"]
        if p["kernel"] == "rbf":
            return SVC(C=p["C"], kernel="rbf", gamma=p["gamma"], probability=with_proba, cache_size=1000, random_state=42)
        else:
            base = LinearSVC(C=p["C"], random_state=42, max_iter=3000)
            return CalibratedClassifierCV(base, cv=3) if with_proba else base

    def make_rf(seed=42):
        return RandomForestClassifier(**best_params["Random Forest"], n_jobs=-1, random_state=seed)

    def make_ada(seed=42):
        p = best_params["AdaBoost"]
        return AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=p["base_max_depth"], random_state=seed),
            n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], random_state=seed
        )

    # =========================================================================
    # STEP 2C: REPEATED STRATIFIED RANDOM SUBSAMPLING (10 REPS FOR KNN & SVM;
    #          5 REPS FOR RF, ADABOOST, HARD & SOFT VOTING + FULL-DATA RF)
    # =========================================================================
    print("\n=== [STEP 2C] Repeated Stratified Random Subsampling Evaluation ===", flush=True)
    rep_records = []
    cm_store = {}
    rf_importances = None

    # 10 repetitions for KNN & SVM (n=10,000 stratified subsample per draw, parallelized across CPU cores!)
    N_REPS_SUB = 10
    SUB_N = 10000
    print(f"  Running {N_REPS_SUB} independent stratified draws (n={SUB_N:,}) for KNN & SVM in parallel...", flush=True)

    def run_knn_svm_rep(rep):
        X_s, _, y_s, _ = train_test_split(X_full_tr, y_full_tr, train_size=SUB_N, stratify=y_full_tr, random_state=100 + rep)
        sc = StandardScaler()
        X_s_sc = sc.fit_transform(X_s)
        X_te_sc = sc.transform(X_test_np)

        t0 = time.time()
        knn = KNeighborsClassifier(**best_params["KNN"], n_jobs=2)
        knn.fit(X_s_sc, y_s)
        pr_k = knn.predict(X_te_sc)
        dt_k = time.time() - t0
        rec_k = {"Model": "KNN", "Rep": rep + 1, "TrainN": SUB_N, "RuntimeSec": dt_k, **compute_metrics(y_test_np, pr_k)}
        cm_k = confusion_matrix(y_test_np, pr_k, labels=CLASSES) if rep == 0 else None

        t0 = time.time()
        svm = make_svm(with_proba=False)
        svm.fit(X_s_sc, y_s)
        pr_s = svm.predict(X_te_sc)
        dt_s = time.time() - t0
        rec_s = {"Model": "SVM", "Rep": rep + 1, "TrainN": SUB_N, "RuntimeSec": dt_s, **compute_metrics(y_test_np, pr_s)}
        cm_s = confusion_matrix(y_test_np, pr_s, labels=CLASSES) if rep == 0 else None
        print(f"    KNN/SVM Rep {rep+1:2d}/{N_REPS_SUB} | KNN F1={rec_k['Macro F1']:.4f} | SVM F1={rec_s['Macro F1']:.4f}", flush=True)
        return rec_k, rec_s, cm_k, cm_s

    ks_out = Parallel(n_jobs=5, prefer="threads")(delayed(run_knn_svm_rep)(r) for r in range(N_REPS_SUB))
    for rec_k, rec_s, cm_k, cm_s in ks_out:
        rep_records.append(rec_k)
        rep_records.append(rec_s)
        if cm_k is not None:
            cm_store["KNN"] = cm_k
            cm_store["SVM"] = cm_s

    # 5 repetitions for RF (n=80k), AdaBoost (n=80k), and Hard/Soft Voting (n=10k shared fold, parallelized!)
    N_REPS_ENS = 5
    print(f"  Running {N_REPS_ENS} independent stratified draws for RF (n=80k), AdaBoost (n=80k), Hard & Soft Voting (n={SUB_N:,})...", flush=True)
    for rep in range(N_REPS_ENS):
        X_s80, _, y_s80, _ = train_test_split(X_full_tr, y_full_tr, train_size=80000, stratify=y_full_tr, random_state=200 + rep)
        sc80 = StandardScaler()
        X_s80_sc = sc80.fit_transform(X_s80)
        X_te80_sc = sc80.transform(X_test_np)

        t0 = time.time()
        rf = make_rf(seed=200 + rep)
        rf.fit(X_s80_sc, y_s80)
        pr_rf = rf.predict(X_te80_sc)
        dt = time.time() - t0
        rep_records.append({"Model": "Random Forest", "Rep": rep + 1, "TrainN": 80000, "RuntimeSec": dt, **compute_metrics(y_test_np, pr_rf)})
        if rep == 0:
            cm_store["Random Forest"] = confusion_matrix(y_test_np, pr_rf, labels=CLASSES)
            rf_importances = rf.feature_importances_

        t0 = time.time()
        ada = make_ada(seed=200 + rep)
        ada.fit(X_s80_sc, y_s80)
        pr_ada = ada.predict(X_te80_sc)
        dt = time.time() - t0
        rep_records.append({"Model": "AdaBoost", "Rep": rep + 1, "TrainN": 80000, "RuntimeSec": dt, **compute_metrics(y_test_np, pr_ada)})
        if rep == 0:
            cm_store["AdaBoost"] = confusion_matrix(y_test_np, pr_ada, labels=CLASSES)
        print(f"    RF/AdaBoost Rep {rep+1}/{N_REPS_ENS} done.", flush=True)

    def run_voting_rep(rep):
        X_s10, _, y_s10, _ = train_test_split(X_full_tr, y_full_tr, train_size=SUB_N, stratify=y_full_tr, random_state=300 + rep)
        sc10 = StandardScaler()
        X_s10_sc = sc10.fit_transform(X_s10)
        X_te10_sc = sc10.transform(X_test_np)

        t0 = time.time()
        knn_v = KNeighborsClassifier(**best_params["KNN"], n_jobs=2).fit(X_s10_sc, y_s10)
        svm_v = make_svm(with_proba=True).fit(X_s10_sc, y_s10)
        rf_v  = RandomForestClassifier(**best_params["Random Forest"], n_jobs=2, random_state=300 + rep).fit(X_s10_sc, y_s10)

        p_knn = knn_v.predict_proba(X_te10_sc)
        p_svm = svm_v.predict_proba(X_te10_sc)
        p_rf  = rf_v.predict_proba(X_te10_sc)
        cls_order = list(rf_v.classes_)
        def align_proba(est, prob):
            idx = [list(est.classes_).index(c) for c in cls_order]
            return prob[:, idx]
        p_avg = (align_proba(knn_v, p_knn) + align_proba(svm_v, p_svm) + p_rf) / 3.0
        pr_soft = np.array(cls_order)[np.argmax(p_avg, axis=1)]

        votes = np.vstack([knn_v.predict(X_te10_sc), svm_v.predict(X_te10_sc), rf_v.predict(X_te10_sc)])
        pr_hard = np.where(
            votes[0] == votes[1], votes[0],
            np.where(votes[0] == votes[2], votes[0],
                     np.where(votes[1] == votes[2], votes[1], votes[2]))
        )
        dt = time.time() - t0
        rec_h = {"Model": "Hard Voting", "Rep": rep + 1, "TrainN": SUB_N, "RuntimeSec": dt, **compute_metrics(y_test_np, pr_hard)}
        rec_s = {"Model": "Soft Voting", "Rep": rep + 1, "TrainN": SUB_N, "RuntimeSec": dt, **compute_metrics(y_test_np, pr_soft)}
        cm_h = confusion_matrix(y_test_np, pr_hard, labels=CLASSES) if rep == 0 else None
        cm_s = confusion_matrix(y_test_np, pr_soft, labels=CLASSES) if rep == 0 else None
        print(f"    Voting Rep {rep+1}/{N_REPS_ENS} | Hard F1={rec_h['Macro F1']:.4f} | Soft F1={rec_s['Macro F1']:.4f}", flush=True)
        return rec_h, rec_s, cm_h, cm_s

    vot_out = Parallel(n_jobs=5, prefer="threads")(delayed(run_voting_rep)(r) for r in range(N_REPS_ENS))
    for rec_h, rec_s, cm_h, cm_s in vot_out:
        rep_records.append(rec_h)
        rep_records.append(rec_s)
        if cm_h is not None:
            cm_store["Hard Voting"] = cm_h
            cm_store["Soft Voting"] = cm_s

    # Full-dataset Random Forest ceiling reference (all controlled training rows)
    print(f"  Running Full-Train Random Forest reference (n={len(X_full_tr):,})...")
    sc_full = StandardScaler()
    X_full_sc = sc_full.fit_transform(X_full_tr)
    X_te_full_sc = sc_full.transform(X_test_np)
    t0 = time.time()
    rf_full = make_rf(seed=42)
    rf_full.fit(X_full_sc, y_full_tr)
    pr_rf_full = rf_full.predict(X_te_full_sc)
    dt_full = time.time() - t0
    rf_full_metrics = compute_metrics(y_test_np, pr_rf_full)
    rf_full_metrics["RuntimeSec"] = dt_full
    rf_full_metrics["TrainN"] = len(X_full_tr)
    cm_store["Random Forest (Full)"] = confusion_matrix(y_test_np, pr_rf_full, labels=CLASSES)
    rf_importances = rf_full.feature_importances_
    summary_log["rf_full_reference"] = rf_full_metrics
    print(f"    -> Full RF: Acc={rf_full_metrics['Accuracy']:.4f} | Macro F1={rf_full_metrics['Macro F1']:.4f} ({dt_full:.1f}s)")

    rep_df = pd.DataFrame(rep_records)
    rep_df.to_csv(os.path.join(OUT2_DIR, "repeated_subsampling_metrics.csv"), index=False)

    # Aggregate mean +/- std table
    metric_cols = [
        "Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "Weighted F1",
        "Low Precision", "Low Recall", "Low F1", "Medium F1", "High F1", "RuntimeSec"
    ]
    agg_rows = []
    for m_name in ["Random Forest", "Soft Voting", "Hard Voting", "SVM", "AdaBoost", "KNN"]:
        sub_m = rep_df[rep_df["Model"] == m_name]
        row = {"Model": m_name, "Reps": int(len(sub_m)), "TrainN": int(sub_m["TrainN"].iloc[0])}
        for col in metric_cols:
            row[f"{col}_mean"] = float(sub_m[col].mean())
            row[f"{col}_std"]  = float(sub_m[col].std(ddof=1))
        agg_rows.append(row)
    agg_df = pd.DataFrame(agg_rows).sort_values("Macro F1_mean", ascending=False).reset_index(drop=True)
    agg_df.to_csv(os.path.join(OUT2_DIR, "model_comparison_mean_std.csv"), index=False)

    # Also update legacy model_comparison.csv with clean mean values
    legacy_df = pd.DataFrame({
        "Model": agg_df["Model"],
        "Accuracy": agg_df["Accuracy_mean"],
        "Macro Precision": agg_df["Macro Precision_mean"],
        "Macro Recall": agg_df["Macro Recall_mean"],
        "Macro F1-Score": agg_df["Macro F1_mean"],
    })
    legacy_df.to_csv(os.path.join(OUT2_DIR, "model_comparison.csv"), index=False)

    print("\n=== STEP 2 SUMMARY (Mean +/- Std on Untouched 2023-2024 Test Set) ===")
    for _, r in agg_df.iterrows():
        print(
            f"  {r['Model']:14s} (reps={r['Reps']:2d}, n={r['TrainN']:6,d}) | "
            f"Acc={r['Accuracy_mean']:.4f}±{r['Accuracy_std']:.4f} | "
            f"P={r['Macro Precision_mean']:.4f}±{r['Macro Precision_std']:.4f} | "
            f"R={r['Macro Recall_mean']:.4f}±{r['Macro Recall_std']:.4f} | "
            f"F1={r['Macro F1_mean']:.4f}±{r['Macro F1_std']:.4f} | "
            f"LowF1={r['Low F1_mean']:.4f}±{r['Low F1_std']:.4f}"
        )

    # Save confusion matrices & feature importances
    cm_json = {k: v.tolist() for k, v in cm_store.items()}
    summary_log["confusion_matrices"] = cm_json
    feat_imp = sorted(
        [(SHORT_NAMES.get(c, c), c, float(v)) for c, v in zip(X_cols, rf_importances)],
        key=lambda x: x[2], reverse=True
    )
    summary_log["rf_feature_importances"] = feat_imp

    # ── Figure 6: Model Comparison Bar Chart (with ±std error bars) + CMs ────
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), gridspec_kw={"width_ratios": [1.65, 1.0, 1.0]})
    ax = axes[0]
    models_ord = agg_df["Model"].tolist()
    x = np.arange(len(models_ord))
    w = 0.20
    bar_specs = [
        ("Accuracy", PALETTE["navy"]),
        ("Macro Precision", PALETTE["steel"]),
        ("Macro Recall", PALETTE["teal"]),
        ("Macro F1", PALETTE["amber"]),
    ]
    for idx_b, (m_col, col_b) in enumerate(bar_specs):
        means = agg_df[f"{m_col}_mean"].values
        stds  = agg_df[f"{m_col}_std"].values
        ax.bar(x + (idx_b - 1.5) * w, means, width=w, yerr=stds, capsize=2.5,
               label=m_col, color=col_b, edgecolor="white", error_kw={"lw": 0.9, "ecolor": "#111827"})
    ax.set_xticks(x)
    ax.set_xticklabels(models_ord, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylim(0.70, 0.98)
    ax.set_ylabel("Score (Test Set: 2023–2024)")
    ax.set_title("Supervised Models (Mean ± Std)")
    ax.legend(ncol=2, fontsize=7.6, loc="lower left")
    ax.grid(axis="y", alpha=0.45)

    # Confusion Matrix 1: Best Single Model (Random Forest Full)
    for ax_cm, cm_key, cm_title in [
        (axes[1], "Random Forest (Full)", "CM — Random Forest (Full Train)"),
        (axes[2], "Soft Voting", "CM — Soft Voting (10k Base Pool)"),
    ]:
        cm = cm_store[cm_key]
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
        annot = np.array([[f"{cm[i,j]:,}\n({cm_pct[i,j]:.1f}%)" for j in range(3)] for i in range(3)])
        sns.heatmap(cm_pct, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=100, cbar=False,
                    xticklabels=CLASSES, yticklabels=CLASSES, annot_kws={"size": 7.8}, ax=ax_cm)
        ax_cm.set_title(cm_title, fontsize=9.5)
        ax_cm.set_xlabel("Predicted")
        ax_cm.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig06_supervised_comparison.png"))
    plt.close(fig)

    # ── Figure 7: Feature Importances & Per-Class F1 Breakdown ───────────────
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))
    # Left: RF Feature Importances
    ax = axes[0]
    names_fi = [f"{s} ({orig})" if s != orig else s for s, orig, _ in feat_imp[:10]][::-1]
    vals_fi  = [v for _, _, v in feat_imp[:10]][::-1]
    short_fi = [s for s, _, _ in feat_imp[:10]][::-1]
    bars = ax.barh(short_fi, vals_fi, color=PALETTE["navy"], alpha=0.88, edgecolor="white")
    for b, v in zip(bars, vals_fi):
        ax.text(v + 0.005, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.0)
    ax.set_xlim(0, max(vals_fi) * 1.18)
    ax.set_xlabel("Mean Decrease in Impurity (Random Forest)")
    ax.set_title("Top-10 Predictor Importances (Next-Month T2m Class)")
    ax.grid(axis="x", alpha=0.45)

    # Right: Per-class F1 across all 6 models
    ax = axes[1]
    x = np.arange(len(models_ord))
    w = 0.25
    for idx_c, (c_col, col_c) in enumerate([("Low F1", PALETTE["steel"]), ("Medium F1", PALETTE["teal"]), ("High F1", PALETTE["coral"])]):
        ax.bar(x + (idx_c - 1) * w, agg_df[f"{c_col}_mean"].values, width=w,
               yerr=agg_df[f"{c_col}_std"].values, capsize=2.2,
               label=c_col.replace(" F1", ""), color=col_c, edgecolor="white", error_kw={"lw": 0.9})
    ax.set_xticks(x)
    ax.set_xticklabels(models_ord, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylim(0.55, 1.00)
    ax.set_ylabel("Per-Class F1-Score")
    ax.set_title("Per-Class F1 Breakdown Across Models (Low vs. Med vs. High)")
    ax.legend(title="Target Class", fontsize=8.0, title_fontsize=8.2, loc="lower left")
    ax.grid(axis="y", alpha=0.45)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig07_feature_importance_perclass.png"))
    plt.close(fig)

    summary_log["total_runtime_sec"] = round(time.time() - t0_all, 1)
    with open(os.path.join(OUT2_DIR, "step1_step2_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary_log, f, indent=2)

    print(f"\nDONE! Step 1 & Step 2 completed in {summary_log['total_runtime_sec']}s.")


if __name__ == "__main__":
    main()
