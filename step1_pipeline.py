"""
Step 1: Data Analysis, Preprocessing & Target Discretization
Course: Data Mining (M2 SII 2026/2027) - USTHB
Instructors: Dr. Houacine & Houacine
"""

import os
import glob
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "output_step1")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

# Standard mapping of ECMWF variable codes to descriptive project names
VAR_MAPPING = {
    't2m': '2m_temperature',
    'd2m': '2m_dewpoint_temperature',
    'slhf': 'surface_latent_heat_flux',
    'ssr': 'surface_net_solar_radiation',
    'str': 'surface_net_thermal_radiation',
    'sshf': 'surface_sensible_heat_flux',
    'ro': 'runoff',
    'e': 'total_evaporation',
    'u10': '10m_u_component_of_wind',
    'v10': '10m_v_component_of_wind',
    'sp': 'surface_pressure',
    'tp': 'total_precipitation',
}

ENVIRONMENTAL_VARIABLES = [
    '2m_temperature',
    '2m_dewpoint_temperature',
    'surface_latent_heat_flux',
    'surface_net_solar_radiation',
    'surface_net_thermal_radiation',
    'surface_sensible_heat_flux',
    'runoff',
    'total_evaporation',
    '10m_u_component_of_wind',
    '10m_v_component_of_wind',
    'surface_pressure',
    'total_precipitation',
]

def load_and_standardize_dataset(dataset_path=None):
    """
    Loads ERA5-Land NetCDF data and standardizes coordinates and variable names.
    """
    if dataset_path is None:
        combined_file = os.path.join(DATA_DIR, "era5_land_algeria_2015_2024.nc")
        if os.path.exists(combined_file):
            dataset_path = combined_file
        else:
            year_files = sorted(glob.glob(os.path.join(DATA_DIR, "years_nc", "*.nc")))
            if not year_files:
                raise FileNotFoundError(f"No NetCDF data found in {DATA_DIR}")
            print(f"Loading {len(year_files)} individual year files...")
            ds = xr.concat([xr.open_dataset(f) for f in year_files], dim='valid_time').rename({'valid_time': 'time'})
            return _standardize_ds(ds)

    print(f"Loading dataset from: {dataset_path}")
    ds = xr.open_dataset(dataset_path)
    return _standardize_ds(ds)

def _standardize_ds(ds):
    coord_renames = {}
    for c in ds.coords:
        if c in ['valid_time', 'forecast_time']:
            coord_renames[c] = 'time'
        elif c in ['lat']:
            coord_renames[c] = 'latitude'
        elif c in ['lon']:
            coord_renames[c] = 'longitude'
    if coord_renames:
        ds = ds.rename(coord_renames)

    var_renames = {k: v for k, v in VAR_MAPPING.items() if k in ds.data_vars}
    if var_renames:
        ds = ds.rename(var_renames)
    return ds

def reduce_spatial_resolution(ds, factor=4):
    """
    Reduces the spatial resolution of the map by a factor of four
    by aggregating neighboring grid points (2x2 spatial window).
    """
    step = int(np.sqrt(factor)) # For factor 4, window is 2x2
    print(f"\n--- Reducing Spatial Resolution by Factor of {factor} ---")
    orig_shape = (len(ds.latitude), len(ds.longitude))
    ds_coarse = ds.coarsen(latitude=step, longitude=step, boundary='trim').mean()
    new_shape = (len(ds_coarse.latitude), len(ds_coarse.longitude))
    
    print(f"Original spatial grid:   {orig_shape} = {orig_shape[0]*orig_shape[1]:,} cells")
    print(f"Coarsened spatial grid:  {new_shape} = {new_shape[0]*new_shape[1]:,} cells")
    print(f"Achieved reduction:      {orig_shape[0]*orig_shape[1] / (new_shape[0]*new_shape[1]):.2f}x")
    return ds_coarse

def convert_to_dataframe(ds):
    """
    Converts xarray Dataset to pandas DataFrame and cleans NaN (sea/border pixels).
    """
    print("\n--- Converting to Tabular DataFrame & Cleaning Land Pixels ---")
    df = ds.to_dataframe().reset_index()
    
    initial_len = len(df)
    df = df.dropna(subset=['2m_temperature']).copy()
    print(f"Retained {len(df):,} valid land grid observations (filtered {initial_len - len(df):,} invalid/sea cells).")

    if 'time' in df.columns:
        df['year'] = df['time'].dt.year
        df['month'] = df['time'].dt.month

    # Convert Kelvin to Celsius
    if df['2m_temperature'].mean() > 200:
        df['2m_temperature'] -= 273.15
    if '2m_dewpoint_temperature' in df.columns and df['2m_dewpoint_temperature'].mean() > 200:
        df['2m_dewpoint_temperature'] -= 273.15

    return df

def perform_eda(df):
    """
    Performs Exploratory Data Analysis (EDA) and saves summary statistics & plots.
    """
    print("\n--- Running Exploratory Data Analysis (EDA) ---")
    
    # Summary statistics
    summary = df.describe().T
    summary.to_csv(os.path.join(OUTPUT_DIR, "eda_summary_statistics.csv"))
    print("Summary statistics saved to output_step1/eda_summary_statistics.csv")

    # 1. Temperature Distribution Plot
    plt.figure(figsize=(8, 5))
    sns.histplot(df['2m_temperature'], kde=True, bins=40, color='royalblue')
    plt.title("Distribution of 2-Meter Temperature in Algeria (2015-2024)")
    plt.xlabel("Temperature (°C)")
    plt.ylabel("Frequency")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "01_temperature_distribution.png"), dpi=300)
    plt.close()

    # 2. Monthly Seasonality Cycle
    monthly_cycle = df.groupby('month')[['2m_temperature', '2m_dewpoint_temperature']].mean()
    plt.figure(figsize=(9, 5))
    plt.plot(monthly_cycle.index, monthly_cycle['2m_temperature'], marker='o', linewidth=2, label='2m Temperature (°C)', color='firebrick')
    plt.plot(monthly_cycle.index, monthly_cycle['2m_dewpoint_temperature'], marker='s', linewidth=2, label='Dewpoint Temp (°C)', color='teal')
    plt.title("Monthly Seasonal Cycle in Algeria")
    plt.xlabel("Month")
    plt.ylabel("Temperature (°C)")
    plt.xticks(range(1, 13))
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "02_seasonality_cycle.png"), dpi=300)
    plt.close()

    # 3. Correlation Heatmap across Environmental Variables
    corr_cols = [c for c in ENVIRONMENTAL_VARIABLES if c in df.columns]
    plt.figure(figsize=(10.5, 8))
    corr_matrix = df[corr_cols].corr()
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='vlag', center=0, cbar=True, square=True)
    plt.title("Correlation Matrix of Environmental Variables")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "03_correlation_heatmap.png"), dpi=300)
    plt.close()

    print(f"EDA plots saved to: {FIGURES_DIR}")

def discretize_target(df):
    """
    Discretizes continuous 2-meter temperature into 3 equal-width intervals:
    Low, Medium, High.
    Formula: width = (T_max - T_min) / 3
    """
    print("\n--- Discretizing Continuous 2-Meter Temperature (3 Equal-Width Bins) ---")
    t_min = df['2m_temperature'].min()
    t_max = df['2m_temperature'].max()
    width = (t_max - t_min) / 3.0
    
    bins = [t_min, t_min + width, t_min + 2*width, t_max]
    labels = ['Low', 'Medium', 'High']
    
    df['temp_class'] = pd.cut(df['2m_temperature'], bins=bins, labels=labels, include_lowest=True)
    
    print(f"T_min: {t_min:.2f} °C, T_max: {t_max:.2f} °C, Interval Width: {width:.2f} °C")
    print(f"Class 'Low':    [{bins[0]:.2f} °C to {bins[1]:.2f} °C]")
    print(f"Class 'Medium': ({bins[1]:.2f} °C to {bins[2]:.2f} °C]")
    print(f"Class 'High':   ({bins[2]:.2f} °C to {bins[3]:.2f} °C]")
    
    counts = df['temp_class'].value_counts().reindex(labels)
    for lbl, count in counts.items():
        print(f"  {lbl}: {count:,} samples ({count/len(df)*100:.1f}%)")
        
    # Save preprocessed table with classes
    output_csv = os.path.join(OUTPUT_DIR, "preprocessed_data_with_classes.csv")
    df.head(10000).to_csv(output_csv, index=False)
    print(f"\nPreprocessed dataset with discretized target saved to: {output_csv}")
    return df, bins

if __name__ == "__main__":
    ds = load_and_standardize_dataset()
    ds_coarse = reduce_spatial_resolution(ds, factor=4)
    df = convert_to_dataframe(ds_coarse)
    perform_eda(df)
    df, bins = discretize_target(df)
    print("\n>>> STEP 1 (DATA ANALYSIS, PREPROCESSING & DISCRETIZATION) COMPLETE! <<<")
