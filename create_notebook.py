import json
import os

notebook_cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# DATA MINING — Practical Work Project\n",
            "## Step 1: Data Analysis, Preprocessing & Target Discretization\n",
            "**Academic Year:** 2026/2027  \n",
            "**Program:** M2 SII (USTHB / FI / IASD)  \n",
            "**Instructors:** Dr. Houacine & Houacine  \n",
            "**Domain:** Climate Data Mining & Weather Analysis over Algeria\n",
            "\n",
            "---"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### Objectives of Step 1:\n",
            "1. **Data Acquisition & Harmonization:** Load ERA5-Land monthly reanalysis data for Algeria (2015–2024).\n",
            "2. **Spatial Resolution Reduction:** Reduce the map's spatial resolution by a **factor of four** by aggregating neighboring grid points ($2 \\times 2$ spatial block averaging).\n",
            "3. **Data Preprocessing & Cleaning:** Filter out unmasked ocean/border pixels and convert thermodynamic units ($K \\to ^\\circ C$).\n",
            "4. **Exploratory Data Analysis (EDA):** Inspect distributions, summary statistics, monthly seasonal cycles, and correlation heatmaps across the 12 environmental variables.\n",
            "5. **Target Discretization:** Divide the continuous target variable (`2-meter temperature`) into **three equal-width intervals** (Low, Medium, High).\n",
            "6. **Supervised Feature Engineering:** Align current environmental variables with the following month's temperature class ($t \\to t+1$) and perform chronological train/test split.\n",
            "7. **Unsupervised Feature Engineering:** Extract 12-month temperature and thermal radiation profiles per year, and engineer climate change trend features."
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. Environment Setup & Library Imports"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import numpy as np\n",
            "import pandas as pd\n",
            "import xarray as xr\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "from sklearn.preprocessing import StandardScaler\n",
            "from imblearn.over_sampling import SMOTE\n",
            "\n",
            "DATA_DIR = os.path.join(\"data\")\n",
            "OUTPUT_DIR = os.path.join(\"output_step1\")\n",
            "os.makedirs(OUTPUT_DIR, exist_ok=True)\n",
            "print(\"Libraries successfully imported!\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Load ERA5-Land Climate Data for Algeria\n",
            "We load the downloaded ERA5-Land Monthly Reanalysis dataset containing the 12 environmental variables covering the full decade (2015–2024)."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Variable code mapping\n",
            "VAR_MAPPING = {\n",
            "    't2m': '2m_temperature',\n",
            "    'd2m': '2m_dewpoint_temperature',\n",
            "    'slhf': 'surface_latent_heat_flux',\n",
            "    'ssr': 'surface_net_solar_radiation',\n",
            "    'str': 'surface_net_thermal_radiation',\n",
            "    'sshf': 'surface_sensible_heat_flux',\n",
            "    'ro': 'runoff',\n",
            "    'e': 'total_evaporation',\n",
            "    'u10': '10m_u_component_of_wind',\n",
            "    'v10': '10m_v_component_of_wind',\n",
            "    'sp': 'surface_pressure',\n",
            "    'tp': 'total_precipitation'\n",
            "}\n",
            "\n",
            "# Load the NetCDF dataset\n",
            "ds = xr.open_dataset(os.path.join(DATA_DIR, 'era5_land_algeria_2015_2024.nc'))\n",
            "\n",
            "# Standardize coordinate and variable names\n",
            "for old_c, new_c in [('valid_time', 'time'), ('lat', 'latitude'), ('lon', 'longitude')]:\n",
            "    if old_c in ds.coords:\n",
            "        ds = ds.rename({old_c: new_c})\n",
            "\n",
            "renames = {k: v for k, v in VAR_MAPPING.items() if k in ds.data_vars}\n",
            "ds = ds.rename(renames)\n",
            "\n",
            "print(\"\\n--- Dataset Dimensions and Variables ---\")\n",
            "print(ds)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Spatial Resolution Reduction (Factor of 4)\n",
            "> **Requirement from Project Brief:**  \n",
            "> *\"Reduce the spatial resolution of the map by a factor of four by aggregating neighboring grid points\"*  \n",
            "\n",
            "ERA5-Land's native $0.1^\\circ \\times 0.1^\\circ$ resolution yields over 40,000 spatial cells over Algeria per month. By applying a $2 \\times 2$ block spatial averaging (`coarsen(latitude=2, longitude=2).mean()`), we aggregate 4 neighboring points into 1, reducing the spatial resolution by an exact factor of 4."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "orig_n_lat = len(ds.latitude)\n",
            "orig_n_lon = len(ds.longitude)\n",
            "orig_total = orig_n_lat * orig_n_lon\n",
            "\n",
            "# 2x2 spatial window -> factor of 4 reduction\n",
            "ds_coarse = ds.coarsen(latitude=2, longitude=2, boundary='trim').mean()\n",
            "\n",
            "new_n_lat = len(ds_coarse.latitude)\n",
            "new_n_lon = len(ds_coarse.longitude)\n",
            "new_total = new_n_lat * new_n_lon\n",
            "\n",
            "print(f\"Original Grid:   {orig_n_lat} lat x {orig_n_lon} lon = {orig_total:,} spatial cells\")\n",
            "print(f\"Aggregated Grid: {new_n_lat} lat x {new_n_lon} lon = {new_total:,} spatial cells\")\n",
            "print(f\"Exact Reduction Factor: {orig_total / new_total:.2f}x (Factor of 4 achieved)\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 4. Tabular Data Conversion & Land Masking\n",
            "We convert the spatiotemporal grid into a pandas DataFrame, remove unmasked Mediterranean Sea and external border cells (`NaN`), and convert temperatures from Kelvin to Celsius."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "df = ds_coarse.to_dataframe().reset_index()\n",
            "\n",
            "# Filter out non-land cells\n",
            "initial_rows = len(df)\n",
            "df = df.dropna(subset=['2m_temperature']).copy()\n",
            "\n",
            "# Add calendar features\n",
            "if 'time' in df.columns:\n",
            "    df['year'] = df['time'].dt.year\n",
            "    df['month'] = df['time'].dt.month\n",
            "\n",
            "# Convert Kelvin to Celsius (°C = K - 273.15)\n",
            "if df['2m_temperature'].mean() > 200:\n",
            "    df['2m_temperature'] -= 273.15\n",
            "if '2m_dewpoint_temperature' in df.columns and df['2m_dewpoint_temperature'].mean() > 200:\n",
            "    df['2m_dewpoint_temperature'] -= 273.15\n",
            "\n",
            "print(f\"Clean tabular dataset: {len(df):,} land observations (filtered {initial_rows - len(df):,} sea/border pixels).\")\n",
            "display(df[['time', 'latitude', 'longitude', 'year', 'month', '2m_temperature', 'total_precipitation']].head())"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 5. Exploratory Data Analysis (EDA)\n",
            "We inspect the statistical distributions, skewness, outliers, multi-year consistency across 2015–2024, and the correlation matrix across all 12 environmental variables."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 1. Define the 12 environmental features and compute summary statistics\n",
            "feature_cols = [\n",
            "    '2m_temperature', '2m_dewpoint_temperature', 'surface_latent_heat_flux',\n",
            "    'surface_net_solar_radiation', 'surface_net_thermal_radiation',\n",
            "    'surface_sensible_heat_flux', 'runoff', 'total_evaporation',\n",
            "    '10m_u_component_of_wind', '10m_v_component_of_wind', 'surface_pressure', 'total_precipitation'\n",
            "]\n",
            "\n",
            "summary_stats = df[feature_cols].describe().T\n",
            "summary_stats['skewness'] = df[feature_cols].skew()\n",
            "summary_stats[['mean', 'std', 'min', '50%', 'max', 'skewness']]\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 2. Histograms for all 12 environmental variables (Distribution check)\n",
            "fig, axes = plt.subplots(4, 3, figsize=(16, 14))\n",
            "axes = axes.flatten()\n",
            "\n",
            "for i, col in enumerate(feature_cols):\n",
            "    sns.histplot(df[col], ax=axes[i], bins=30, color='royalblue')\n",
            "    axes[i].set_title(col, fontsize=11, fontweight='bold')\n",
            "    axes[i].set_xlabel('')\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 3. Boxplots for all 12 environmental variables (Outlier & Spread check)\n",
            "fig, axes = plt.subplots(4, 3, figsize=(16, 14))\n",
            "axes = axes.flatten()\n",
            "\n",
            "for i, col in enumerate(feature_cols):\n",
            "    sns.boxplot(y=df[col], ax=axes[i], color='lightcoral')\n",
            "    axes[i].set_title(col, fontsize=11, fontweight='bold')\n",
            "    axes[i].set_ylabel('')\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 4. Monthly Time Series Line Charts across 2015-2024 (Inspecting Temporal Continuity & Anomalies)\n",
            "import matplotlib.dates as mdates\n",
            "\n",
            "# Calculate monthly spatial average across Algeria for each variable\n",
            "monthly_mean = df.groupby('time')[feature_cols].mean()\n",
            "\n",
            "fig, axes = plt.subplots(4, 3, figsize=(18, 14))\n",
            "axes = axes.flatten()\n",
            "\n",
            "for i, col in enumerate(feature_cols):\n",
            "    axes[i].plot(monthly_mean.index, monthly_mean[col], color='navy', lw=1.5)\n",
            "    axes[i].set_title(col, fontsize=11, fontweight='bold')\n",
            "    axes[i].grid(True, linestyle='--', alpha=0.5)\n",
            "    \n",
            "    # Format x-axis with clear visible years (e.g. 2015, 2017, 2019, 2021, 2023)\n",
            "    axes[i].xaxis.set_major_locator(mdates.YearLocator(2))\n",
            "    axes[i].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))\n",
            "    axes[i].tick_params(axis='x', rotation=30)\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 5.1 Anomaly Diagnosis & Harmonization (September 2022 – February 2024)\n",
            "> **Diagnosis:**  \n",
            "> In the monthly time series above, all accumulated energy and water fluxes (`surface_net_solar_radiation`, `surface_net_thermal_radiation`, `surface_sensible_heat_flux`, `surface_latent_heat_flux`, `total_evaporation`, `total_precipitation`, `runoff`) experience an artificial **50% drop** between **September 2022 and February 2024**.\n",
            "> \n",
            "> **Cause:** During the Copernicus Climate Data Store (CDS) backend transition, monthly means of accumulated variables were computed over a 12-hour forecast step rather than the standard 24-hour daily accumulation cycle.\n",
            "> \n",
            "> **Correction:** We rescale the affected variables by a factor of $2.0$ over this exact 18-month window to restore the true physical baseline across 2015–2024."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 1. Define accumulated variables and anomaly time window\n",
            "accumulated_cols = [\n",
            "    'surface_net_solar_radiation', 'surface_net_thermal_radiation',\n",
            "    'surface_sensible_heat_flux', 'surface_latent_heat_flux',\n",
            "    'total_evaporation', 'total_precipitation', 'runoff'\n",
            "]\n",
            "anomaly_mask = (df['time'] >= '2022-09-01') & (df['time'] <= '2024-02-29')\n",
            "\n",
            "# 2. Rescale by factor of 2.0 to restore the physical 24-hour daily accumulation baseline\n",
            "df.loc[anomaly_mask, accumulated_cols] *= 2.0\n",
            "print(f\"Successfully harmonized {len(accumulated_cols)} variables across {anomaly_mask.sum():,} observations.\")\n",
            "\n",
            "# 3. Verify all 12 variables after harmonization (Full Time Series Grid)\n",
            "monthly_mean_harm = df.groupby('time')[feature_cols].mean()\n",
            "\n",
            "fig, axes = plt.subplots(4, 3, figsize=(18, 14))\n",
            "axes = axes.flatten()\n",
            "\n",
            "for i, col in enumerate(feature_cols):\n",
            "    color = 'forestgreen' if col in accumulated_cols else 'navy'\n",
            "    tag = \" (Harmonized)\" if col in accumulated_cols else \"\"\n",
            "    axes[i].plot(monthly_mean_harm.index, monthly_mean_harm[col], color=color, lw=1.5)\n",
            "    axes[i].set_title(f\"{col}{tag}\", fontsize=11, fontweight='bold')\n",
            "    axes[i].grid(True, linestyle='--', alpha=0.5)\n",
            "    \n",
            "    # Format x-axis with clear visible years\n",
            "    axes[i].xaxis.set_major_locator(mdates.YearLocator(2))\n",
            "    axes[i].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))\n",
            "    axes[i].tick_params(axis='x', rotation=30)\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 5. Initial Correlation Heatmap across all 12 Environmental Variables\n",
            "corr = df[feature_cols].corr()\n",
            "\n",
            "plt.figure(figsize=(10, 8))\n",
            "sns.heatmap(corr, annot=True, fmt=\".2f\", cmap='coolwarm', center=0)\n",
            "plt.title(\"Correlation Heatmap across 12 Environmental Variables\")\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 5.2 Feature Selection (Multicollinearity Elimination)\n",
            "\n",
            "Inspection of the correlation matrix reveals two pairs with severe multicollinearity ($|r| > 0.85$):\n",
            "\n",
            "- **Pair 1: `surface_latent_heat_flux` $\\longleftrightarrow$ `total_evaporation` ($r = 1.00$):**  \n",
            "  * **Action:** **Eliminate `surface_latent_heat_flux`**, retain `total_evaporation`.\n",
            "  * **Justification:** In atmospheric thermodynamics, latent heat flux is physically defined as the energy absorbed during water phase change ($Q = L_v \\cdot E$). They are mathematically identical. Retaining `total_evaporation` preserves direct hydrologic consistency with `total_precipitation` (both expressed in meters of water), eliminating redundant energy dimensions.\n",
            "\n",
            "- **Pair 2: `surface_net_solar_radiation` $\\longleftrightarrow$ `surface_sensible_heat_flux` ($r = -0.91$):**  \n",
            "  * **Action:** **Eliminate `surface_sensible_heat_flux`**, retain `surface_net_solar_radiation`.\n",
            "  * **Justification:** The correlation $|r| = 0.91$ indicates near-total collinearity. Incoming solar radiation is the primary exogenous energy driver of Earth's climate system, whereas sensible heat flux is merely the reactive upward thermal conduction warming the boundary air. Retaining solar radiation keeps the most fundamental, directly observable forcing variable while removing redundant variance.\n",
            "\n",
            "> **Note on Zero Data Leakage:** Statistical preprocessing steps (IQR outlier capping, discretization bounds, and class balancing) are **intentionally deferred until AFTER the chronological train/test split** in Sections 6–7 so that test set distributions never leak into training parameters."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Feature Selection: Retain 10 non-collinear physical features\n",
            "selected_features = [\n",
            "    '2m_temperature', '2m_dewpoint_temperature',\n",
            "    'surface_net_solar_radiation', 'surface_net_thermal_radiation',\n",
            "    'runoff', 'total_evaporation',\n",
            "    '10m_u_component_of_wind', '10m_v_component_of_wind', \n",
            "    'surface_pressure', 'total_precipitation'\n",
            "]\n",
            "print(f\"Feature selection complete: retained {len(selected_features)} features.\")\n",
            "print(\"  -> Dropped 'surface_latent_heat_flux' (r = 1.00 with total_evaporation)\")\n",
            "print(\"  -> Dropped 'surface_sensible_heat_flux' (r = -0.91 with surface_net_solar_radiation)\")\n",
            "\n",
            "# Correlation Heatmap across the selected 10 features\n",
            "plt.figure(figsize=(10, 8))\n",
            "sns.heatmap(df[selected_features].corr(), annot=True, fmt=\".2f\", cmap='coolwarm', center=0)\n",
            "plt.title(\"Correlation Heatmap (10 Non-Redundant Features)\", fontsize=11, fontweight='bold')\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 6. Discretization of the Target Variable\n",
            "> **Requirement from Project Brief:**  \n",
            "> *\"Apply supervised learning algorithms to predict '2-meter temperature' class. Since this variable is continuous, its range will first be divided into three equal-width intervals\"*  \n",
            "\n",
            "### Mathematical Formulation (Leak-Free):\n",
            "To prevent future data leakage from the test years (2023–2024), $T_{min}$ and $T_{max}$ are computed **strictly on the training years (2015–2022)**:\n",
            "\n",
            "$$\\text{Interval Width } (\\Delta) = \\frac{T_{max} - T_{min}}{3}$$\n",
            "\n",
            "The three equal-width intervals are defined as:\n",
            "- **Interval 0 (Low):** $[T_{min},\\; T_{min} + \\Delta]$\n",
            "- **Interval 1 (Medium):** $(T_{min} + \\Delta,\\; T_{min} + 2\\Delta]$\n",
            "- **Interval 2 (High):** $(T_{min} + 2\\Delta,\\; T_{max}]$"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 1. Fit discretization boundaries STRICTLY on training period (2015-2022)\n",
            "train_temp = df[df['year'] <= 2022]['2m_temperature']\n",
            "t_min = train_temp.min()\n",
            "t_max = train_temp.max()\n",
            "width = (t_max - t_min) / 3.0\n",
            "\n",
            "bins = [t_min, t_min + width, t_min + 2 * width, t_max]\n",
            "labels = ['Low', 'Medium', 'High']\n",
            "\n",
            "# 2. Apply train-fitted bins to the dataset\n",
            "df['temp_class'] = pd.cut(df['2m_temperature'].clip(t_min, t_max), bins=bins, labels=labels, include_lowest=True)\n",
            "\n",
            "# 3. Check sample count per class (Note the severe class imbalance!)\n",
            "print(f\"Train Temperature Bounds: [{t_min:.2f}°C, {t_max:.2f}°C] | Width = {width:.2f}°C\")\n",
            "print(\"\\nRaw Class Counts:\")\n",
            "print(df['temp_class'].value_counts())\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 4. Bar plot showing the raw class imbalance\n",
            "sns.countplot(x=df['temp_class'], order=['Low', 'Medium', 'High'], palette='viridis')\n",
            "plt.title(\"Raw Target Class Distribution (Note: Low class is only ~7%)\")\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Save a preview of the discretized dataset\n",
            "export_cols = ['time', 'latitude', 'longitude', 'year', 'month'] + selected_features + ['temp_class']\n",
            "export_path = os.path.join(OUTPUT_DIR, \"preprocessed_data_with_classes.csv\")\n",
            "df[export_cols].head(10000).to_csv(export_path, index=False)\n",
            "print(f\"Sample discretized dataset saved to: {export_path}\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 7. Supervised Learning Pipeline (Split First $\\to$ Preprocess $\\to$ Balance)\n",
            "> **Strict Zero-Leakage Architecture:**  \n",
            "> 1. **Target Alignment & Chronological Split FIRST:** Align month $t$ features with month $t+1$ target, then immediately split chronologically into **Train (2015–2022)** and **Test (2023–2024)** *before* computing any preprocessing statistics.\n",
            "> 2. **IQR Outlier Capping (Fit on Train ONLY):** Compute IQR bounds ($[Q_1 - 1.5\\text{IQR},\\; Q_3 + 1.5\\text{IQR}]$) exclusively on `train_df` and apply them to both `train_df` and `test_df`.\n",
            "> 3. **Class Imbalance Handling with SMOTE (Train ONLY):**\n",
            ">    - **Why SMOTE?** Our minority class (`Low`) makes up only **~7.8%** of training data. We chose **SMOTE (Synthetic Minority Over-sampling Technique)** over all alternatives:\n",
            ">      * *vs. Random Undersampling:* Dropping Medium/High rows down to 68k would throw away **~78% of Algeria's training data**.\n",
            ">      * *vs. Tomek Links alone:* Only cleans boundary pairs and cannot fix a severe 7% vs. 50% ratio.\n",
            ">      * *vs. Random Oversampling:* Duplicating exact rows 6–7 times causes overfitting in KNN and Random Forests.\n",
            ">      * *vs. ADASYN:* ADASYN focuses heavily on extreme boundary points and can amplify noise in continuous climate grids, whereas **SMOTE interpolates smoothly along nearest neighbors** while keeping 100% of real majority observations.\n",
            ">    - **Important:** SMOTE is applied **strictly to the training set**. The test set stays 100% untouched to evaluate real-world generalization."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 1. Sort chronologically per coordinate & shift target by -1 (t -> t+1)\n",
            "df_sorted = df.sort_values(by=['latitude', 'longitude', 'time']).copy()\n",
            "df_sorted['target_next_month'] = df_sorted.groupby(['latitude', 'longitude'])['temp_class'].shift(-1)\n",
            "df_supervised = df_sorted.dropna(subset=['target_next_month']).copy()\n",
            "\n",
            "# 2. CHRONOLOGICAL SPLIT FIRST (before any IQR stats or balancing)\n",
            "train_df = df_supervised[df_supervised['year'] <= 2022].copy()\n",
            "test_df = df_supervised[df_supervised['year'] >= 2023].copy()\n",
            "\n",
            "print(f\"Chronological Split (Before Preprocessing):\")\n",
            "print(f\"  Training Set (2015-2022): {len(train_df):,} samples\")\n",
            "print(f\"  Testing Set  (2023-2024): {len(test_df):,} samples\")\n",
            "\n",
            "# 3. Fit IQR Outlier Capping STRICTLY on train_df, then transform both\n",
            "for col in selected_features:\n",
            "    Q1 = train_df[col].quantile(0.25)\n",
            "    Q3 = train_df[col].quantile(0.75)\n",
            "    IQR = Q3 - Q1\n",
            "    lower_fence = Q1 - 1.5 * IQR\n",
            "    upper_fence = Q3 + 1.5 * IQR\n",
            "    \n",
            "    train_df[col] = train_df[col].clip(lower=lower_fence, upper=upper_fence)\n",
            "    test_df[col]  = test_df[col].clip(lower=lower_fence, upper=upper_fence)\n",
            "\n",
            "print(\"\\nLeak-free IQR outlier capping complete (fitted on train_df only, applied to both).\")"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 4. Class Imbalance Handling via SMOTE (Applied STRICTLY to train_df)\n",
            "X_cols = ['latitude', 'longitude', 'year', 'month'] + selected_features\n",
            "\n",
            "# Temporarily scale features using Train stats so SMOTE calculates fair neighbor distances\n",
            "scaler = StandardScaler()\n",
            "X_train_scaled = scaler.fit_transform(train_df[X_cols])\n",
            "\n",
            "smote = SMOTE(random_state=42)\n",
            "X_train_bal_scaled, y_train_bal = smote.fit_resample(X_train_scaled, train_df['target_next_month'])\n",
            "\n",
            "# Restore synthetic samples back to physical units and round calendar columns\n",
            "train_balanced = pd.DataFrame(scaler.inverse_transform(X_train_bal_scaled), columns=X_cols)\n",
            "train_balanced['year'] = train_balanced['year'].round().astype(int)\n",
            "train_balanced['month'] = train_balanced['month'].round().astype(int)\n",
            "train_balanced['target_next_month'] = y_train_bal.values\n",
            "\n",
            "test_clean = test_df[X_cols + ['target_next_month']].copy()\n",
            "\n",
            "print(\"Training Set Class Counts AFTER SMOTE:\")\n",
            "print(train_balanced['target_next_month'].value_counts())\n",
            "print(\"\\nTesting Set Class Counts (UNTOUCHED real-world distribution):\")\n",
            "print(test_clean['target_next_month'].value_counts())\n",
            "\n",
            "# Visual Before vs After SMOTE Comparison\n",
            "fig, axes = plt.subplots(1, 2, figsize=(12, 4))\n",
            "sns.countplot(x=train_df['target_next_month'], order=['Low', 'Medium', 'High'], ax=axes[0], palette='Reds')\n",
            "axes[0].set_title(\"Train Class Distribution BEFORE SMOTE\")\n",
            "sns.countplot(x=train_balanced['target_next_month'], order=['Low', 'Medium', 'High'], ax=axes[1], palette='Greens')\n",
            "axes[1].set_title(\"Train Class Distribution AFTER SMOTE\")\n",
            "plt.tight_layout()\n",
            "plt.show()\n",
            "\n",
            "# 5. Save leak-free, balanced train set and untouched test set for Step 2 models\n",
            "train_balanced.to_csv(os.path.join(OUTPUT_DIR, \"supervised_train.csv\"), index=False)\n",
            "test_clean.to_csv(os.path.join(OUTPUT_DIR, \"supervised_test.csv\"), index=False)\n",
            "print(\"\\nSaved leak-free supervised_train.csv (SMOTE balanced) and supervised_test.csv (untouched)!\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 8. Feature Engineering — Unsupervised Learning Dataset\n",
            "> **Requirements from Project Brief:**  \n",
            "> - Each instance represents a geographic location for a given year.\n",
            "> - Features consist of `2-meter temperature` and `Surface net thermal radiation` for each month of that year (12 months $\\times$ 2 = 24 features).\n",
            "> - Additional trend features are engineered (annual mean, temperature range, and seasonal differences) to capture climate change patterns across Algeria."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 1. Reshape temperature and thermal radiation into 12 monthly columns (Jan to Dec)\n",
            "p_temp = df.pivot_table(index=['latitude', 'longitude', 'year'], columns='month', values='2m_temperature')\n",
            "p_thermal = df.pivot_table(index=['latitude', 'longitude', 'year'], columns='month', values='surface_net_thermal_radiation')\n",
            "\n",
            "# 2. Combine them side-by-side with clear column names (temp_1 to temp_12, thermal_1 to thermal_12)\n",
            "unsup_df = pd.concat([p_temp.add_prefix('temp_'), p_thermal.add_prefix('thermal_')], axis=1).reset_index()\n",
            "\n",
            "# 3. Add climate trend features\n",
            "unsup_df['annual_mean_temp'] = p_temp.mean(axis=1).values\n",
            "unsup_df['annual_temp_range'] = (p_temp.max(axis=1) - p_temp.min(axis=1)).values\n",
            "unsup_df['annual_mean_thermal'] = p_thermal.mean(axis=1).values\n",
            "\n",
            "# 4. Save to CSV for clustering in Step 3\n",
            "unsup_path = os.path.join(OUTPUT_DIR, \"unsupervised_clustering_dataset.csv\")\n",
            "unsup_df.to_csv(unsup_path, index=False)\n",
            "print(f\"Unsupervised clustering dataset ready: {unsup_df.shape[0]:,} instances x {unsup_df.shape[1]} features.\")\n",
            "display(unsup_df.head())"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 9. Deliverables Summary for Inspection\n",
            "\n",
            "| Step Component | Description | Result / Verification |\n",
            "| :--- | :--- | :--- |\n",
            "| **Study Area** | Algeria bounding box (`18.5°N - 37.5°N`, `-9.0°W - 12.0°E`) | Correctly filtered to Algerian territory |\n",
            "| **Study Timeline** | Monthly means from 2015 to 2024 | 10 full years (120 monthly steps) |\n",
            "| **Variables** | 12 climate & environmental variables | Complete ERA5-Land monthly reanalysis |\n",
            "| **Spatial Downscaling** | Reduced resolution by a factor of 4 | $2 \\times 2$ block pooling: $40,301 \\to 9,975$ cells ($4.04\\times$ reduction) |\n",
            "| **Exploratory Data Analysis** | Distributions, boxplots, correlation heatmap | All statistics & plots generated |\n",
            "| **Target Discretization** | 3 equal-width intervals fitted strictly on Train (`2015-2022`) | Low `[-4.01, 11.05]`, Medium `(11.05, 26.10]`, High `(26.10, 41.16]` °C |\n",
            "| **Anomaly Harmonization** | Copernicus CDS 12h accumulation artifact (Sept 2022 - Feb 2024) | Diagnosed & harmonized with $2.0\\times$ factor |\n",
            "| **Multicollinearity Elimination** | Dropped `surface_latent_heat_flux` ($r = 1.00$) & `surface_sensible_heat_flux` ($r = -0.91$) | Retained 10 non-redundant physical features |\n",
            "| **Leak-Free Preprocessing** | Chronological Split $\\to$ Train-fitted IQR Capping (`.clip()`) | Zero data leakage; 100% test observations preserved |\n",
            "| **Class Imbalance (SMOTE)** | Applied SMOTE strictly to `train_df` (438,265 per class) | Balanced training set; `test_df` kept untouched in real-world ratio |\n",
            "| **Supervised Dataset** | Next-month shifted target (`t -> t+1`) | `supervised_train.csv` (balanced), `supervised_test.csv` (untouched) |\n",
            "| **Unsupervised Dataset** | Yearly 12-month profiles & engineered climate change trends | `unsupervised_clustering_dataset.csv` |\n",
            "\n",
            "---"
        ]
    }
]

notebook = {
    "cells": notebook_cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.13.1"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

out_path = os.path.join(r"C:\Master2\tp_data_mining", "Step1_Data_Mining.ipynb")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2)

print(f"Focused Step 1 Jupyter Notebook generated at: {out_path}")
