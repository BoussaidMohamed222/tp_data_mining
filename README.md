# USTHB M2 SII — Data Mining Practical Work Project (2026/2027)

**Institution:** USTHB / Faculty of Computer Science (FI) / IASD  
**Course:** Data Mining (Master 2 SII)  
**Instructors:** Dr. Houacine & Houacine  
**Topic:** End-to-End Climate Data Mining Over Algeria (ERA5-Land Monthly Reanalysis, 2015–2024)

---

## Project Overview

This repository contains the complete, reproducible implementation and final report ([report.pdf](report.pdf)) for the three-phase climate data mining project over Algeria (`[18.5°N–37.5°N, 9.0°W–12.0°E]`, 2015–2024):

### Step 1: Data Analysis, Preprocessing & Feature Engineering
- **Data Acquisition:** Copernicus ERA5-Land monthly averaged reanalysis (`12` meteorological & radiative variables across `120` months, 2015–2024) via `download_data.py`.
- **Spatial Downscaling (4×):** $2 \times 2$ block spatial averaging reduces the grid from `191 × 211 = 40,301` cells to `95 × 105 = 9,975` cells (`4.04×` reduction), yielding `1,109,160` valid land observations (`9,243` land cells/month).
- **CDS Anomaly Harmonization:** Diagnosed and corrected the 50% step drop across all 7 accumulated fluxes between September 2022 and February 2024 (`×2.0` rescaling).
- **Multicollinearity Pruning:** Dropped `surface_latent_heat_flux` ($r = 1.00$ with `total_evaporation`) and `surface_sensible_heat_flux` ($r = -0.92$ with `surface_net_solar_radiation`), retaining 10 non-redundant physical predictors + spatiotemporal features.
- **Zero-Leakage Pipeline:** Chronological split first (`2015–2022` train: `887,328` rows; `2023–2024` untouched test: `212,589` rows), followed by train-fitted equal-width target discretization (`Low`, `Medium`, `High`), train-fitted IQR winsorization, and a 4-regime resampling ablation selecting **Controlled SMOTE (+20%)**.
- **Unsupervised Profiles:** Pivoted monthly temperature and net thermal radiation plus annual trend descriptors into `92,430 × 27` yearly climate profiles.

### Step 2: Supervised Learning, Bayesian Tuning & Ensemble Evaluation
- **Subsample Scaling Study:** Quantified diminishing returns on KNN and RBF-SVM (`n = 3k` to `25k`), locking `n = 10,000` (`0.94%` of training rows) as the efficiency knee.
- **Bayesian Optimization (Optuna TPE):** 15-trial 3-fold CV tuning (`f1_macro`) for KNN, SVM, Random Forest, and AdaBoost.
- **Repeated Stratified Subsampling (`mean ± std`):** Evaluated `10 × 10k` independent draws for KNN and SVM, `5` independent draws for AdaBoost, Random Forest, Hard Voting, and Soft Voting, plus a full-train Random Forest reference on all `212,589` untouched 2023–2024 test observations:

| Model | Protocol | Accuracy | Macro Precision | Macro Recall | Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **AdaBoost** | 5 × 80k | 91.41% ± 0.38% | 0.7898 ± 0.0059 | **0.9073 ± 0.0078** | **0.8276 ± 0.0047** |
| **Random Forest** | 5 × 80k | **92.28% ± 0.11%** | **0.7975 ± 0.0019** | 0.8749 ± 0.0026 | 0.8265 ± 0.0018 |
| **Soft Voting** | 5 × 10k | 90.61% ± 0.29% | 0.7768 ± 0.0056 | 0.8939 ± 0.0057 | 0.8132 ± 0.0045 |
| **Hard Voting** | 5 × 10k | 90.49% ± 0.28% | 0.7748 ± 0.0054 | 0.8961 ± 0.0050 | 0.8118 ± 0.0048 |
| **KNN** | 10 × 10k | 87.94% ± 0.42% | 0.7458 ± 0.0058 | 0.8757 ± 0.0065 | 0.7817 ± 0.0067 |
| **SVM (RBF)** | 10 × 10k | 87.40% ± 0.93% | 0.7423 ± 0.0092 | 0.8759 ± 0.0086 | 0.7775 ± 0.0098 |

### Step 3: Unsupervised Learning (4 Algorithms, PCA & Decade Evolution)
- **Full 4-Algorithm Benchmark:** Tuned and compared **K-Means**, **AGNES (Ward/Complete/Average/Single)**, **DBSCAN**, and **AutoEncoder-KMeans** (`z = 4`) on `2015` and `2024`, both **With PCA (95% variance)** and **Without PCA (27D)**, across all 5 evaluation metrics (`WCSS`, `Silhouette`, `DBI`, `CHI`, `Dunn Index`) plus common-27D Silhouette (`Sil_27D`).
- **Decade Evolution (`2015–2024`):** Applied the selected **K-Means + PCA (`K = 3`)** model across all 10 years, capturing a **+1.06°C/decade** warming trend (`23.17°C → 24.56°C`) and a +12.6 percentage point expansion of the Hot Hyper-Arid Sahara zone (`40.9% → 53.5%` under fixed-2015 reference centroids, with `14.8%` of grid cells shifting hotter and `0.0%` shifting cooler).

---

## Repository Structure

```text
tp_data_mining/
├── report.pdf                         # Final project report (14 main pages + 2-page appendix)
├── generate_report.py                 # Reproducible ReportLab PDF generator
├── download_data.py                   # Copernicus CDS ERA5-Land downloader (2015–2024)
├── run_step1_step2_experiments.py     # End-to-end Step 1 & Step 2 experiment & figure runner
├── run_step3_experiments.py           # Full 4-algorithm Step 3 & 10-year decade evolution runner
├── Step1_Data_Mining.ipynb            # Step 1 notebook (EDA, anomaly fix, preprocessing)
├── Step2_Supervised_Learning.ipynb    # Step 2 notebook (resampling, Optuna, repeated subsampling)
├── Step3_Unsupervised_Learning.ipynb  # Step 3 notebook (4 algorithms, PCA, 10-year evolution)
├── output_step1/                      # Summary statistics & exploratory figures
├── output_step2/                      # Supervised metrics, Optuna trials & ablation tables
├── output_step3/                      # 4-algorithm tuning, comparison & 10-year evolution tables
└── report_figures/                    # Publication-grade 300-DPI figures embedded in report.pdf
```

> **Note:** Raw NetCDF archives (`data/*.nc`) and large intermediate CSVs (`>100 MB`) are excluded via `.gitignore`. Place `data/era5_land_algeria_2015_2024.nc` via `python download_data.py` to re-run from raw data.

---

## How to Reproduce

```bash
pip install numpy pandas xarray netCDF4 h5netcdf matplotlib seaborn scikit-learn imbalanced-learn optuna scipy reportlab cdsapi jupyter
python download_data.py
python run_step1_step2_experiments.py
python run_step3_experiments.py
python generate_report.py
```

---

## References
1. **Muñoz-Sabater, J., et al. (2021).** *ERA5-Land: A state-of-the-art global reanalysis dataset for land applications.* Earth System Science Data, 13(9), 4349–4383.
2. **Copernicus Climate Change Service (C3S) (2024).** *ERA5-Land monthly averaged data from 1950 to present.*
3. **Breiman, L. (2001).** *Random Forests.* Machine Learning, 45(1), 5–32.
4. **Chawla, N. V., et al. (2002).** *SMOTE: Synthetic Minority Over-sampling Technique.* JAIR, 16, 321–357.
5. **Pedregosa, F., et al. (2011).** *Scikit-learn: Machine Learning in Python.* JMLR, 12, 2825–2830.
6. **Schubert, E., et al. (2017).** *DBSCAN Revisited, Revisited.* ACM Transactions on Database Systems, 42(3), 1–21.
7. **Akiba, T., et al. (2019).** *Optuna: A Next-generation Hyperparameter Optimization Framework.* ACM SIGKDD, 2623–2631.
