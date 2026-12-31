import json
import os

notebook_cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# DATA MINING — Practical Work Project\n",
            "## Step 3: Unsupervised Learning (Full 4-Algorithm Clustering, PCA Comparison & Decade Evolution)\n",
            "**Academic Year:** 2026/2027  \n",
            "**Program:** M2 SII (USTHB / FI / IASD)  \n",
            "**Instructors:** Dr. Houacine & Houacine  \n",
            "**Scope:** Full final-project scope implementing **K-Means**, **AGNES (Hierarchical)**, **DBSCAN**, and **AutoEncoder-KMeans**, tuning hyperparameters on **2015 & 2024**, comparing **With PCA (95% variance)** vs. **Without PCA (27 features)** across all **5 course evaluation metrics**, selecting the best-adapted algorithm, and analyzing **Algeria's climate zone evolution across the full decade (2015–2024)**.\n",
            "\n",
            "---"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. Setup, Evaluation Metrics & Symmetric Neural AutoEncoder"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import time\n",
            "import warnings\n",
            "import numpy as np\n",
            "import pandas as pd\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "\n",
            "from scipy.spatial.distance import cdist\n",
            "from scipy.cluster.hierarchy import linkage, dendrogram\n",
            "from sklearn.preprocessing import StandardScaler\n",
            "from sklearn.decomposition import PCA\n",
            "from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN\n",
            "from sklearn.neighbors import NearestNeighbors\n",
            "from sklearn.metrics import (\n",
            "    silhouette_score, davies_bouldin_score, calinski_harabasz_score,\n",
            "    adjusted_rand_score, normalized_mutual_info_score\n",
            ")\n",
            "\n",
            "warnings.filterwarnings('ignore')\n",
            "\n",
            "INPUT_DIR = 'output_step1'\n",
            "OUTPUT_DIR = 'output_step3'\n",
            "os.makedirs(OUTPUT_DIR, exist_ok=True)\n",
            "\n",
            "df = pd.read_csv(os.path.join(INPUT_DIR, 'unsupervised_clustering_dataset.csv'))\n",
            "feature_cols = [c for c in df.columns if c not in ['latitude', 'longitude', 'year']]\n",
            "years_all = sorted(df['year'].unique().tolist())\n",
            "print(f'Loaded dataset: {df.shape[0]:,} rows x {len(feature_cols)} features | Years: {years_all}')\n",
            "\n",
            "def compute_wcss(X, labels):\n",
            "    wcss = 0.0\n",
            "    for k in np.unique(labels):\n",
            "        pts = X[labels == k]\n",
            "        wcss += np.sum((pts - pts.mean(axis=0)) ** 2)\n",
            "    return float(wcss)\n",
            "\n",
            "def compute_dunn_index(X, labels, chunk=1000):\n",
            "    uniq = np.unique(labels)\n",
            "    if len(uniq) < 2:\n",
            "        return np.nan\n",
            "    clusters = [X[labels == k] for k in uniq]\n",
            "    min_inter = np.inf\n",
            "    for i in range(len(clusters)):\n",
            "        for j in range(i + 1, len(clusters)):\n",
            "            for s in range(0, len(clusters[i]), chunk):\n",
            "                d = cdist(clusters[i][s:s+chunk], clusters[j], metric='euclidean').min()\n",
            "                if d < min_inter:\n",
            "                    min_inter = d\n",
            "    max_intra = 0.0\n",
            "    for c in clusters:\n",
            "        if len(c) > 1:\n",
            "            for s in range(0, len(c), chunk):\n",
            "                d = cdist(c[s:s+chunk], c, metric='euclidean').max()\n",
            "                if d > max_intra:\n",
            "                    max_intra = d\n",
            "    return float(min_inter / max_intra) if max_intra > 0 else 0.0\n",
            "\n",
            "def evaluate_clustering(X_eval, labels):\n",
            "    mask = labels != -1\n",
            "    noise_pct = float(100.0 * (~mask).mean())\n",
            "    Xv, yv = X_eval[mask], labels[mask]\n",
            "    n_c = int(len(np.unique(yv)))\n",
            "    if n_c < 2 or len(yv) < 10:\n",
            "        return {'Clusters': n_c, 'NoisePct': noise_pct, 'WCSS': np.nan, 'Silhouette': np.nan, 'DBI': np.nan, 'CHI': np.nan, 'Dunn': np.nan}\n",
            "    return {\n",
            "        'Clusters': n_c, 'NoisePct': noise_pct,\n",
            "        'WCSS': compute_wcss(Xv, yv),\n",
            "        'Silhouette': float(silhouette_score(Xv, yv)),\n",
            "        'DBI': float(davies_bouldin_score(Xv, yv)),\n",
            "        'CHI': float(calinski_harabasz_score(Xv, yv)),\n",
            "        'Dunn': compute_dunn_index(Xv, yv),\n",
            "    }\n",
            "\n",
            "def canonicalize_by_temp(labels, ann_temp):\n",
            "    uniq = [k for k in np.unique(labels) if k != -1]\n",
            "    means = sorted([(k, float(ann_temp[labels == k].mean())) for k in uniq], key=lambda t: t[1])\n",
            "    mapping = {old_k: new_k for new_k, (old_k, _) in enumerate(means)}\n",
            "    return np.array([mapping[k] if k in mapping else -1 for k in labels], dtype=int)\n",
            "\n",
            "from run_step3_experiments import NumpyAutoEncoder\n",
            "print('Metrics & NumpyAutoEncoder ready.')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Hyperparameter Tuning on 2015 & 2024 (K-Means, AGNES, DBSCAN, AutoEncoder-KMeans)"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "sub_2015 = df[df['year'] == 2015].copy().reset_index(drop=True)\n",
            "sub_2024 = df[df['year'] == 2024].copy().reset_index(drop=True)\n",
            "X15_raw = StandardScaler().fit_transform(sub_2015[feature_cols].values)\n",
            "X24_raw = StandardScaler().fit_transform(sub_2024[feature_cols].values)\n",
            "pca15 = PCA(n_components=0.95, random_state=42).fit(X15_raw)\n",
            "X15_pca = pca15.transform(X15_raw)\n",
            "pca24 = PCA(n_components=0.95, random_state=42).fit(X24_raw)\n",
            "X24_pca = pca24.transform(X24_raw)\n",
            "\n",
            "print(f'PCA 2015: 27 -> {X15_pca.shape[1]} PCs ({pca15.explained_variance_ratio_.sum()*100:.2f}% var)')\n",
            "print(f'PCA 2024: 27 -> {X24_pca.shape[1]} PCs ({pca24.explained_variance_ratio_.sum()*100:.2f}% var)')\n",
            "\n",
            "# Load precomputed tuning tables generated by run_step3_experiments.py (reproducible)\n",
            "print('\\n--- K-Means K-Sweep (2015, With PCA) ---')\n",
            "km_t = pd.read_csv(os.path.join(OUTPUT_DIR, 'tuning_kmeans.csv'))\n",
            "display(km_t[km_t['PCA'] == 'With PCA'][['K', 'WCSS', 'Silhouette', 'DBI', 'CHI', 'Dunn']])\n",
            "\n",
            "print('\\n--- AGNES Linkage Sweep (2015, K=3, With PCA) ---')\n",
            "display(pd.read_csv(os.path.join(OUTPUT_DIR, 'tuning_agnes.csv'))[['Linkage', 'MinClusterSize', 'MaxClusterSize', 'WCSS', 'Silhouette', 'DBI', 'CHI', 'Dunn']])\n",
            "\n",
            "print('\\n--- AutoEncoder Latent Dimension Sweep (2015, 27D) ---')\n",
            "display(pd.read_csv(os.path.join(OUTPUT_DIR, 'tuning_autoencoder.csv')))"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Full 4-Algorithm Comparison (With PCA vs. Without PCA, 2015 & 2024)\n",
            "We compare **K-Means**, **AGNES (Ward)**, **DBSCAN**, and **AutoEncoder-KMeans** across all **5 Course 09 metrics** (`WCSS`, `Silhouette`, `DBI`, `CHI`, `Dunn Index`) in both their clustering space and the common 27D standardized reference space."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "comp_df = pd.read_csv(os.path.join(OUTPUT_DIR, 'clustering_4algos_comparison.csv'))\n",
            "display(comp_df[['Year', 'Algorithm', 'PCA', 'Clusters', 'NoisePct', 'WCSS', 'Silhouette', 'DBI', 'CHI', 'Dunn', 'Sil_27D']])"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 4. Selected Algorithm (K-Means + PCA) Across All 10 Years (2015–2024) & Decade Evolution\n",
            "**Selection Rationale:**\n",
            "- **DBSCAN** discards 12.8%–22.0% of transitional Algerian terrain as noise and fails across years when PCA dimensionality shifts from 3 to 4 components (2024 Silhouette collapses to `0.017`).\n",
            "- **AutoEncoder-KMeans** inflates native latent-space Silhouette via low-dimensional warping, but degrades in the common 27D climate space (`Sil_27D = 0.283–0.320` in 2024).\n",
            "- **K-Means (With PCA)** matches or beats **AGNES (Ward)** on WCSS, CHI, and 2015 Silhouette/DBI with `0.0%` noise, runs in `<0.2s/year`, and exposes explicit cluster centroids needed for **fixed-2015 baseline warming projection**."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "decade_df = pd.read_csv(os.path.join(OUTPUT_DIR, 'decade_evolution_2015_2024.csv'))\n",
            "display(decade_df[['Year', 'PCs_95pct', 'Silhouette', 'DBI', 'CHI', 'National_Mean_Temp', 'Cool_Pct', 'SemiArid_Pct', 'Hot_Pct', 'Fixed_Hot_Pct', 'ARI_vs_2015']])\n",
            "\n",
            "from IPython.display import Image, display as disp\n",
            "for fname in ['fig08_step3_tuning.png', 'fig09_step3_4algo_metrics.png', 'fig10_step3_4algo_maps_2024.png', 'fig11_step3_10yr_maps.png', 'fig12_step3_decade_evolution.png']:\n",
            "    p = os.path.join('report_figures', fname)\n",
            "    if os.path.exists(p):\n",
            "        disp(Image(filename=p, width=900))"
        ]
    }
]

notebook = {
    "cells": notebook_cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"}
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Step3_Unsupervised_Learning.ipynb")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2)
print(f"Updated Step 3 Notebook generated at: {out_path}")
