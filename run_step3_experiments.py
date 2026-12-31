"""
Comprehensive Step 3 Experimental Suite (Full Project Scope)
Master 2 SII Data Mining Project (USTHB, 2026/2027)

Covers all official brief requirements and professor directives (Dec 12 & Dec 21 posts):
  - All 4 clustering algorithms: K-Means, AGNES (hierarchical), DBSCAN, AutoEncoder-KMeans
  - Hyperparameter tuning on 2015 & 2024 (K selection, AGNES linkages + dendrogram,
    DBSCAN k-distance + (eps, min_samples) sweep, AutoEncoder latent dim + loss convergence)
  - Full 4-algorithm comparison: With PCA (95% var) vs Without PCA (27D) on 2015 & 2024
  - All 5 Course 09 metrics (WCSS, Silhouette, DBI, CHI, Dunn Index) evaluated in BOTH
    clustering space AND common 27D standardized space
  - Best-adapted algorithm applied across ALL 10 years (2015-2024)
  - Decade climate evolution analysis: 10-year small-multiples maps, zone area shares,
    temperature warming trends, ARI/NMI stability, 2015->2024 transition matrix,
    spatial change map, and fixed-2015-centroid absolute warming projection.
"""

import os
import json
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns

from scipy.spatial.distance import cdist
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score, calinski_harabasz_score,
    adjusted_rand_score, normalized_mutual_info_score
)

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IN_DIR   = os.path.join(BASE_DIR, "output_step1")
OUT3_DIR = os.path.join(BASE_DIR, "output_step3")
FIG_DIR  = os.path.join(BASE_DIR, "report_figures")
os.makedirs(OUT3_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

PALETTE = {
    "navy":   "#1B365D",
    "teal":   "#0D7377",
    "amber":  "#D97706",
    "coral":  "#C84B31",
    "slate":  "#4A5568",
    "steel":  "#3B82F6",
    "sage":   "#2E7D32",
    "purple": "#6D28D9",
}
# Climate zone palette: 0=Cool North (blue/teal), 1=Semi-Arid Plateaus (amber), 2=Hot Sahara (coral/red)
ZONE_COLORS = ["#2563EB", "#EAB308", "#DC2626"]
ZONE_NAMES  = ["Cool / Mediterranean North", "Semi-Arid / High Plateaus", "Hot Hyper-Arid Sahara"]
ZONE_SHORT  = ["Cool North", "Semi-Arid", "Hot Sahara"]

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


# =============================================================================
# EVALUATION METRICS (All 5 Course 09 Metrics)
# =============================================================================
def compute_wcss(X, labels):
    wcss = 0.0
    for k in np.unique(labels):
        pts = X[labels == k]
        centroid = pts.mean(axis=0)
        wcss += np.sum((pts - centroid) ** 2)
    return float(wcss)


def compute_dunn_index(X, labels, chunk=1000):
    uniq = np.unique(labels)
    if len(uniq) < 2:
        return np.nan
    clusters = [X[labels == k] for k in uniq]
    min_inter = np.inf
    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):
            # Chunked to stay fast & memory-safe
            ci, cj = clusters[i], clusters[j]
            for s in range(0, len(ci), chunk):
                d = cdist(ci[s:s + chunk], cj, metric="euclidean").min()
                if d < min_inter:
                    min_inter = d
    max_intra = 0.0
    for c in clusters:
        if len(c) > 1:
            for s in range(0, len(c), chunk):
                d = cdist(c[s:s + chunk], c, metric="euclidean").max()
                if d > max_intra:
                    max_intra = d
    return float(min_inter / max_intra) if max_intra > 0 else 0.0


def evaluate_clustering(X_eval, labels):
    """Compute all 5 Course 09 metrics; excludes noise (-1) if DBSCAN labels exist."""
    mask = labels != -1
    noise_pct = float(100.0 * (~mask).mean())
    X_v = X_eval[mask]
    y_v = labels[mask]
    uniq = np.unique(y_v)
    n_clusters = int(len(uniq))
    if n_clusters < 2 or len(y_v) < 10:
        return {
            "n_clusters": n_clusters, "noise_pct": noise_pct,
            "WCSS": np.nan, "Silhouette": np.nan, "DBI": np.nan, "CHI": np.nan, "Dunn": np.nan
        }
    return {
        "n_clusters": n_clusters,
        "noise_pct": noise_pct,
        "WCSS": compute_wcss(X_v, y_v),
        "Silhouette": float(silhouette_score(X_v, y_v)),
        "DBI": float(davies_bouldin_score(X_v, y_v)),
        "CHI": float(calinski_harabasz_score(X_v, y_v)),
        "Dunn": compute_dunn_index(X_v, y_v),
    }


def canonicalize_labels_by_temp(labels, annual_temp):
    """Order cluster IDs 0, 1, ..., K-1 strictly by ascending mean annual_mean_temp."""
    uniq = [k for k in np.unique(labels) if k != -1]
    means = [(k, float(annual_temp[labels == k].mean())) for k in uniq]
    means.sort(key=lambda t: t[1])
    mapping = {old_k: new_k for new_k, (old_k, _) in enumerate(means)}
    out = np.array([mapping[k] if k in mapping else -1 for k in labels], dtype=int)
    return out


# =============================================================================
# DEEP SYMMETRIC AUTOENCODER (Pure Vectorized NumPy + Adam + ReLU + MSE)
# =============================================================================
class NumpyAutoEncoder:
    """
    Symmetric multilayer neural Autoencoder with ReLU hidden layers,
    linear bottleneck latent space Z, MSE + L2 loss, and Adam optimization.
    Architecture: D -> h1 -> h2 -> latent_dim -> h2 -> h1 -> D (or D -> h1 -> latent_dim -> h1 -> D).
    """
    def __init__(self, input_dim, hidden_dims, latent_dim, lr=1e-2, l2=1e-4, epochs=120, batch_size=256, seed=42):
        self.dims = [input_dim] + list(hidden_dims) + [latent_dim] + list(reversed(hidden_dims)) + [input_dim]
        self.enc_layers = len(hidden_dims) + 1  # index of bottleneck layer activation
        self.lr = lr
        self.l2 = l2
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.W = []
        self.b = []
        self.loss_history = []
        self._init_weights()

    def _init_weights(self):
        rng = np.random.default_rng(self.seed)
        self.W, self.b = [], []
        for i in range(len(self.dims) - 1):
            fan_in, fan_out = self.dims[i], self.dims[i + 1]
            # He init for ReLU layers, Xavier for linear bottleneck/output
            is_linear = (i == self.enc_layers - 1) or (i == len(self.dims) - 2)
            scale = np.sqrt(1.0 / fan_in) if is_linear else np.sqrt(2.0 / fan_in)
            self.W.append(rng.normal(0.0, scale, size=(fan_in, fan_out)).astype(np.float64))
            self.b.append(np.zeros((1, fan_out), dtype=np.float64))

    def _forward(self, X):
        acts = [X]
        pre = []
        n_layers = len(self.W)
        for i in range(n_layers):
            z = acts[-1] @ self.W[i] + self.b[i]
            pre.append(z)
            # Linear at bottleneck and final reconstruction layer; ReLU elsewhere
            if i == self.enc_layers - 1 or i == n_layers - 1:
                a = z
            else:
                a = np.maximum(0.0, z)
            acts.append(a)
        return acts, pre

    def fit(self, X):
        rng = np.random.default_rng(self.seed)
        N = X.shape[0]
        n_layers = len(self.W)
        mW = [np.zeros_like(w) for w in self.W]
        vW = [np.zeros_like(w) for w in self.W]
        mb = [np.zeros_like(b) for b in self.b]
        vb = [np.zeros_like(b) for b in self.b]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        self.loss_history = []

        for ep in range(self.epochs):
            perm = rng.permutation(N)
            X_shuf = X[perm]
            for start in range(0, N, self.batch_size):
                xb = X_shuf[start:start + self.batch_size]
                bs = xb.shape[0]
                acts, pre = self._forward(xb)
                # MSE loss gradient w.r.t output
                delta = (2.0 / (bs * xb.shape[1])) * (acts[-1] - xb)
                step += 1
                lr_t = self.lr * (0.5 * (1.0 + np.cos(np.pi * ep / self.epochs)))
                lr_t = max(lr_t, self.lr * 0.05)

                for i in range(n_layers - 1, -1, -1):
                    dW = acts[i].T @ delta + self.l2 * self.W[i]
                    db = np.sum(delta, axis=0, keepdims=True)
                    if i > 0:
                        delta = delta @ self.W[i].T
                        if (i - 1) != (self.enc_layers - 1):
                            delta = delta * (pre[i - 1] > 0.0)
                    # Adam update
                    mW[i] = beta1 * mW[i] + (1.0 - beta1) * dW
                    vW[i] = beta2 * vW[i] + (1.0 - beta2) * (dW ** 2)
                    mb[i] = beta1 * mb[i] + (1.0 - beta1) * db
                    vb[i] = beta2 * vb[i] + (1.0 - beta2) * (db ** 2)
                    mW_h = mW[i] / (1.0 - beta1 ** step)
                    vW_h = vW[i] / (1.0 - beta2 ** step)
                    mb_h = mb[i] / (1.0 - beta1 ** step)
                    vb_h = vb[i] / (1.0 - beta2 ** step)
                    self.W[i] -= lr_t * mW_h / (np.sqrt(vW_h) + eps)
                    self.b[i] -= lr_t * mb_h / (np.sqrt(vb_h) + eps)

            # Full-dataset MSE at end of epoch
            acts_full, _ = self._forward(X)
            mse = float(np.mean((acts_full[-1] - X) ** 2))
            self.loss_history.append(mse)
        return self

    def encode(self, X):
        acts, _ = self._forward(X)
        return acts[self.enc_layers]

    def reconstruct(self, X):
        acts, _ = self._forward(X)
        return acts[-1]


def main():
    t0_all = time.time()
    summary = {}

    df = pd.read_csv(os.path.join(IN_DIR, "unsupervised_clustering_dataset.csv"))
    feature_cols = [c for c in df.columns if c not in ["latitude", "longitude", "year"]]
    years_all = sorted(df["year"].unique().tolist())
    print(f"Loaded unsupervised dataset: {df.shape[0]:,} rows x {len(feature_cols)} features | Years: {years_all}")

    # =========================================================================
    # PART 1: HYPERPARAMETER TUNING ON 2015 & 2024 FOR ALL 4 ALGORITHMS
    # =========================================================================
    print("\n=== [STEP 3A] Hyperparameter Tuning on 2015 & 2024 ===")
    sub_2015 = df[df["year"] == 2015].copy().reset_index(drop=True)
    sub_2024 = df[df["year"] == 2024].copy().reset_index(drop=True)

    X15_raw = StandardScaler().fit_transform(sub_2015[feature_cols].values)
    X24_raw = StandardScaler().fit_transform(sub_2024[feature_cols].values)

    pca15 = PCA(n_components=0.95, random_state=42).fit(X15_raw)
    X15_pca = pca15.transform(X15_raw)
    pca24 = PCA(n_components=0.95, random_state=42).fit(X24_raw)
    X24_pca = pca24.transform(X24_raw)

    summary["pca_info"] = {
        "2015": {"n_components": int(X15_pca.shape[1]), "explained_var_pct": [round(float(v * 100), 2) for v in pca15.explained_variance_ratio_], "total_pct": round(float(pca15.explained_variance_ratio_.sum() * 100), 2)},
        "2024": {"n_components": int(X24_pca.shape[1]), "explained_var_pct": [round(float(v * 100), 2) for v in pca24.explained_variance_ratio_], "total_pct": round(float(pca24.explained_variance_ratio_.sum() * 100), 2)},
    }
    print(f"  PCA 2015: {X15_pca.shape[1]} PCs ({summary['pca_info']['2015']['total_pct']}%) | 2024: {X24_pca.shape[1]} PCs ({summary['pca_info']['2024']['total_pct']}%)")

    # 1A. K-Means K-sweep (K=2..7 on 2015 With PCA & Without PCA)
    k_vals = [2, 3, 4, 5, 6, 7]
    km_tune_rows = []
    for k in k_vals:
        for mode, X_in in [("Without PCA", X15_raw), ("With PCA", X15_pca)]:
            lbl = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X_in)
            ev = evaluate_clustering(X_in, lbl)
            km_tune_rows.append({"K": k, "PCA": mode, **ev})
    km_tune_df = pd.DataFrame(km_tune_rows)
    km_tune_df.to_csv(os.path.join(OUT3_DIR, "tuning_kmeans.csv"), index=False)
    print("  K-Means K-sweep done.")

    # 1B. AGNES Linkage sweep (ward, complete, average, single at K=3 on 2015 With PCA)
    agnes_tune_rows = []
    for link in ["ward", "complete", "average", "single"]:
        lbl = AgglomerativeClustering(n_clusters=3, linkage=link).fit_predict(X15_pca)
        ev = evaluate_clustering(X15_pca, lbl)
        sizes = [int((lbl == c).sum()) for c in np.unique(lbl)]
        agnes_tune_rows.append({"Linkage": link, "MinClusterSize": min(sizes), "MaxClusterSize": max(sizes), **ev})
    agnes_tune_df = pd.DataFrame(agnes_tune_rows)
    agnes_tune_df.to_csv(os.path.join(OUT3_DIR, "tuning_agnes.csv"), index=False)
    print("  AGNES linkage sweep:")
    print(agnes_tune_df[["Linkage", "Silhouette", "DBI", "CHI", "MinClusterSize", "MaxClusterSize"]].to_string(index=False))

    # 1C. DBSCAN k-distance curve & (eps, min_samples) tuning sweep on 2015 & 2024 (Without PCA & With PCA)
    print("  Tuning DBSCAN via k-distance curve & grid sweep...")
    dbscan_tune_rows = []
    best_dbscan_cfg = {}

    # Compute k-distance (k=15) for plotting on 2015 PCA & 2015 Raw
    nn_pca = NearestNeighbors(n_neighbors=15).fit(X15_pca)
    kdist_pca = np.sort(nn_pca.kneighbors(X15_pca)[0][:, -1])
    nn_raw = NearestNeighbors(n_neighbors=15).fit(X15_raw)
    kdist_raw = np.sort(nn_raw.kneighbors(X15_raw)[0][:, -1])

    # Sweep quantiles of k-distance to locate natural density separation thresholds
    for mode, X15_in, X24_in, kdist_ref in [
        ("Without PCA", X15_raw, X24_raw, kdist_raw),
        ("With PCA",    X15_pca, X24_pca, kdist_pca),
    ]:
        # Candidate epsilons spanning tight-to-medium density regimes
        eps_candidates = sorted(set([round(float(np.quantile(kdist_ref, q)), 3) for q in [0.25, 0.40, 0.55, 0.70, 0.80, 0.88, 0.93, 0.97]]))
        ms_candidates = [10, 20, 35, 50]
        best_score = -999.0
        best_pair = (eps_candidates[len(eps_candidates)//2], 20)

        for eps in eps_candidates:
            for ms in ms_candidates:
                lbl = DBSCAN(eps=eps, min_samples=ms, n_jobs=-1).fit_predict(X15_in)
                ev = evaluate_clustering(X15_in, lbl)
                # Track non-noise cluster size distribution (penalize trivial 1-giant-cluster + tiny 15-pt sliver)
                non_noise = lbl[lbl != -1]
                if ev["n_clusters"] >= 2:
                    counts = sorted(pd.Series(non_noise).value_counts().values, reverse=True)
                    second_share = counts[1] / len(lbl)
                else:
                    second_share = 0.0
                row = {"PCA": mode, "eps": eps, "min_samples": ms, "second_cluster_pct": round(100.0 * second_share, 2), **ev}
                dbscan_tune_rows.append(row)

                # Prefer configs with 2-8 clusters, <35% noise, meaningful 2nd cluster (>=2%), highest Silhouette
                if (2 <= ev["n_clusters"] <= 10) and (ev["noise_pct"] <= 35.0) and (second_share >= 0.02):
                    if not np.isnan(ev["Silhouette"]) and ev["Silhouette"] > best_score:
                        best_score = ev["Silhouette"]
                        best_pair = (eps, ms)

        # Fallback if continuous climate grid had no >=2% second cluster under strict filter
        if best_score == -999.0:
            valid_rows = [r for r in dbscan_tune_rows if r["PCA"] == mode and r["n_clusters"] >= 2 and r["noise_pct"] <= 50.0 and not np.isnan(r["Silhouette"])]
            if valid_rows:
                best_r = max(valid_rows, key=lambda r: (r["second_cluster_pct"] >= 0.5, r["Silhouette"]))
                best_pair = (best_r["eps"], best_r["min_samples"])
                best_score = best_r["Silhouette"]

        best_dbscan_cfg[mode] = {"eps": best_pair[0], "min_samples": best_pair[1], "tune_sil_2015": round(best_score, 4)}
        print(f"    DBSCAN ({mode:11s}) selected: eps={best_pair[0]}, min_samples={best_pair[1]} (2015 Sil={best_score:.4f})")

    dbscan_tune_df = pd.DataFrame(dbscan_tune_rows)
    dbscan_tune_df.to_csv(os.path.join(OUT3_DIR, "tuning_dbscan.csv"), index=False)
    summary["best_dbscan_cfg"] = best_dbscan_cfg

    # 1D. AutoEncoder-KMeans latent dimension sweep (z in {2, 3, 4, 6} on 2015 Raw 27D)
    print("  Tuning AutoEncoder-KMeans latent dimension z in {2, 3, 4, 6} on 2015 (27D)...")
    ae_tune_rows = []
    ae_loss_curves = {}
    for z_dim in [2, 3, 4, 6]:
        ae = NumpyAutoEncoder(input_dim=X15_raw.shape[1], hidden_dims=[16, 8], latent_dim=z_dim, lr=0.015, l2=1e-4, epochs=120, batch_size=256, seed=42)
        ae.fit(X15_raw)
        Z = ae.encode(X15_raw)
        Z_sc = StandardScaler().fit_transform(Z)
        lbl = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(Z_sc)
        ev_lat = evaluate_clustering(Z_sc, lbl)
        ev_raw = evaluate_clustering(X15_raw, lbl)
        ae_loss_curves[z_dim] = ae.loss_history
        ae_tune_rows.append({
            "latent_dim": z_dim,
            "final_mse": ae.loss_history[-1],
            "Sil_Latent": ev_lat["Silhouette"],
            "DBI_Latent": ev_lat["DBI"],
            "CHI_Latent": ev_lat["CHI"],
            "Sil_27D": ev_raw["Silhouette"],
            "DBI_27D": ev_raw["DBI"],
            "CHI_27D": ev_raw["CHI"],
        })
        print(f"    AE z={z_dim} | MSE={ae.loss_history[-1]:.4f} | Sil(Latent)={ev_lat['Silhouette']:.4f} | Sil(27D)={ev_raw['Silhouette']:.4f}")

    ae_tune_df = pd.DataFrame(ae_tune_rows)
    ae_tune_df.to_csv(os.path.join(OUT3_DIR, "tuning_autoencoder.csv"), index=False)
    best_ae_z = int(ae_tune_df.loc[ae_tune_df["Sil_27D"].idxmax(), "latent_dim"])
    summary["best_ae_latent_dim"] = best_ae_z
    print(f"  Selected AutoEncoder latent_dim = {best_ae_z}")

    # ── Figure 8: 2x2 Hyperparameter Tuning Panel for All 4 Algorithms ───────
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.6))

    # (A) K-Means Elbow & Silhouette vs K (2015 With PCA)
    ax = axes[0, 0]
    ax2 = ax.twinx()
    km_pca = km_tune_df[km_tune_df["PCA"] == "With PCA"]
    l1 = ax.plot(km_pca["K"], km_pca["WCSS"] / 1000.0, marker="o", color=PALETTE["navy"], lw=2.0, label="WCSS (×10³)")
    l2 = ax2.plot(km_pca["K"], km_pca["Silhouette"], marker="s", color=PALETTE["teal"], lw=2.0, ls="--", label="Silhouette")
    ax.axvline(3, color=PALETTE["coral"], ls=":", lw=1.6)
    ax.text(3.12, ax.get_ylim()[1] * 0.85, "Selected K=3", color=PALETTE["coral"], fontsize=8.3, fontweight="bold")
    ax.set_title("(a) K-Means Tuning — Elbow & Silhouette (2015, PCA)")
    ax.set_xlabel("Number of Clusters (K)")
    ax.set_ylabel("WCSS (×10³)", color=PALETTE["navy"])
    ax2.set_ylabel("Silhouette Score", color=PALETTE["teal"])
    ax.grid(True, alpha=0.45)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=8.0)

    # (B) AGNES Truncated Ward Dendrogram (2015 PCA) + Linkage comparison note
    ax = axes[0, 1]
    Z_link = linkage(X15_pca, method="ward")
    dendrogram(Z_link, truncate_mode="lastp", p=18, leaf_rotation=45, leaf_font_size=7.5,
               color_threshold=0.55 * Z_link[-1, 2], above_threshold_color=PALETTE["slate"], ax=ax)
    # Horizontal cut line for K=3 (midpoint between 2nd and 3rd last merge heights)
    cut_h = 0.5 * (Z_link[-2, 2] + Z_link[-3, 2])
    ax.axhline(cut_h, color=PALETTE["coral"], ls="--", lw=1.6, label=f"K=3 Cut (h={cut_h:.1f})")
    ax.set_title("(b) AGNES (Ward) Truncated Dendrogram (2015, PCA)")
    ax.set_xlabel("Merged Cluster Leaves (Sample Count)")
    ax.set_ylabel("Ward Merge Distance")
    ax.legend(loc="upper right", fontsize=8.0)
    ax.grid(axis="y", alpha=0.4)

    # (C) DBSCAN k-Distance Graph (k=15) for PCA & Raw
    ax = axes[1, 0]
    pct_x = np.linspace(0, 100, len(kdist_pca))
    ax.plot(pct_x, kdist_pca, color=PALETTE["teal"], lw=1.9, label=f"With PCA (selected ε={best_dbscan_cfg['With PCA']['eps']})")
    ax.plot(pct_x, kdist_raw, color=PALETTE["amber"], lw=1.7, ls="--", label=f"Without PCA (selected ε={best_dbscan_cfg['Without PCA']['eps']})")
    ax.axhline(best_dbscan_cfg["With PCA"]["eps"], color=PALETTE["teal"], ls=":", lw=1.2)
    ax.axhline(best_dbscan_cfg["Without PCA"]["eps"], color=PALETTE["amber"], ls=":", lw=1.2)
    ax.set_title("(c) DBSCAN 15-NN Distance Curves (2015)")
    ax.set_xlabel("Grid Points Sorted by 15-NN Distance (%)")
    ax.set_ylabel("15-NN Euclidean Distance")
    ax.set_ylim(0, np.quantile(kdist_raw, 0.995))
    ax.legend(loc="upper left", fontsize=8.0)
    ax.grid(True, alpha=0.45)

    # (D) AutoEncoder Reconstruction Loss & Latent Dim Tuning
    ax = axes[1, 1]
    colors_z = {2: PALETTE["coral"], 3: PALETTE["navy"], 4: PALETTE["teal"], 6: PALETTE["amber"]}
    for z_dim in [2, 3, 4, 6]:
        sil27 = ae_tune_df.loc[ae_tune_df["latent_dim"] == z_dim, "Sil_27D"].values[0]
        ax.plot(range(1, len(ae_loss_curves[z_dim]) + 1), ae_loss_curves[z_dim],
                color=colors_z[z_dim], lw=1.8, label=f"z={z_dim} (MSE={ae_loss_curves[z_dim][-1]:.3f}, Sil₂₇={sil27:.3f})")
    ax.set_title("(d) AutoEncoder Training Convergence & Latent Dim z")
    ax.set_xlabel("Training Epoch")
    ax.set_ylabel("Reconstruction MSE (Standardized 27D)")
    ax.legend(loc="upper right", fontsize=7.8)
    ax.grid(True, alpha=0.45)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig08_step3_tuning.png"))
    plt.close(fig)

    # =========================================================================
    # PART 2: FULL 4-ALGORITHM COMPARISON (WITH vs WITHOUT PCA, 2015 & 2024)
    # =========================================================================
    print("\n=== [STEP 3B] Full 4-Algorithm Comparison (With vs Without PCA, 2015 & 2024) ===")
    comp_rows = []
    maps_2024 = {}

    for yr, sub_df, X_raw, X_pca in [(2015, sub_2015, X15_raw, X15_pca), (2024, sub_2024, X24_raw, X24_pca)]:
        ann_t = sub_df["annual_mean_temp"].values

        for pca_mode, X_in in [("Without PCA", X_raw), ("With PCA", X_pca)]:
            # 1. K-Means
            t0 = time.time()
            lbl_km = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(X_in)
            dt = time.time() - t0
            lbl_km = canonicalize_labels_by_temp(lbl_km, ann_t)
            ev_nat = evaluate_clustering(X_in, lbl_km)
            ev_27d = evaluate_clustering(X_raw, lbl_km)
            comp_rows.append({
                "Year": yr, "Algorithm": "K-Means", "PCA": pca_mode, "Dim": X_in.shape[1],
                "Clusters": ev_nat["n_clusters"], "NoisePct": ev_nat["noise_pct"], "RuntimeSec": round(dt, 2),
                "WCSS": ev_nat["WCSS"], "Silhouette": ev_nat["Silhouette"], "DBI": ev_nat["DBI"],
                "CHI": ev_nat["CHI"], "Dunn": ev_nat["Dunn"],
                "WCSS_27D": ev_27d["WCSS"], "Sil_27D": ev_27d["Silhouette"],
                "DBI_27D": ev_27d["DBI"], "CHI_27D": ev_27d["CHI"], "Dunn_27D": ev_27d["Dunn"],
            })
            if yr == 2024 and pca_mode == "With PCA":
                maps_2024["K-Means (With PCA)"] = lbl_km

            # 2. AGNES (Ward)
            t0 = time.time()
            lbl_ag = AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(X_in)
            dt = time.time() - t0
            lbl_ag = canonicalize_labels_by_temp(lbl_ag, ann_t)
            ev_nat = evaluate_clustering(X_in, lbl_ag)
            ev_27d = evaluate_clustering(X_raw, lbl_ag)
            comp_rows.append({
                "Year": yr, "Algorithm": "AGNES (Ward)", "PCA": pca_mode, "Dim": X_in.shape[1],
                "Clusters": ev_nat["n_clusters"], "NoisePct": ev_nat["noise_pct"], "RuntimeSec": round(dt, 2),
                "WCSS": ev_nat["WCSS"], "Silhouette": ev_nat["Silhouette"], "DBI": ev_nat["DBI"],
                "CHI": ev_nat["CHI"], "Dunn": ev_nat["Dunn"],
                "WCSS_27D": ev_27d["WCSS"], "Sil_27D": ev_27d["Silhouette"],
                "DBI_27D": ev_27d["DBI"], "CHI_27D": ev_27d["CHI"], "Dunn_27D": ev_27d["Dunn"],
            })
            if yr == 2024 and pca_mode == "With PCA":
                maps_2024["AGNES (With PCA)"] = lbl_ag

            # 3. DBSCAN (using tuned eps & min_samples for this PCA mode)
            cfg = best_dbscan_cfg[pca_mode]
            t0 = time.time()
            lbl_db = DBSCAN(eps=cfg["eps"], min_samples=cfg["min_samples"], n_jobs=-1).fit_predict(X_in)
            dt = time.time() - t0
            lbl_db = canonicalize_labels_by_temp(lbl_db, ann_t)
            ev_nat = evaluate_clustering(X_in, lbl_db)
            ev_27d = evaluate_clustering(X_raw, lbl_db)
            comp_rows.append({
                "Year": yr, "Algorithm": "DBSCAN", "PCA": pca_mode, "Dim": X_in.shape[1],
                "Clusters": ev_nat["n_clusters"], "NoisePct": ev_nat["noise_pct"], "RuntimeSec": round(dt, 2),
                "WCSS": ev_nat["WCSS"], "Silhouette": ev_nat["Silhouette"], "DBI": ev_nat["DBI"],
                "CHI": ev_nat["CHI"], "Dunn": ev_nat["Dunn"],
                "WCSS_27D": ev_27d["WCSS"], "Sil_27D": ev_27d["Silhouette"],
                "DBI_27D": ev_27d["DBI"], "CHI_27D": ev_27d["CHI"], "Dunn_27D": ev_27d["Dunn"],
            })
            if yr == 2024 and pca_mode == "With PCA":
                maps_2024["DBSCAN (With PCA)"] = lbl_db

            # 4. AutoEncoder-KMeans
            t0 = time.time()
            if pca_mode == "Without PCA":
                ae = NumpyAutoEncoder(input_dim=X_in.shape[1], hidden_dims=[16, 8], latent_dim=best_ae_z, lr=0.015, l2=1e-4, epochs=120, batch_size=256, seed=42)
            else:
                z_pca = min(best_ae_z, max(2, X_in.shape[1] - 1))
                ae = NumpyAutoEncoder(input_dim=X_in.shape[1], hidden_dims=[8], latent_dim=z_pca, lr=0.015, l2=1e-4, epochs=120, batch_size=256, seed=42)
            ae.fit(X_in)
            Z_lat = StandardScaler().fit_transform(ae.encode(X_in))
            lbl_ae = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(Z_lat)
            dt = time.time() - t0
            lbl_ae = canonicalize_labels_by_temp(lbl_ae, ann_t)
            ev_nat = evaluate_clustering(Z_lat, lbl_ae)
            ev_27d = evaluate_clustering(X_raw, lbl_ae)
            comp_rows.append({
                "Year": yr, "Algorithm": "AE-KMeans", "PCA": pca_mode, "Dim": Z_lat.shape[1],
                "Clusters": ev_nat["n_clusters"], "NoisePct": ev_nat["noise_pct"], "RuntimeSec": round(dt, 2),
                "WCSS": ev_nat["WCSS"], "Silhouette": ev_nat["Silhouette"], "DBI": ev_nat["DBI"],
                "CHI": ev_nat["CHI"], "Dunn": ev_nat["Dunn"],
                "WCSS_27D": ev_27d["WCSS"], "Sil_27D": ev_27d["Silhouette"],
                "DBI_27D": ev_27d["DBI"], "CHI_27D": ev_27d["CHI"], "Dunn_27D": ev_27d["Dunn"],
            })
            if yr == 2024 and pca_mode == "Without PCA":
                maps_2024["AE-KMeans (27D Raw)"] = lbl_ae

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(os.path.join(OUT3_DIR, "clustering_4algos_comparison.csv"), index=False)

    # Also update legacy clustering_metrics_comparison.csv with the complete 4-algo table
    comp_df[["Year", "Algorithm", "PCA", "Clusters", "NoisePct", "WCSS", "Silhouette", "DBI", "CHI", "Dunn", "Sil_27D", "DBI_27D", "CHI_27D"]].to_csv(
        os.path.join(OUT3_DIR, "clustering_metrics_comparison.csv"), index=False
    )

    print(comp_df[["Year", "Algorithm", "PCA", "Clusters", "NoisePct", "WCSS", "Silhouette", "DBI", "CHI", "Dunn", "Sil_27D"]].to_string(index=False))

    # ── Figure 9: 4-Algorithm Metrics Comparison (2015 & 2024, With vs Without PCA) ─
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.2))
    algos_ord = ["K-Means", "AGNES (Ward)", "AE-KMeans", "DBSCAN"]
    # Plot 2015 & 2024 averages or 2024 side-by-side by PCA mode; let's show 2015 vs 2024 for each (Algo, PCA)
    comp_df["Label"] = comp_df["Algorithm"].str.replace("AGNES (Ward)", "AGNES", regex=False) + "\n(" + comp_df["PCA"].str.replace("Without PCA", "Raw").str.replace("With PCA", "PCA") + ")"
    order_lbls = [f"{a}\n({m})" for a in ["K-Means", "AGNES", "AE-KMeans", "DBSCAN"] for m in ["Raw", "PCA"]]

    panels = [
        (axes[0, 0], "Silhouette", "Silhouette Score — Clustering Space (↑ Higher)", (0, 0.64)),
        (axes[0, 1], "DBI",        "Davies-Bouldin Index — Clustering Space (↓ Lower)", (0, 1.18)),
        (axes[1, 0], "CHI",        "Calinski-Harabasz Index — Clustering Space (↑ Higher)", None),
        (axes[1, 1], "Sil_27D",    "Silhouette Score — Common 27D Space (↑ Fair Comparison)", (0, 0.62)),
    ]
    for ax, col_m, title, ylim in panels:
        sns.barplot(
            data=comp_df, x="Label", y=col_m, hue="Year", order=order_lbls,
            palette={2015: PALETTE["navy"], 2024: PALETTE["teal"]}, ax=ax, edgecolor="white"
        )
        ax.set_title(title, fontsize=9.8)
        ax.set_xlabel("")
        ax.set_ylabel(col_m.replace("_27D", " (27D)"))
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.tick_params(axis="x", labelsize=8.0)
        ax.grid(axis="y", alpha=0.45)
        ax.legend(title="Year", fontsize=7.8, title_fontsize=8.0, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig09_step3_4algo_metrics.png"))
    plt.close(fig)

    # ── Figure 10: 2x2 Geographic Map Comparing All 4 Algorithms on 2024 ─────
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.6), sharex=True, sharey=True)
    lon24, lat24 = sub_2024["longitude"].values, sub_2024["latitude"].values
    map_titles = [
        ("K-Means (With PCA)",  "(a) K-Means (With PCA, K=3)"),
        ("AGNES (With PCA)",    "(b) AGNES Ward (With PCA, K=3)"),
        ("AE-KMeans (27D Raw)", f"(c) AutoEncoder-KMeans (z={best_ae_z}, K=3)"),
        ("DBSCAN (With PCA)",   "(d) DBSCAN (With PCA — Noise in Grey)"),
    ]
    for ax, (key, title) in zip(axes.flatten(), map_titles):
        lbl = maps_2024[key]
        if "DBSCAN" in key:
            # Noise points in light grey, clusters in distinct colors
            noise_m = lbl == -1
            if noise_m.any():
                ax.scatter(lon24[noise_m], lat24[noise_m], c="#CBD5E1", s=5, alpha=0.75, label=f"Noise ({100*noise_m.mean():.1f}%)")
            uniq_c = [c for c in np.unique(lbl) if c != -1]
            cmap_db = plt.cm.tab10(np.linspace(0, 1, max(len(uniq_c), 3)))
            for idx_u, u in enumerate(uniq_c):
                m_u = lbl == u
                lbl_txt = f"Cluster {u} ({100*m_u.mean():.1f}%)" if idx_u < 4 else None
                ax.scatter(lon24[m_u], lat24[m_u], color=cmap_db[idx_u % len(cmap_db)], s=6, alpha=0.88, label=lbl_txt)
            ax.legend(loc="lower left", fontsize=7.2, markerscale=1.8, ncol=1)
        else:
            for z_id in range(3):
                m_z = lbl == z_id
                ax.scatter(lon24[m_z], lat24[m_z], c=ZONE_COLORS[z_id], s=6, alpha=0.88,
                           label=f"{ZONE_SHORT[z_id]} ({100*m_z.mean():.1f}%)")
            ax.legend(loc="lower left", fontsize=7.6, markerscale=1.8)
        ax.set_title(title, fontsize=9.8)
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        ax.grid(True, alpha=0.35)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig10_step3_4algo_maps_2024.png"))
    plt.close(fig)

    # =========================================================================
    # PART 3: SELECTED ALGORITHM (K-MEANS + PCA) ACROSS ALL 10 YEARS (2015-2024)
    #         + DECADE CLIMATE EVOLUTION ANALYSIS
    # =========================================================================
    print("\n=== [STEP 3C] Applying Selected Algorithm (K-Means + PCA, K=3) Across All 10 Years (2015–2024) ===")
    # Select K-Means + PCA (highest Silhouette & CHI, lowest DBI/WCSS in 2015, fastest runtime 0.1s,
    # zero noise loss, deterministic convergence, highest common-27D Silhouette alongside AGNES).
    yearly_records = []
    yearly_labels = {}
    yearly_coords = {}

    # Also build FIXED-2015-BASELINE projection to separate absolute warming drift from relative clustering!
    sc_base = StandardScaler().fit(sub_2015[feature_cols].values)
    X15_base_sc = sc_base.transform(sub_2015[feature_cols].values)
    pca_base = PCA(n_components=0.95, random_state=42).fit(X15_base_sc)
    X15_base_pca = pca_base.transform(X15_base_sc)
    km_base = KMeans(n_clusters=3, random_state=42, n_init=10).fit(X15_base_pca)
    # Canonical ordering map for fixed baseline centroids
    raw_lbl15 = km_base.labels_
    uniq15 = [k for k in np.unique(raw_lbl15)]
    means15 = sorted([(k, float(sub_2015["annual_mean_temp"].values[raw_lbl15 == k].mean())) for k in uniq15], key=lambda t: t[1])
    base_map = {old_k: new_k for new_k, (old_k, _) in enumerate(means15)}

    fixed_baseline_shares = []

    for yr in years_all:
        sub_y = df[df["year"] == yr].sort_values(["latitude", "longitude"]).reset_index(drop=True)
        X_y_raw = StandardScaler().fit_transform(sub_y[feature_cols].values)
        pca_y = PCA(n_components=0.95, random_state=42)
        X_y_pca = pca_y.fit_transform(X_y_raw)

        km_y = KMeans(n_clusters=3, random_state=42, n_init=10)
        lbl_y = canonicalize_labels_by_temp(km_y.fit_predict(X_y_pca), sub_y["annual_mean_temp"].values)
        yearly_labels[yr] = lbl_y
        yearly_coords[yr] = (sub_y["longitude"].values, sub_y["latitude"].values)

        ev_pca = evaluate_clustering(X_y_pca, lbl_y)
        ev_27d = evaluate_clustering(X_y_raw, lbl_y)

        # Fixed-2015-baseline projection (measures ABSOLUTE climate warming shift against 2015 thresholds!)
        X_y_proj = pca_base.transform(sc_base.transform(sub_y[feature_cols].values))
        lbl_proj = np.array([base_map[c] for c in km_base.predict(X_y_proj)], dtype=int)
        fixed_baseline_shares.append({
            "Year": yr,
            "Fixed_Cool_Pct": round(100.0 * (lbl_proj == 0).mean(), 2),
            "Fixed_SemiArid_Pct": round(100.0 * (lbl_proj == 1).mean(), 2),
            "Fixed_Hot_Pct": round(100.0 * (lbl_proj == 2).mean(), 2),
        })

        # Zone-level statistics
        rec = {
            "Year": yr,
            "PCs_95pct": int(X_y_pca.shape[1]),
            "VarExplainedPct": round(float(pca_y.explained_variance_ratio_.sum() * 100), 2),
            "WCSS": ev_pca["WCSS"],
            "Silhouette": ev_pca["Silhouette"],
            "DBI": ev_pca["DBI"],
            "CHI": ev_pca["CHI"],
            "Dunn": ev_pca["Dunn"],
            "Sil_27D": ev_27d["Silhouette"],
            "National_Mean_Temp": float(sub_y["annual_mean_temp"].mean()),
            "National_Mean_Thermal": float(sub_y["annual_mean_thermal"].mean() / 1e6),
            "Cool_Pct": round(100.0 * (lbl_y == 0).mean(), 2),
            "SemiArid_Pct": round(100.0 * (lbl_y == 1).mean(), 2),
            "Hot_Pct": round(100.0 * (lbl_y == 2).mean(), 2),
            "Cool_Temp": float(sub_y.loc[lbl_y == 0, "annual_mean_temp"].mean()),
            "SemiArid_Temp": float(sub_y.loc[lbl_y == 1, "annual_mean_temp"].mean()),
            "Hot_Temp": float(sub_y.loc[lbl_y == 2, "annual_mean_temp"].mean()),
            "Hot_Mean_Lat": float(sub_y.loc[lbl_y == 2, "latitude"].mean()),
            "Hot_Max_Lat_p95": float(sub_y.loc[lbl_y == 2, "latitude"].quantile(0.95)),
            "ARI_vs_2015": float(adjusted_rand_score(yearly_labels[2015], lbl_y)),
            "NMI_vs_2015": float(normalized_mutual_info_score(yearly_labels[2015], lbl_y)),
            "ARI_vs_Prev": float(adjusted_rand_score(yearly_labels[yr - 1], lbl_y)) if yr > 2015 else 1.0,
        }
        yearly_records.append(rec)
        print(
            f"  {yr} | PCs={rec['PCs_95pct']} | Sil={rec['Silhouette']:.4f} | DBI={rec['DBI']:.4f} | "
            f"NatTemp={rec['National_Mean_Temp']:.2f}°C | Shares={rec['Cool_Pct']:.1f}%/{rec['SemiArid_Pct']:.1f}%/{rec['Hot_Pct']:.1f}% | "
            f"ARI(vs15)={rec['ARI_vs_2015']:.3f}"
        )

    decade_df = pd.DataFrame(yearly_records)
    fixed_df = pd.DataFrame(fixed_baseline_shares)
    decade_full_df = decade_df.merge(fixed_df, on="Year")
    decade_full_df.to_csv(os.path.join(OUT3_DIR, "decade_evolution_2015_2024.csv"), index=False)

    # Compute exact linear warming trends (°C per decade)
    yrs_arr = decade_full_df["Year"].values.astype(float)
    trends = {}
    for col in ["National_Mean_Temp", "Cool_Temp", "SemiArid_Temp", "Hot_Temp",
                "Hot_Pct", "Fixed_Hot_Pct", "Fixed_Cool_Pct", "Hot_Max_Lat_p95"]:
        slope, intercept = np.polyfit(yrs_arr, decade_full_df[col].values, 1)
        trends[col] = {"slope_per_year": round(float(slope), 4), "change_per_decade": round(float(slope * 9.0), 3)}
    summary["decade_trends"] = trends

    # 2015 -> 2024 Transition Matrices (both independent per-year AND fixed-2015-baseline)
    lbl15 = yearly_labels[2015]
    lbl24 = yearly_labels[2024]
    trans_indep = np.zeros((3, 3), dtype=int)
    for a, b in zip(lbl15, lbl24):
        trans_indep[a, b] += 1

    # Fixed-2015 baseline projection for 2024
    sub24_sorted = df[df["year"] == 2024].sort_values(["latitude", "longitude"]).reset_index(drop=True)
    X24_proj = pca_base.transform(sc_base.transform(sub24_sorted[feature_cols].values))
    lbl24_fixed = np.array([base_map[c] for c in km_base.predict(X24_proj)], dtype=int)
    # Canonical 2015 fixed baseline labels
    sub15_sorted = df[df["year"] == 2015].sort_values(["latitude", "longitude"]).reset_index(drop=True)
    X15_proj = pca_base.transform(sc_base.transform(sub15_sorted[feature_cols].values))
    lbl15_fixed = np.array([base_map[c] for c in km_base.predict(X15_proj)], dtype=int)

    trans_fixed = np.zeros((3, 3), dtype=int)
    for a, b in zip(lbl15_fixed, lbl24_fixed):
        trans_fixed[a, b] += 1

    summary["transition_matrix_indep_2015_2024"] = trans_indep.tolist()
    summary["transition_matrix_fixed_2015_2024"] = trans_fixed.tolist()
    summary["fixed_warming_shift_pct"] = round(100.0 * (lbl24_fixed > lbl15_fixed).mean(), 2)
    summary["fixed_cooling_shift_pct"] = round(100.0 * (lbl24_fixed < lbl15_fixed).mean(), 2)
    summary["indep_changed_pct"] = round(100.0 * (lbl24 != lbl15).mean(), 2)

    print(f"\n  Decade National Warming Slope: {trends['National_Mean_Temp']['slope_per_year']:+.4f}°C/yr ({trends['National_Mean_Temp']['change_per_decade']:+.2f}°C over 2015–2024)")
    print(f"  Fixed-2015 Baseline Hot Zone Share: {fixed_df.iloc[0]['Fixed_Hot_Pct']:.1f}% (2015) -> {fixed_df.iloc[-1]['Fixed_Hot_Pct']:.1f}% (2024)")
    print(f"  Fixed-2015 Warming Transitions (2015->2024): {summary['fixed_warming_shift_pct']:.1f}% warmed | {summary['fixed_cooling_shift_pct']:.1f}% cooled")

    # ── Figure 11: 2x5 Geographic Maps Across ALL 10 Years (2015–2024) ───────
    fig, axes = plt.subplots(2, 5, figsize=(14.0, 6.4), sharex=True, sharey=True)
    for ax, yr in zip(axes.flatten(), years_all):
        lon_y, lat_y = yearly_coords[yr]
        ly = yearly_labels[yr]
        for z_id in range(3):
            m_z = ly == z_id
            ax.scatter(lon_y[m_z], lat_y[m_z], c=ZONE_COLORS[z_id], s=2.2, alpha=0.88, rasterized=True)
        row_y = decade_full_df[decade_full_df["Year"] == yr].iloc[0]
        ax.set_title(f"{yr}  (T̄={row_y['National_Mean_Temp']:.1f}°C)", fontsize=9.0)
        ax.grid(True, alpha=0.3)
        if yr in [2015, 2020]:
            ax.set_ylabel("Lat (°N)", fontsize=8.2)
        if yr >= 2020:
            ax.set_xlabel("Lon (°E)", fontsize=8.2)
    # Legend strip at top
    handles_z = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=ZONE_COLORS[i], markersize=7, label=ZONE_NAMES[i]) for i in range(3)]
    fig.legend(handles=handles_z, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03), fontsize=9.0)
    fig.suptitle("Decade Climate Zone Evolution Across Algeria (K-Means + PCA, 2015–2024)", fontsize=11.5, fontweight="bold", y=1.08)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig11_step3_10yr_maps.png"))
    plt.close(fig)

    # ── Figure 12: 2x2 Decade Evolution Quantitative Dashboard ───────────────
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6))

    # (A) Zone Area Share: Independent Per-Year vs Fixed-2015 Baseline Hot Zone
    ax = axes[0, 0]
    ax.plot(decade_full_df["Year"], decade_full_df["Cool_Pct"], marker="o", color=ZONE_COLORS[0], lw=1.8, label="Cool North (Per-Year)")
    ax.plot(decade_full_df["Year"], decade_full_df["SemiArid_Pct"], marker="s", color=ZONE_COLORS[1], lw=1.8, label="Semi-Arid (Per-Year)")
    ax.plot(decade_full_df["Year"], decade_full_df["Hot_Pct"], marker="^", color=ZONE_COLORS[2], lw=1.8, label="Hot Sahara (Per-Year)")
    ax.plot(decade_full_df["Year"], decade_full_df["Fixed_Hot_Pct"], marker="D", color="#7F1D1D", lw=2.0, ls="--", label="Hot Sahara (Fixed-2015 Ref.)")
    ax.set_title("(a) Climate Zone Area Share Across Algeria (2015–2024)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Share of Algerian Territory (%)")
    ax.set_ylim(12, 62)
    ax.set_xticks(years_all)
    ax.tick_params(axis="x", rotation=30)
    ax.legend(fontsize=7.6, ncol=2, loc="upper left")
    ax.grid(True, alpha=0.45)

    # (B) Mean Annual Temperature per Climate Zone + National Warming Trend
    ax = axes[0, 1]
    ax.plot(decade_full_df["Year"], decade_full_df["Cool_Temp"], marker="o", color=ZONE_COLORS[0], lw=1.8, label="Cool North")
    ax.plot(decade_full_df["Year"], decade_full_df["SemiArid_Temp"], marker="s", color=ZONE_COLORS[1], lw=1.8, label="Semi-Arid")
    ax.plot(decade_full_df["Year"], decade_full_df["Hot_Temp"], marker="^", color=ZONE_COLORS[2], lw=1.8, label="Hot Sahara")
    ax.plot(decade_full_df["Year"], decade_full_df["National_Mean_Temp"], marker="D", color=PALETTE["navy"], lw=2.2, ls="-.", label="Algeria Mean")
    # Trend line on Algeria Mean
    z_fit = np.polyfit(yrs_arr, decade_full_df["National_Mean_Temp"].values, 1)
    ax.plot(yrs_arr, np.polyval(z_fit, yrs_arr), color=PALETTE["navy"], ls=":", lw=1.3,
            label=f"Trend: {z_fit[0]*9:+.2f}°C / decade")
    ax.set_title("(b) Zone & National Mean Annual Temperature (2015–2024)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Mean Annual 2m Temperature (°C)")
    ax.set_ylim(15.2, 30.8)
    ax.set_xticks(years_all)
    ax.tick_params(axis="x", rotation=30)
    ax.legend(fontsize=7.4, ncol=3, loc="upper center")
    ax.grid(True, alpha=0.45)

    # (C) Inter-Annual Spatial Partition Stability (ARI & NMI vs 2015)
    ax = axes[1, 0]
    ax.plot(decade_full_df["Year"], decade_full_df["ARI_vs_2015"], marker="o", color=PALETTE["navy"], lw=2.0, label="ARI vs. 2015 Baseline")
    ax.plot(decade_full_df["Year"], decade_full_df["NMI_vs_2015"], marker="s", color=PALETTE["teal"], lw=2.0, ls="--", label="NMI vs. 2015 Baseline")
    ax.plot(decade_full_df["Year"][1:], decade_full_df["ARI_vs_Prev"][1:], marker="^", color=PALETTE["amber"], lw=1.8, ls="-.", label="Consecutive ARI (t-1 → t)")
    ax.set_title("(c) Spatial Partition Stability Across the Decade")
    ax.set_xlabel("Year")
    ax.set_ylabel("Agreement Score (ARI / NMI)")
    ax.set_ylim(0.50, 1.03)
    ax.set_xticks(years_all)
    ax.tick_params(axis="x", rotation=30)
    ax.legend(fontsize=7.8, loc="lower left")
    ax.grid(True, alpha=0.45)

    # (D) Geographic Shift Map (2015 -> 2024 under Fixed-2015 Reference Centroids)
    ax = axes[1, 1]
    lon_m, lat_m = sub24_sorted["longitude"].values, sub24_sorted["latitude"].values
    diff_fixed = lbl24_fixed - lbl15_fixed
    # Categories: 0=Stable, >0=Warmed (shifted to hotter zone), <0=Cooled
    m_stab = diff_fixed == 0
    m_warm = diff_fixed > 0
    m_cool = diff_fixed < 0
    ax.scatter(lon_m[m_stab], lat_m[m_stab], c="#CBD5E1", s=5, alpha=0.75, label=f"Stable Zone ({100*m_stab.mean():.1f}%)")
    if m_warm.any():
        ax.scatter(lon_m[m_warm], lat_m[m_warm], c="#DC2626", s=7, alpha=0.92, label=f"Shifted to Hotter Zone ({100*m_warm.mean():.1f}%)")
    if m_cool.any():
        ax.scatter(lon_m[m_cool], lat_m[m_cool], c="#2563EB", s=7, alpha=0.92, label=f"Shifted to Cooler Zone ({100*m_cool.mean():.1f}%)")
    ax.set_title("(d) Spatial Climate Zone Shifts (2015 → 2024, Fixed-2015 Ref.)")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.legend(loc="lower left", fontsize=7.8, markerscale=1.8)
    ax.grid(True, alpha=0.35)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig12_step3_decade_evolution.png"))
    plt.close(fig)

    summary["total_runtime_sec"] = round(time.time() - t0_all, 1)
    with open(os.path.join(OUT3_DIR, "step3_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nDONE! Full Step 3 completed in {summary['total_runtime_sec']}s.")


if __name__ == "__main__":
    main()
