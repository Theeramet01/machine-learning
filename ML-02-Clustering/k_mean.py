# k_mean.py
# Step 3: K-Means clustering
#   3.1 Standardize features (mean = 0, std = 1)
#   3.2 PCA: keep components that explain 90% of the variance
#       (160 features, nearby channels are very similar)
#   3.3 Elbow + silhouette + Davies-Bouldin + Calinski-Harabasz for k = 2..10
#   3.4 Train K-Means with the k that has the highest silhouette
# Input : results/eeg_features.csv
# Output: results/pca_variance.csv
#         results/elbow_result.csv
#         results/cluster_result.csv
#         results/cluster_centers.csv

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, "results")
RANDOM_STATE = 42
PCA_VARIANCE = 0.90
INFO_COLS = ["window", "t_start", "t_center"]


def load_features():
    df = pd.read_csv(os.path.join(OUT_DIR, "eeg_features.csv"))
    feature_cols = [c for c in df.columns if c not in INFO_COLS]
    return df, feature_cols


def make_input(df, feature_cols, scaler=None, use_pca=True):
    # used again by evaluation.py and tune_kmean.py so every step uses the same input
    scaler = scaler or StandardScaler()
    X = scaler.fit_transform(df[feature_cols])
    if not use_pca:
        return X, None
    pca = PCA(n_components=PCA_VARIANCE, svd_solver="full", random_state=RANDOM_STATE)
    return pca.fit_transform(X), pca


def run_elbow(Z, k_min=2, k_max=10):
    result = []
    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = model.fit_predict(Z)
        row = [k, model.inertia_, silhouette_score(Z, labels),
               davies_bouldin_score(Z, labels), calinski_harabasz_score(Z, labels)]
        result.append(row)
        print("k =", k, " inertia =", round(row[1], 1), " silhouette =", round(row[2], 4),
              " DB =", round(row[3], 3), " CH =", round(row[4], 1))
    return pd.DataFrame(result, columns=["k", "inertia", "silhouette", "davies_bouldin", "calinski_harabasz"])


if __name__ == "__main__":
    df, feature_cols = load_features()
    print("Use", len(feature_cols), "features from", len(df), "windows")

    Z, pca = make_input(df, feature_cols)
    print("PCA:", pca.n_components_, "components explain", round(pca.explained_variance_ratio_.sum() * 100, 1), "% variance")
    full = PCA(random_state=RANDOM_STATE).fit(StandardScaler().fit_transform(df[feature_cols]))
    pd.DataFrame({"n_components": np.arange(1, len(full.explained_variance_ratio_) + 1),
                  "cumulative_variance": np.cumsum(full.explained_variance_ratio_)}
                 ).to_csv(os.path.join(OUT_DIR, "pca_variance.csv"), index=False)

    print("\n--- Elbow method ---")
    elbow = run_elbow(Z)
    elbow.to_csv(os.path.join(OUT_DIR, "elbow_result.csv"), index=False)
    best_k = int(elbow.loc[elbow["silhouette"].idxmax(), "k"])
    print("Best k (highest silhouette) =", best_k)

    print("\n--- Train K-Means k =", best_k, "---")
    km = KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_STATE)
    cluster = km.fit_predict(Z)

    # save cluster result (pc1, pc2 = first 2 PCA components, for plotting)
    result = df[INFO_COLS].copy()
    result["cluster"] = cluster
    result["pc1"] = Z[:, 0]
    result["pc2"] = Z[:, 1]
    result.to_csv(os.path.join(OUT_DIR, "cluster_result.csv"), index=False)

    # cluster centers in the original feature scale (log band power)
    means = df[feature_cols].groupby(cluster).mean()
    centers = pd.concat([pd.DataFrame({"cluster": means.index}, index=means.index), means], axis=1)
    centers.to_csv(os.path.join(OUT_DIR, "cluster_centers.csv"), index=False)

    print("Cluster size:")
    print(result["cluster"].value_counts().sort_index())
    print("Saved -> results/pca_variance.csv, elbow_result.csv, cluster_result.csv, cluster_centers.csv")
