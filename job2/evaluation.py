# evaluation.py
# Step 4: Evaluate clustering result
#   This dataset has NO label, so Accuracy / F1 / ARI vs true label cannot be used.
#   Internal metrics (no label needed):
#       - Silhouette score       (higher is better, -1 to 1)
#       - Davies-Bouldin index   (lower is better)
#       - Calinski-Harabasz      (higher is better)
#   Compare with other algorithms (same k): Gaussian Mixture, Agglomerative (Ward)
#       - ARI between algorithms (do different methods find the same groups?)
#   Validation tests:
#       - Stability : K-Means with 20 random seeds, ARI vs the main result
#       - Null test : 50 data sets from ONE Gaussian with the same mean/covariance
#                     (= data with no clusters). Real silhouette should be higher.
#       - Time test : non-overlapping windows only, count cluster changes over time
#                     vs 5000 random time orders. A real brain state lasts some time,
#                     so it should change less often than random.
#   Interpretation: relative band power of each cluster, beta/alpha and theta/beta ratio
# Input : results/eeg_features.csv, results/cluster_result.csv
# Output: results/evaluation.csv
#         results/algorithm_agreement.csv
#         results/validation_tests.csv
#         results/cluster_result_compare.csv
#         results/cluster_profile.csv

import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score)
from k_mean import load_features, make_input, RANDOM_STATE
from preprocess import BANDS, WIN_SEC, STEP_SEC

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, "results")


def n_switches(cluster):
    # how many times the cluster changes between neighbour windows
    return int((np.diff(cluster) != 0).sum())


def evaluate(Z, cluster, name):
    return {
        "model": name,
        "n_clusters": len(set(cluster)),
        "silhouette": silhouette_score(Z, cluster),
        "davies_bouldin": davies_bouldin_score(Z, cluster),
        "calinski_harabasz": calinski_harabasz_score(Z, cluster),
        "cluster_sizes": "/".join(str(n) for n in np.bincount(cluster)),
    }


def band_profile(features, cluster):
    # relative power of each band (mean of all channels), then mean of each cluster
    power = {}
    for name in BANDS:
        cols = [c for c in features.columns if c.endswith("_" + name)]
        power[name] = np.exp(features[cols]).mean(axis=1)
    power = pd.DataFrame(power)
    rel = power.div(power.sum(axis=1), axis=0)
    profile = rel.groupby(cluster).mean()
    profile["beta/alpha"] = profile["beta"] / profile["alpha"]
    profile["theta/beta"] = profile["theta"] / profile["beta"]
    profile["n_windows"] = np.bincount(cluster)
    profile["time_share"] = profile["n_windows"] / len(cluster)
    profile.insert(0, "cluster", profile.index)
    return profile


if __name__ == "__main__":
    df, feature_cols = load_features()
    result = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))
    Z, _ = make_input(df, feature_cols)
    km = result["cluster"].values
    k = len(set(km))

    # ---------- compare algorithms ----------
    labels = {
        "K-Means": km,
        "Gaussian Mixture": GaussianMixture(k, covariance_type="full", n_init=5,
                                            random_state=RANDOM_STATE).fit_predict(Z),
        "Agglomerative (Ward)": AgglomerativeClustering(k, linkage="ward").fit_predict(Z),
    }
    scores = pd.DataFrame([evaluate(Z, c, n) for n, c in labels.items()])
    scores["state_switches"] = [n_switches(c) for c in labels.values()]
    scores.round(4).to_csv(os.path.join(OUT_DIR, "evaluation.csv"), index=False)
    print("=== Evaluation (k =", k, ") ===")
    print(scores.round(4).to_string(index=False))

    names = list(labels)
    agree = pd.DataFrame([[adjusted_rand_score(labels[a], labels[b]) for b in names] for a in names],
                         index=names, columns=names)
    agree.round(4).to_csv(os.path.join(OUT_DIR, "algorithm_agreement.csv"))
    print("\n=== ARI between algorithms ===")
    print(agree.round(3))

    compare = result[["window", "t_center", "pc1", "pc2"]].copy()
    compare["kmeans"] = labels["K-Means"]
    compare["gmm"] = labels["Gaussian Mixture"]
    compare["agglomerative"] = labels["Agglomerative (Ward)"]
    compare.to_csv(os.path.join(OUT_DIR, "cluster_result_compare.csv"), index=False)

    # ---------- validation tests ----------
    rng = np.random.default_rng(RANDOM_STATE)

    stab = [adjusted_rand_score(km, KMeans(k, n_init=1, random_state=s).fit_predict(Z)) for s in range(20)]

    real_sil = silhouette_score(Z, km)
    null_sil = []
    for _ in range(50):
        G = rng.multivariate_normal(Z.mean(axis=0), np.cov(Z.T), len(Z))
        null_sil.append(silhouette_score(G, KMeans(k, n_init=10, random_state=RANDOM_STATE).fit_predict(G)))
    null_sil = np.array(null_sil)

    every = int(WIN_SEC / STEP_SEC)          # take every 4th window -> no overlap
    km_ind = km[::every]
    real_sw = n_switches(km_ind)
    perm_sw = np.array([n_switches(rng.permutation(km_ind)) for _ in range(5000)])

    tests = pd.DataFrame([
        {"test": "stability_ARI_20_seeds", "real": np.mean(stab), "null_mean": np.nan,
         "null_std": np.std(stab), "p_value": np.nan},
        {"test": "silhouette_vs_one_gaussian", "real": real_sil, "null_mean": null_sil.mean(),
         "null_std": null_sil.std(), "p_value": np.mean(null_sil >= real_sil)},
        {"test": f"time_switches_{len(km_ind)}_windows", "real": real_sw, "null_mean": perm_sw.mean(),
         "null_std": perm_sw.std(), "p_value": np.mean(perm_sw <= real_sw)},
    ])
    tests.round(4).to_csv(os.path.join(OUT_DIR, "validation_tests.csv"), index=False)
    print("\n=== Validation tests ===")
    print(tests.round(4).to_string(index=False))

    # ---------- interpretation ----------
    profile = band_profile(df[feature_cols], km)
    profile.round(4).to_csv(os.path.join(OUT_DIR, "cluster_profile.csv"), index=False)
    print("\n=== Band profile of each cluster ===")
    print(profile.round(3).to_string(index=False))

    print("\nSaved -> results/evaluation.csv, algorithm_agreement.csv, validation_tests.csv,")
    print("         cluster_result_compare.csv, cluster_profile.csv")
