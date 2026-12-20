# tune_kmean.py
# Step 5: Fine-tune K-Means by changing its parameters
#
# Experiment 1 - Grid search
#   scaler     : standard, minmax, robust   (how features are scaled before K-Means)
#   use_pca    : True (90% variance), False (all 160 features)
#   n_clusters : 2, 3, 4, 5, 6
#   init       : k-means++, random
#   n_init     : 1, 10, 20
#   max_iter   : 10, 100, 300
#   algorithm  : lloyd, elkan
#
# Experiment 2 - Stability test
#   run the same setting with 10 different random seeds
#   to see how much init and n_init change the result
#
# There is no label, so the best setting is chosen by silhouette score.
# ARI_vs_base = how similar the result is to the base model from k_mean.py.
#
# Input : results/eeg_features.csv, results/cluster_result.csv
# Output: results/tuning_result.csv
#         results/tuning_best_per_k.csv
#         results/tuning_stability.csv

import os
import time
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from k_mean import load_features, make_input, RANDOM_STATE

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, "results")

SCALER_LIST = ["standard", "minmax", "robust"]
PCA_LIST = [True, False]
K_LIST = [2, 3, 4, 5, 6]
INIT_LIST = ["k-means++", "random"]
N_INIT_LIST = [1, 10, 20]
MAX_ITER_LIST = [10, 100, 300]
ALGORITHM_LIST = ["lloyd", "elkan"]


def get_scaler(name):
    if name == "standard":
        return StandardScaler()
    if name == "minmax":
        return MinMaxScaler()
    return RobustScaler()


def run_one(X, base, k, init, n_init, max_iter, algorithm, seed):
    start = time.time()
    model = KMeans(n_clusters=k, init=init, n_init=n_init, max_iter=max_iter,
                   algorithm=algorithm, random_state=seed)
    cluster = model.fit_predict(X)
    return {
        "inertia": model.inertia_,
        "n_iter": model.n_iter_,
        "time_sec": time.time() - start,
        "silhouette": silhouette_score(X, cluster),
        "ARI_vs_base": adjusted_rand_score(base, cluster),
    }


if __name__ == "__main__":
    df, feature_cols = load_features()
    base = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))["cluster"].values
    base_k = len(set(base))

    X_all = {}
    for s in SCALER_LIST:
        for p in PCA_LIST:
            X_all[(s, p)] = make_input(df, feature_cols, get_scaler(s), use_pca=p)[0]

    # ---------- Experiment 1: grid search ----------
    print("=== Experiment 1: Grid search ===")
    rows = []
    for (scaler, use_pca), X in X_all.items():
        for k in K_LIST:
            for init in INIT_LIST:
                for n_init in N_INIT_LIST:
                    for max_iter in MAX_ITER_LIST:
                        for algorithm in ALGORITHM_LIST:
                            row = {"scaler": scaler, "use_pca": use_pca, "k": k, "init": init,
                                   "n_init": n_init, "max_iter": max_iter, "algorithm": algorithm}
                            row.update(run_one(X, base, k, init, n_init, max_iter, algorithm, RANDOM_STATE))
                            rows.append(row)
        print("scaler", scaler, "pca", use_pca, "done (", len(rows), "runs )")

    tuning = pd.DataFrame(rows).round(4)
    tuning.to_csv(os.path.join(OUT_DIR, "tuning_result.csv"), index=False)

    # best of each (scaler, pca, k); on a tie prefer more n_init and more max_iter
    best = tuning.sort_values(["silhouette", "n_init", "max_iter"], ascending=False)
    best = best.drop_duplicates(["scaler", "use_pca", "k"]).sort_values(["scaler", "use_pca", "k"])
    best.to_csv(os.path.join(OUT_DIR, "tuning_best_per_k.csv"), index=False)
    show = ["scaler", "use_pca", "k", "init", "n_init", "max_iter", "algorithm", "silhouette", "ARI_vs_base"]
    print("\nBest setting for each scaler, pca and k (by silhouette):")
    print(best[show].to_string(index=False))

    # ---------- Experiment 2: stability with 10 seeds ----------
    print("\n=== Experiment 2: Stability (10 seeds, standard + PCA, k =", base_k, ") ===")
    rows = []
    for init in INIT_LIST:
        for n_init in N_INIT_LIST:
            for seed in range(10):
                row = {"init": init, "n_init": n_init, "seed": seed}
                row.update(run_one(X_all[("standard", True)], base, base_k, init, n_init, 300, "lloyd", seed))
                rows.append(row)
    stability = pd.DataFrame(rows).round(4)
    stability.to_csv(os.path.join(OUT_DIR, "tuning_stability.csv"), index=False)
    print(stability.groupby(["init", "n_init"]).agg(
        inertia_mean=("inertia", "mean"), inertia_std=("inertia", "std"),
        silhouette_mean=("silhouette", "mean"), ARI_mean=("ARI_vs_base", "mean"),
        ARI_std=("ARI_vs_base", "std")).round(4))

    print("\nSaved -> results/tuning_result.csv, tuning_best_per_k.csv, tuning_stability.csv")
