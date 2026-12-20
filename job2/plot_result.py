# plot_result.py
# Step 6: Read every .csv result and plot the figures
# Input : results/*.csv
# Output: figures/*.png

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, "results")
FIG_DIR = os.path.join(BASE, "figures")
FS = 128
BANDS = ["delta", "theta", "alpha", "beta", "gamma"]
COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown"]


def read(name, **kw):
    return pd.read_csv(os.path.join(OUT_DIR, name), **kw)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, name), dpi=150)
    plt.close(fig)


def plot_raw_signal():
    # first 5 seconds of 4 channels (front, center, back)
    raw = read("eeg_raw.csv", nrows=5 * FS)
    show = ["Fp1", "Fz", "Cz", "Pz", "O1"]
    fig, axes = plt.subplots(len(show), 1, figsize=(12, 8), sharex=True)
    for i, ch in enumerate(show):
        axes[i].plot(raw["time_s"], raw[ch], color=COLORS[i], linewidth=0.6)
        axes[i].set_ylabel(ch + " (uV)")
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Raw EEG signal - first 5 seconds (5 of 32 channels)")
    save(fig, "1_raw_signal.png")


def plot_channel_quality():
    q = read("channel_quality.csv")
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(q["channel"], q["std"], color=["tab:red" if b else "tab:blue" for b in q["bad"]])
    ax.set_ylabel("Std after filter (uV)")
    ax.set_title("Signal std of each channel (red = bad channel, |robust z| > 3.5)")
    ax.tick_params(axis="x", rotation=90)
    save(fig, "2_channel_quality.png")


def plot_elbow():
    elbow = read("elbow_result.csv")
    best_k = int(elbow.loc[elbow["silhouette"].idxmax(), "k"])

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    ax1 = axes[0]
    ax1.plot(elbow["k"], elbow["inertia"], "o-", color="tab:blue")
    ax1.set_xlabel("Number of clusters (k)")
    ax1.set_ylabel("Inertia (WCSS)", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(elbow["k"], elbow["silhouette"], "s--", color="tab:red")
    ax2.set_ylabel("Silhouette score", color="tab:red")
    ax1.set_title("Elbow method and Silhouette score")

    axes[1].plot(elbow["k"], elbow["davies_bouldin"], "o-", color="tab:green")
    axes[1].set_title("Davies-Bouldin (lower is better)")
    axes[2].plot(elbow["k"], elbow["calinski_harabasz"], "o-", color="tab:purple")
    axes[2].set_title("Calinski-Harabasz (higher is better)")
    for ax in axes:
        ax.axvline(best_k, linestyle=":", color="gray")
        ax.set_xlabel("Number of clusters (k)")
    save(fig, "3_elbow.png")


def plot_cluster_pca():
    res = read("cluster_result_compare.csv")
    models = [("kmeans", "K-Means"), ("gmm", "Gaussian Mixture"), ("agglomerative", "Agglomerative (Ward)")]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), sharex=True, sharey=True)
    for ax, (col, title) in zip(axes, models):
        for c in sorted(res[col].unique()):
            sub = res[res[col] == c]
            ax.scatter(sub["pc1"], sub["pc2"], s=18, color=COLORS[c], label="Cluster " + str(c))
        ax.set_title(title)
        ax.set_xlabel("PC1")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("PC2")
    fig.suptitle("Clusters in PCA space (1 point = 1 window of 2 s)")
    save(fig, "4_cluster_pca.png")


def plot_timeline():
    res = read("cluster_result_compare.csv")
    fig, ax = plt.subplots(figsize=(13, 3.5))
    k = res["kmeans"].nunique()
    for c in range(k):
        sub = res[res["kmeans"] == c]
        ax.scatter(sub["t_center"], [c] * len(sub), marker="|", s=500, color=COLORS[c])
    ax.set_yticks(range(k))
    ax.set_yticklabels(["Cluster " + str(c) for c in range(k)])
    ax.set_ylim(-0.6, k - 0.4)
    ax.set_xlabel("Time (s)")
    ax.set_title("Brain-state timeline (K-Means, window centre time)")
    save(fig, "5_timeline.png")


def plot_cluster_profile():
    prof = read("cluster_profile.csv")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), gridspec_kw={"width_ratios": [2, 1]})
    width = 0.8 / len(prof)
    x = np.arange(len(BANDS))
    for i, row in prof.iterrows():
        vals = row[BANDS].values.astype(float)
        bars = axes[0].bar(x + i * width, vals, width, color=COLORS[int(row["cluster"])],
                           label="Cluster " + str(int(row["cluster"])))
        for b, v in zip(bars, vals):
            axes[0].text(b.get_x() + b.get_width() / 2, v + 0.01, str(round(v, 2)), ha="center", fontsize=8)
    axes[0].set_xticks(x + width * (len(prof) - 1) / 2)
    axes[0].set_xticklabels(BANDS)
    axes[0].set_ylabel("Relative power")
    axes[0].set_title("Relative band power of each cluster")
    axes[0].legend()

    ratios = ["beta/alpha", "theta/beta"]
    for i, row in prof.iterrows():
        vals = row[ratios].values.astype(float)
        axes[1].bar(np.arange(2) + i * width, vals, width, color=COLORS[int(row["cluster"])])
    axes[1].set_xticks(np.arange(2) + width * (len(prof) - 1) / 2)
    axes[1].set_xticklabels(ratios)
    axes[1].set_yscale("log")
    axes[1].set_title("Band ratio (log scale)")
    save(fig, "6_cluster_profile.png")


def plot_channel_heatmap():
    centers = read("cluster_centers.csv")
    fig, axes = plt.subplots(len(BANDS), 1, figsize=(13, 10), sharex=True)
    for ax, band in zip(axes, BANDS):
        cols = [c for c in centers.columns if c.endswith("_" + band)]
        im = ax.imshow(centers[cols].values, aspect="auto", cmap="magma")
        ax.set_yticks(range(len(centers)))
        ax.set_yticklabels(["C" + str(c) for c in centers["cluster"]])
        ax.set_ylabel(band)
        fig.colorbar(im, ax=ax, pad=0.01)
    axes[-1].set_xticks(range(len(cols)))
    axes[-1].set_xticklabels([c.split("_")[0] for c in cols], rotation=90)
    fig.suptitle("Log band power of each channel - cluster centre")
    save(fig, "7_channel_heatmap.png")


def plot_evaluation():
    ev = read("evaluation.csv")
    tests = read("validation_tests.csv")
    metrics = ["silhouette", "davies_bouldin"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    width = 0.25
    x = np.arange(len(metrics))
    for i in range(len(ev)):
        vals = ev.loc[i, metrics].values.astype(float)
        bars = axes[0].bar(x + i * width, vals, width, label=ev.loc[i, "model"], color=COLORS[i])
        for b, v in zip(bars, vals):
            axes[0].text(b.get_x() + b.get_width() / 2, v + 0.02, str(round(v, 3)), ha="center", fontsize=8)
    axes[0].set_xticks(x + width)
    axes[0].set_xticklabels(["Silhouette (higher better)", "Davies-Bouldin (lower better)"])
    axes[0].set_title("Clustering evaluation: compare algorithms")
    axes[0].legend(fontsize=8)

    names = ["Silhouette\nreal vs one Gaussian", "Cluster changes over time\nreal vs random order"]
    rows = [tests.iloc[1], tests.iloc[2]]
    for j, (n, r) in enumerate(zip(names, rows)):
        ax = axes[1] if j == 0 else axes[1].twinx()
        pos = j * 3
        ax.bar(pos, r["real"], color="tab:blue", label="real data" if j == 0 else None)
        ax.bar(pos + 1, r["null_mean"], yerr=r["null_std"], capsize=5, color="lightgray",
               label="no-cluster baseline" if j == 0 else None)
        ax.text(pos + 0.5, max(r["real"], r["null_mean"] + r["null_std"]) * 1.03,
                "p = " + str(round(r["p_value"], 2)), ha="center")
        ax.set_ylim(0, max(r["real"], r["null_mean"] + r["null_std"]) * 1.2)
    axes[1].set_xticks([0.5, 3.5])
    axes[1].set_xticklabels(names)
    axes[1].set_title("Validation tests")
    axes[1].legend(loc="upper left", fontsize=8)
    save(fig, "8_evaluation.png")


def plot_tuning_scaler_k():
    best = read("tuning_best_per_k.csv")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for i, (m, title) in enumerate([("silhouette", "Silhouette (no label)"),
                                    ("ARI_vs_base", "ARI vs base model")]):
        j = 0
        for scaler in ["standard", "minmax", "robust"]:
            for pca in [True, False]:
                sub = best[(best["scaler"] == scaler) & (best["use_pca"] == pca)]
                axes[i].plot(sub["k"], sub[m], "o-" if pca else "s--", color=COLORS[j // 2],
                             label=scaler + (" + PCA" if pca else ""))
                j += 1
        axes[i].set_title(title)
        axes[i].set_xlabel("k")
        axes[i].set_xticks(sorted(best["k"].unique()))
        axes[i].legend(fontsize=8)
    fig.suptitle("Tuning: effect of scaler, PCA and k (best setting of each)")
    save(fig, "9_tuning_scaler_k.png")


def plot_tuning_params():
    t = read("tuning_result.csv")
    base_k = read("cluster_result.csv")["cluster"].nunique()
    t = t[(t["scaler"] == "standard") & (t["use_pca"]) & (t["k"] == base_k)]
    params = ["init", "n_init", "max_iter", "algorithm"]

    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for i, p in enumerate(params):
        mean_score = t.groupby(p)[["inertia", "silhouette"]].mean()
        names = [str(v) for v in mean_score.index]
        axes[0, i].bar(names, mean_score["inertia"], color="tab:blue")
        axes[0, i].set_ylim(mean_score["inertia"].min() * 0.99, mean_score["inertia"].max() * 1.005)
        axes[0, i].set_title(p + " -> inertia (lower better)")
        axes[1, i].bar(names, mean_score["silhouette"], color="tab:red")
        axes[1, i].set_ylim(mean_score["silhouette"].min() * 0.97, mean_score["silhouette"].max() * 1.01)
        axes[1, i].set_title(p + " -> silhouette (higher better)")
    fig.suptitle("Tuning: average effect of each parameter (standard + PCA, k = " + str(base_k) + ")")
    save(fig, "10_tuning_params.png")


def plot_tuning_stability():
    st = read("tuning_stability.csv")
    groups, names = [], []
    for init in ["k-means++", "random"]:
        for n_init in [1, 10, 20]:
            groups.append(st[(st["init"] == init) & (st["n_init"] == n_init)])
            names.append(init + "\nn_init=" + str(n_init))
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    axes[0].boxplot([g["inertia"] for g in groups], tick_labels=names)
    axes[0].set_title("Inertia over 10 random seeds (lower better)")
    axes[1].boxplot([g["ARI_vs_base"] for g in groups], tick_labels=names)
    axes[1].set_title("ARI vs base model over 10 random seeds")
    fig.suptitle("Tuning: stability of init and n_init")
    save(fig, "11_tuning_stability.png")


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)

    plot_raw_signal()
    plot_channel_quality()
    plot_elbow()
    plot_cluster_pca()
    plot_timeline()
    plot_cluster_profile()
    plot_channel_heatmap()
    plot_evaluation()

    # figures from tune_kmean.py (only if it was run)
    if os.path.exists(os.path.join(OUT_DIR, "tuning_result.csv")):
        plot_tuning_scaler_k()
        plot_tuning_params()
        plot_tuning_stability()

    print("Saved all figures in folder: figures")
