import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prepare_data import ROOT


def read(folder, name, **kw):
    return pd.read_csv(ROOT / folder / f"{name}.csv", **kw)


def save_plot(name):
    plt.tight_layout()
    plt.savefig(ROOT / "_plot_result" / f"{name}.png", dpi=130)
    plt.close()


def plot_k_comparison():
    table = read("_evaluation", "k_comparison")
    plt.figure(figsize=(9, 5))
    colors = {"all 12": "tab:red", "6 usage": "tab:blue", "4 usage": "tab:green"}
    for (name, scaled), g in table.groupby(["features", "scaled"], sort=False):
        plt.plot(g["k"], g["cv_accuracy"], "o-" if scaled else "s--", color=colors[name],
                 label=name + (" + scaling" if scaled else ", no scaling"))
    plt.xscale("log")
    plt.xticks(table["k"].unique(), table["k"].unique())
    plt.xlabel("K (number of neighbors)")
    plt.ylabel("CV accuracy")
    plt.title("Classification: K, features and scaling")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    save_plot("k_comparison")


def plot_confusion():
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, classes in zip(axes, [2, 3, 4]):
        m = read("_evaluation", f"confusion_matrix_{classes}_classes", index_col=0)
        share = m.values / m.values.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(classes):
            for j in range(classes):
                ax.text(j, i, f"{share[i, j]:.0%}\n({m.values[i, j]})", ha="center", va="center",
                        color="white" if share[i, j] > 0.5 else "black")
        ax.set_xticks(range(classes), m.columns)
        ax.set_yticks(range(classes), m.columns)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{classes} classes")
    fig.suptitle("Tuned KNN on new homes")
    save_plot("confusion_matrices")


def plot_model_comparison():
    table = read("_evaluation", "classification_summary").pivot(index="classes", columns="model", values="accuracy")
    table = table[["Same as today", "KNN, K=1", "Decision Tree (ML-03)", "KNN, tuned"]]
    ax = table.plot(kind="bar", figsize=(10, 5), width=0.8, color=["lightgray", "gray", "tab:orange", "tab:blue"])
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f", fontsize=8)
    plt.ylim(0, 1.15)
    plt.xticks(rotation=0)
    plt.xlabel("Number of classes")
    plt.ylabel("Test accuracy")
    plt.title("Classification on new homes")
    plt.legend(ncol=4, fontsize=8, loc="upper center")
    save_plot("model_comparison")


def plot_forecast():
    example, mean = read("_result", "forecast_example"), read("_result", "forecast_mean_curve")
    hours = np.arange(48) / 2
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for i in range(1, 6):
        axes[0].plot(hours, example[f"neighbor_{i}"], color="lightgray", label="next day of 5 nearest" if i == 1 else None)
    axes[0].plot(hours, example["actual"], color="black", label="actual")
    axes[0].plot(hours, example["forecast"], color="tab:blue", linewidth=2.5, label="KNN forecast")
    axes[0].set_title("One home, one day (a typical error)")
    axes[1].plot(hours, mean["actual"], color="black", label="actual")
    axes[1].plot(hours, mean["forecast"], color="tab:blue", linewidth=2.5, label="KNN forecast")
    axes[1].set_ylim(0)
    axes[1].set_title("Mean of all test rows")
    for ax in axes:
        ax.set_xlabel("Hour of tomorrow")
        ax.set_ylabel("kWh per half hour")
        ax.set_xticks(range(0, 25, 3))
        ax.grid(alpha=0.3)
        ax.legend()
    save_plot("forecast_curve")


def plot_forecast_scores():
    table, k_table = read("_evaluation", "forecast_summary"), read("_evaluation", "forecast_k_comparison")
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
    for name, g in k_table.groupby("input", sort=False):
        axes[0].plot(g["k"], g["rmse_day"], "o-", label=name)
    axes[0].set_xscale("log")
    axes[0].set_xticks(k_table["k"].unique(), k_table["k"].unique())
    axes[0].set_xlabel("K (number of neighbors)")
    axes[0].set_ylabel("CV RMSE (kWh per day)")
    axes[0].set_title("Forecasting: choose K and input (lower is better)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    colors = ["lightgray"] * (len(table) - 1) + ["tab:blue"]
    axes[1].bar_label(axes[1].barh(table["model"], table["rmse_day"], color=colors), fmt="%.2f")
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Test RMSE (kWh per day)")
    axes[1].set_title("Forecasting on new homes (lower is better)")
    save_plot("forecast_comparison")


def plot_all():
    plot_k_comparison()
    plot_confusion()
    plot_model_comparison()
    plot_forecast()
    plot_forecast_scores()
