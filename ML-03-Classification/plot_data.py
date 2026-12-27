## =============================================================
## plot_data.py
## Step 2 : Plot graphs to understand the data (EDA)
## Can run alone : python plot_data.py
## =============================================================

import os
import matplotlib
matplotlib.use("Agg")   ## save image only, do not open a window
import matplotlib.pyplot as plt
import seaborn as sns

from load_data import load_data, load_weather, BASE_DIR, HH_COLS
from preprocess import (clean_data, make_features, split_and_label,
                        FEATURES, TARGET, CLASS_NAMES, YEAR)

PLOT_DIR = os.path.join(BASE_DIR, "result_plot")


def save_fig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, name), dpi=120)
    plt.close()
    print("Saved : result_plot/" + name)


def plot_histogram(df):
    ## most homes use little energy, a few homes use a lot
    plt.figure(figsize=(9, 4))
    plt.hist(df["kWh"].clip(upper=60), bins=60, color="steelblue", edgecolor="black")
    plt.title("Energy per home per day (values above 60 are shown at 60)")
    plt.xlabel("kWh per day")
    plt.ylabel("Count")
    save_fig("02_histogram.png")


def plot_day_profile(df):
    ## average usage in each half hour (weekday vs weekend)
    weekend = df["day"].dt.day_of_week >= 5
    hours = [i / 2 for i in range(48)]
    plt.figure(figsize=(9, 4))
    plt.plot(hours, df.loc[~weekend, HH_COLS].mean(), label="Weekday")
    plt.plot(hours, df.loc[weekend, HH_COLS].mean(), label="Weekend")
    plt.title("Average usage in a day")
    plt.xlabel("Hour")
    plt.ylabel("kWh per half hour")
    plt.xticks(range(0, 25, 3))
    plt.legend()
    plt.grid(alpha=0.3)
    save_fig("02_day_profile.png")


def plot_temperature(df):
    ## cold days need more energy
    daily = df[df["day"].dt.year == YEAR].groupby("day")["kWh"].mean()
    temp = load_weather().reindex(daily.index)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), gridspec_kw={"width_ratios": [2, 1]})
    axes[0].plot(daily.index, daily.values, color="tab:blue")
    axes[0].set_ylabel("Mean kWh per home", color="tab:blue")
    ax2 = axes[0].twinx()
    ax2.plot(temp.index, temp.values, color="tab:red", linewidth=0.8)
    ax2.set_ylabel("Temperature (C)", color="tab:red")
    axes[0].set_title("Usage and temperature in %d" % YEAR)
    axes[1].scatter(temp, daily, s=12, color="teal")
    axes[1].set_xlabel("Temperature (C)")
    axes[1].set_ylabel("Mean kWh per home")
    axes[1].set_title("Correlation = %.2f" % daily.corr(temp))
    save_fig("02_temperature.png")


def plot_correlation(train):
    plt.figure(figsize=(11, 9))
    sns.heatmap(train[FEATURES + ["kWh_tomorrow"]].corr(), annot=True, fmt=".2f",
                cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlation heatmap (train set)")
    save_fig("02_correlation.png")


def plot_boxplot_by_class(train):
    ## look at some features for each class
    cols = ["Usage_today", "Mean_7d", "Peak_today", "Night_share", "Evening_share", "Temp_tomorrow"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, col in zip(axes.flatten(), cols):
        sns.boxplot(x=TARGET, y=col, data=train, ax=ax, showfliers=False)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(CLASS_NAMES)
        ax.set_title(col)
    plt.suptitle("Features by class of tomorrow (train set)")
    save_fig("02_boxplot_by_class.png")


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)

    df = clean_data(load_data())
    plot_histogram(df)
    plot_day_profile(df)
    plot_temperature(df)

    train, _, _ = split_and_label(make_features(df))
    plot_correlation(train)
    plot_boxplot_by_class(train)


if __name__ == "__main__":
    main()
