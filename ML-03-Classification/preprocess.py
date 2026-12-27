## =============================================================
## preprocess.py
## Step 3 : Clean data, make features, make class label,
##          and split into train / test set
##
## Question : how much energy will this home use TOMORROW?
##            0 = Low, 1 = Medium, 2 = High
## Every feature is known today (only the temperature of tomorrow
## must come from a weather forecast) -> no answer is leaked.
## Can run alone : python preprocess.py
## =============================================================

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from load_data import load_data, load_weather, CSV_DIR, HH_COLS

## ----- settings -----
YEAR = 2013              ## one full year, so every season has the same weight
DAYS_PER_HOME = 80       ## random days per home (days next to each other are very similar)
MIN_DAYS = 200           ## homes with less good days in the year are removed
TEST_SIZE = 0.2
RANDOM_STATE = 42
CLASS_NAMES = ["Low", "Medium", "High"]

FEATURES = ["Usage_today", "Usage_yesterday", "Usage_same_weekday",
            "Mean_7d", "Std_7d", "Peak_today", "Night_share", "Evening_share",
            "Temp_tomorrow", "DayOfWeek", "Month", "IsWeekend"]
TARGET = "Usage_Level"

TRAIN_FILE = os.path.join(CSV_DIR, "train_data.csv")
TEST_FILE = os.path.join(CSV_DIR, "test_data.csv")


def clean_data(df):
    ## 1) keep only the standard price tariff
    ##    (the other homes got a price that changes during the day = other behaviour)
    df = df[df["stdorToU"] == "Std"].copy()
    print("Homes with standard tariff :", df["LCLid"].nunique())

    ## 2) a full day with 0 kWh = meter problem or no power -> remove
    df["kWh"] = df[HH_COLS].sum(axis=1)
    before = len(df)
    df = df[(df["kWh"] > 0) & df[HH_COLS].notna().all(axis=1)]
    print("Drop days with zero or missing usage :", before - len(df))
    return df


def make_features(df):
    ## 1 row = 1 home on 1 day (today), the target is the kWh of the next day
    df = df.sort_values(["LCLid", "day"])
    hh = df[HH_COLS].values
    out = df[["LCLid", "day", "Acorn_grouped"]].copy()
    out["Usage_today"] = df["kWh"]
    out["Peak_today"] = hh.max(axis=1)                               ## biggest half hour (kWh)
    out["Night_share"] = hh[:, 0:12].sum(axis=1) / df["kWh"]         ## 00:00-06:00
    out["Evening_share"] = hh[:, 32:44].sum(axis=1) / df["kWh"]      ## 16:00-22:00

    ## table with 1 row per day and 1 column per home, missing days stay NaN,
    ## so "yesterday" is really yesterday
    table = df.pivot(index="day", columns="LCLid", values="kWh").asfreq("D")
    parts = {
        "Usage_yesterday": table.shift(1),
        "Usage_same_weekday": table.shift(6),       ## tomorrow is the same weekday
        "Mean_7d": table.rolling(7).mean(),
        "Std_7d": table.rolling(7).std(),
        "kWh_tomorrow": table.shift(-1),
    }
    for name, t in parts.items():
        out = out.merge(t.stack().rename(name).reset_index(), on=["LCLid", "day"], how="left")

    ## calendar and weather of tomorrow
    tomorrow = out["day"] + pd.Timedelta(days=1)
    out["Temp_tomorrow"] = tomorrow.map(load_weather())
    out["DayOfWeek"] = tomorrow.dt.day_of_week        ## 0 = Monday, 6 = Sunday
    out["Month"] = tomorrow.dt.month
    out["IsWeekend"] = (out["DayOfWeek"] >= 5).astype(int)

    out = out[tomorrow.dt.year == YEAR].dropna(subset=FEATURES + ["kWh_tomorrow"])
    days = out.groupby("LCLid")["day"].transform("size")
    out = out[days >= MIN_DAYS]
    print("Rows after making features :", len(out), "from", out["LCLid"].nunique(), "homes")
    return out


def split_and_label(data):
    ## same number of random days from every home
    data = data.sample(frac=1, random_state=RANDOM_STATE).groupby("LCLid").head(DAYS_PER_HOME)
    data = data.sort_values(["LCLid", "day"]).reset_index(drop=True)

    ## split by HOME : a home is only in train or only in test.
    ## a normal random split would put the same home in both (too easy)
    split = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_idx, test_idx = next(split.split(data, groups=data["LCLid"]))
    train, test = data.loc[train_idx].copy(), data.loc[test_idx].copy()

    ## class label : 3 groups with the same size (tertiles) of the TRAIN set only
    cuts = train["kWh_tomorrow"].quantile([1 / 3, 2 / 3]).values
    for d in (train, test):
        d[TARGET] = np.digitize(d["kWh_tomorrow"], cuts)
        ## class of today, used as the simple "same as today" baseline
        d["Level_today"] = np.digitize(d["Usage_today"], cuts)

    bin_table = pd.DataFrame({"class": CLASS_NAMES,
                              "min_kWh": [0, *cuts.round(2)],
                              "max_kWh": [*cuts.round(2), round(data["kWh_tomorrow"].max(), 2)]})
    return train, test, bin_table


def load_split():
    ## used by other files : read the saved train / test csv
    ## if not found, run preprocess first
    if not (os.path.exists(TRAIN_FILE) and os.path.exists(TEST_FILE)):
        print("Train/Test file not found -> run preprocess first")
        main()
    return pd.read_csv(TRAIN_FILE), pd.read_csv(TEST_FILE)


def main():
    os.makedirs(CSV_DIR, exist_ok=True)

    data = make_features(clean_data(load_data()))
    train, test, bin_table = split_and_label(data)

    ## save the result
    bin_table.to_csv(os.path.join(CSV_DIR, "03_class_thresholds.csv"), index=False)
    train.to_csv(TRAIN_FILE, index=False, float_format="%.4f")
    test.to_csv(TEST_FILE, index=False, float_format="%.4f")

    count = pd.DataFrame({"train": train[TARGET].value_counts().sort_index(),
                          "test": test[TARGET].value_counts().sort_index()})
    count.index = CLASS_NAMES
    count.to_csv(os.path.join(CSV_DIR, "03_class_count.csv"))

    print("\nTrain :", len(train), "rows,", train["LCLid"].nunique(), "homes")
    print("Test  :", len(test), "rows,", test["LCLid"].nunique(), "homes")
    print("\n--- Class thresholds (kWh per day) ---")
    print(bin_table.to_string(index=False))
    print("\n--- Class count ---")
    print(count)
    print("\nSaved train_data.csv and test_data.csv in result_csv/")


if __name__ == "__main__":
    main()
