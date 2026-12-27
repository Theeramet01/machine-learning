from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


ROOT = Path(__file__).resolve().parents[1]
HH_COLS = [f"hh_{i}" for i in range(48)]     ## 48 half hours of one day (kWh)
YEAR = 2013
DAYS_PER_HOME = 80      ## random days per home
MIN_DAYS = 200          ## homes with less good days are removed
RANDOM_STATE = 42

## Everything is known today, except the temperature of tomorrow (weather forecast).
USAGE_FEATURES = ["Usage_today", "Usage_yesterday", "Usage_same_weekday",
                  "Mean_7d", "Std_7d", "Peak_today"]
OTHER_FEATURES = ["Night_share", "Evening_share", "Temp_tomorrow",
                  "DayOfWeek", "Month", "IsWeekend"]
FEATURES = USAGE_FEATURES + OTHER_FEATURES


def load_days():
    ## 1 row = 1 home on 1 day. Keep the standard tariff and days with real usage.
    files = sorted((ROOT / "_data").glob("block_*.csv"))
    data = pd.concat([pd.read_csv(f, parse_dates=["day"]) for f in files], ignore_index=True)
    homes = pd.read_csv(ROOT / "_data" / "informations_households.csv")
    standard = homes.loc[homes["stdorToU"] == "Std", "LCLid"]
    raw_rows, raw_homes = len(data), data["LCLid"].nunique()

    data = data[data["LCLid"].isin(standard)].copy()
    standard_rows = len(data)
    data["kWh"] = data[HH_COLS].sum(axis=1)
    data = data[(data["kWh"] > 0) & data[HH_COLS].notna().all(axis=1)]
    quality = {"raw_rows": raw_rows, "raw_homes": raw_homes,
               "standard_tariff_homes": data["LCLid"].nunique(),
               "removed_zero_or_missing_days": standard_rows - len(data)}
    return data.sort_values(["LCLid", "day"]).reset_index(drop=True), quality


def load_temperature():
    w = pd.read_csv(ROOT / "_data" / "weather_daily_darksky.csv", parse_dates=["time"])
    ## In summer time the day starts at 23:00 UTC of the day before, so add 1 hour.
    w["day"] = (w["time"] + pd.Timedelta(hours=1)).dt.normalize()
    w["temp"] = (w["temperatureMax"] + w["temperatureMin"]) / 2
    return w.drop_duplicates("day").set_index("day")["temp"]


def make_features(data):
    hh = data[HH_COLS].values
    out = data[["LCLid", "day"]].copy()
    out["Usage_today"] = data["kWh"]
    out["Peak_today"] = hh.max(axis=1)
    out["Night_share"] = hh[:, 0:12].sum(axis=1) / data["kWh"]        ## 00:00-06:00
    out["Evening_share"] = hh[:, 32:44].sum(axis=1) / data["kWh"]     ## 16:00-22:00

    ## One row per calendar day, so missing days stay missing and never shift the history.
    table = data.pivot(index="day", columns="LCLid", values="kWh").asfreq("D")
    history = {"Usage_yesterday": table.shift(1),
               "Usage_same_weekday": table.shift(6),       ## same weekday as tomorrow
               "Mean_7d": table.rolling(7).mean(),
               "Std_7d": table.rolling(7).std(),
               "kWh_tomorrow": table.shift(-1)}
    for name, values in history.items():
        out = out.merge(values.stack().rename(name).reset_index(), on=["LCLid", "day"], how="left")

    tomorrow = out["day"] + pd.Timedelta(days=1)
    out["Temp_tomorrow"] = tomorrow.map(load_temperature())
    out["DayOfWeek"] = tomorrow.dt.day_of_week
    out["Month"] = tomorrow.dt.month
    out["IsWeekend"] = (out["DayOfWeek"] >= 5).astype(int)

    out = out[tomorrow.dt.year == YEAR].dropna()
    return out[out.groupby("LCLid")["day"].transform("size") >= MIN_DAYS]


def get_curves(data, rows):
    ## Half-hourly curves around "today" for every row, shape (rows, 48).
    table = data.set_index(["LCLid", "day"])[HH_COLS].astype("float32")

    def day(offset):
        keys = pd.MultiIndex.from_arrays([rows["LCLid"], rows["day"] + pd.Timedelta(days=offset)])
        return table.reindex(keys).values

    return {"today": day(0),
            "same_weekday": day(-6),
            "mean_7d": np.mean([day(-i) for i in range(7)], axis=0),
            "tomorrow": day(1)}


def prepare_data():
    data, quality = load_days()
    rows = make_features(data)
    rows = rows.sample(frac=1, random_state=RANDOM_STATE).groupby("LCLid").head(DAYS_PER_HOME)
    rows = rows.sort_values(["LCLid", "day"]).reset_index(drop=True)

    ## Split by HOME: test homes are never seen in training.
    ## Same rows and same split as ML-03, so KNN and Decision Tree can be compared.
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_id, test_id = next(split.split(rows, groups=rows["LCLid"]))
    train, test = rows.loc[train_id].reset_index(drop=True), rows.loc[test_id].reset_index(drop=True)
    curves = {"train": get_curves(data, train), "test": get_curves(data, test)}

    quality.update({"train_homes": train["LCLid"].nunique(), "train_rows": len(train),
                    "test_homes": test["LCLid"].nunique(), "test_rows": len(test)})
    quality = pd.Series(quality, name="value")
    quality.to_csv(ROOT / "_evaluation" / "data_quality.csv", index_label="item")
    print(quality.to_string())
    return train, test, curves
