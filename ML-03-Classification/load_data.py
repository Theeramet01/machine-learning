## =============================================================
## load_data.py
## Step 1 : Load the smart meter files from the data_ folder
## Dataset : Smart meters in London (half-hourly energy, kWh)
##           1 row = 1 home in 1 day, hh_0 ... hh_47 = 48 half hours
## Can run alone : python load_data.py
## =============================================================

import glob
import os
import pandas as pd

## ----- folder settings -----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data_")
CSV_DIR = os.path.join(BASE_DIR, "result_csv")
HH_COLS = ["hh_%d" % i for i in range(48)]


def load_data():
    ## download the files first if they are not here
    if not glob.glob(os.path.join(DATA_DIR, "block_*.csv")):
        print("Data not found -> download first")
        import download_data
        download_data.main()

    files = sorted(glob.glob(os.path.join(DATA_DIR, "block_*.csv")))
    print("Loading", len(files), "block files ...")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["day"] = pd.to_datetime(df["day"])

    ## add home information : tariff and ACORN group (social group of the area)
    info = pd.read_csv(os.path.join(DATA_DIR, "informations_households.csv"))
    df = df.merge(info[["LCLid", "stdorToU", "Acorn_grouped"]], on="LCLid", how="left")

    print("Data shape :", df.shape)
    return df


def load_weather():
    ## average temperature of each day in London
    w = pd.read_csv(os.path.join(DATA_DIR, "weather_daily_darksky.csv"))
    ## in summer time the day starts at 23:00 UTC of the day before -> add 1 hour
    w["day"] = (pd.to_datetime(w["time"]) + pd.Timedelta(hours=1)).dt.normalize()
    w["Temp"] = (w["temperatureMax"] + w["temperatureMin"]) / 2
    return w.drop_duplicates("day").set_index("day")["Temp"].sort_index()


def data_summary(df):
    ## make a simple summary table
    total = df[HH_COLS].sum(axis=1)
    return pd.DataFrame({
        "item": ["rows (home-days)", "homes", "first day", "last day",
                 "missing values", "days with zero usage",
                 "mean kWh per day", "median kWh per day", "max kWh per day"],
        "value": [len(df), df["LCLid"].nunique(), df["day"].min().date(), df["day"].max().date(),
                  int(df[HH_COLS].isna().sum().sum()), int((total == 0).sum()),
                  round(total.mean(), 2), round(total.median(), 2), round(total.max(), 2)]})


def main():
    os.makedirs(CSV_DIR, exist_ok=True)

    df = load_data()
    print("\n--- First 5 rows ---")
    print(df.head())

    summary = data_summary(df)
    print("\n--- Data summary ---")
    print(summary.to_string(index=False))

    ## save the result
    summary.to_csv(os.path.join(CSV_DIR, "01_data_summary.csv"), index=False)
    df.head(20).to_csv(os.path.join(CSV_DIR, "01_data_head.csv"), index=False)
    print("\nSaved summary to result_csv/01_data_summary.csv")


if __name__ == "__main__":
    main()
