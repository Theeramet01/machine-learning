import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor

from prepare_data import RANDOM_STATE, ROOT


## KNN forecasting: find past days (of other homes) that look like the last 7 days of this home,
## then use the average of what happened on their next day.
K_VALUES = [5, 21, 51, 101, 201, 401]
INPUTS = ["7-day mean", "7-day mean + today", "7-day mean + today + weekend"]
OUT = ROOT / "_evaluation"


def make_input(curves, rows, name):
    ## Divide by the home's own mean, so a small and a big home with the same habit look alike.
    size = curves["mean_7d"].mean(axis=1, keepdims=True)
    parts = [curves["mean_7d"] / size]
    if "today" in name:
        parts.append(curves["today"] / size)
    if "weekend" in name:
        ## x5 makes this 0/1 value strong enough next to 96 curve values.
        parts.append(5 * rows[["IsWeekend"]].values)
    return np.hstack(parts), size


def scores(actual, forecast):
    ## Error of each half hour, and error of the whole day (kWh).
    day = forecast.sum(axis=1) - actual.sum(axis=1)
    return {"rmse_half_hour": np.sqrt(((forecast - actual) ** 2).mean()),
            "rmse_day": np.sqrt((day ** 2).mean()), "mae_day": np.abs(day).mean()}


def tune(train, curves):
    rows = []
    actual = curves["tomorrow"]
    for name in INPUTS:
        X, size = make_input(curves, train, name)
        forecast = {k: np.zeros_like(actual) for k in K_VALUES}
        for fit, val in GroupKFold(5).split(X, groups=train["LCLid"]):
            ## Search the neighbors once with the biggest K, then use the first k of them.
            knn = KNeighborsRegressor(max(K_VALUES), n_jobs=-1).fit(X[fit], actual[fit])
            near = knn.kneighbors(X[val], return_distance=False)
            ratio = (actual / size)[fit]
            for k in K_VALUES:
                forecast[k][val] = np.array([ratio[i[:k]].mean(axis=0) for i in near]) * size[val]
        rows += [{"input": name, "k": k, **scores(actual, forecast[k])} for k in K_VALUES]
    table = pd.DataFrame(rows).round(4)
    table.to_csv(OUT / "forecast_k_comparison.csv", index=False)
    print(table.to_string(index=False))
    best = table.loc[table["rmse_day"].idxmin()]
    return best["input"], int(best["k"])


def run_forecast(train, test, curves):
    name, k = tune(train, curves["train"])
    print("Best:", name, "K =", k)

    X_train, size_train = make_input(curves["train"], train, name)
    X_test, size_test = make_input(curves["test"], test, name)
    knn = KNeighborsRegressor(k, n_jobs=-1).fit(X_train, curves["train"]["tomorrow"] / size_train)
    c = curves["test"]
    forecast = {"Same as today": c["today"],
                "Same weekday last week": c["same_weekday"],
                "7-day mean": c["mean_7d"],
                "Half today, half 7-day mean": (c["today"] + c["mean_7d"]) / 2,
                f"KNN, K={k}": knn.predict(X_test) * size_test}
    summary = pd.DataFrame([{"model": m, **scores(c["tomorrow"], f)} for m, f in forecast.items()]).round(4)
    summary.to_csv(OUT / "forecast_summary.csv", index=False)
    print(summary.to_string(index=False))

    ## Is KNN really better than each simple method? Pick the test homes again 1000 times.
    error = {m: (f.sum(axis=1) - c["tomorrow"].sum(axis=1)) ** 2 for m, f in forecast.items()}
    homes = pd.DataFrame(error).groupby(test["LCLid"].values).sum().values
    count = test.groupby("LCLid").size().values
    pick = np.random.default_rng(RANDOM_STATE).integers(0, len(homes), (1000, len(homes)))
    rmse = np.sqrt(homes[pick].sum(axis=1) / count[pick].sum(axis=1)[:, None])
    rows = []
    for i, m in enumerate(list(forecast)[:-1]):
        low, high = np.percentile(rmse[:, i] - rmse[:, -1], [2.5, 97.5])
        rows.append({"compare": m + " - KNN", "rmse_day_gain": summary.loc[i, "rmse_day"] - summary["rmse_day"].iloc[-1],
                     "ci95_low": low, "ci95_high": high})
    gain = pd.DataFrame(rows).round(4)
    gain.to_csv(OUT / "forecast_bootstrap_gain.csv", index=False)
    print(gain.to_string(index=False))

    ## Save the day totals, and one example with its neighbors for the explanation plot.
    totals = test[["LCLid", "day", "kWh_tomorrow"]].copy()
    totals["knn_forecast"] = forecast[f"KNN, K={k}"].sum(axis=1)
    totals["mean_7d"] = c["mean_7d"].sum(axis=1)
    totals.to_csv(ROOT / "_result" / "forecast_day_totals.csv", index=False, float_format="%.3f")

    error = np.abs(totals["knn_forecast"] - totals["kWh_tomorrow"]) / totals["kWh_tomorrow"]
    row = int((error - error.median()).abs().idxmin())      ## a typical row, not the best one
    near = knn.kneighbors(X_test[[row]], n_neighbors=5, return_distance=False)[0]
    ratio = (curves["train"]["tomorrow"] / size_train)[near] * size_test[row]
    example = pd.DataFrame({"half_hour": range(48), "last_7_days": c["mean_7d"][row],
                            "actual": c["tomorrow"][row], "forecast": forecast[f"KNN, K={k}"][row]})
    for i in range(5):
        example[f"neighbor_{i + 1}"] = ratio[i]
    example.round(4).to_csv(ROOT / "_result" / "forecast_example.csv", index=False)
    pd.DataFrame({"half_hour": range(48), "actual": c["tomorrow"].mean(axis=0),
                  "forecast": forecast[f"KNN, K={k}"].mean(axis=0)}).round(4).to_csv(
        ROOT / "_result" / "forecast_mean_curve.csv", index=False)
