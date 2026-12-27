import time

import download_data
from prepare_data import ROOT, prepare_data
from classify_knn import run_classification
from forecast_knn import run_forecast
from plot_results import plot_all


def main():
    start = time.time()
    for folder in ["_result", "_evaluation", "_plot_result"]:
        (ROOT / folder).mkdir(exist_ok=True)

    print("\n=== 1. Download and prepare data ===")
    download_data.main()
    train, test, curves = prepare_data()

    print("\n=== 2. Classification: usage level of tomorrow ===")
    run_classification(train, test)

    print("\n=== 3. Forecasting: energy of tomorrow, every half hour ===")
    run_forecast(train, test, curves)

    print("\n=== 4. Plots ===")
    plot_all()
    print("Finished in %.0f seconds. See _evaluation, _result and _plot_result." % (time.time() - start))


if __name__ == "__main__":
    main()
