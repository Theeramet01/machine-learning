## =============================================================
## run_proj.py
## Run the whole project step by step
## python run_proj.py
## =============================================================

import time

import download_data
import load_data
import plot_data
import preprocess
import decision_tree
import fine_tune
import dt_test


def run_step(name, func):
    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)
    start = time.time()
    func()
    print(">> done in %.1f sec" % (time.time() - start))


def main():
    total = time.time()

    run_step("STEP 0 : Download data", download_data.main)
    run_step("STEP 1 : Load data", load_data.main)
    run_step("STEP 2 : Plot data (EDA)", plot_data.main)
    run_step("STEP 3 : Preprocess", preprocess.main)
    run_step("STEP 4 : Train baseline Decision Tree", decision_tree.main)
    run_step("STEP 5 : Fine tune parameters", fine_tune.main)
    run_step("STEP 6 : Test models", dt_test.main)

    print("\nAll steps finished in %.1f sec" % (time.time() - total))
    print("See results in result_csv/ and result_plot/")


if __name__ == "__main__":
    main()
