## =============================================================
## fine_tune.py
## Step 5 : Find the best parameters for Decision Tree
##          using GridSearchCV (5-fold cross validation)
## The folds are also split by home, the same way as train / test
## Can run alone : python fine_tune.py
## =============================================================

import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold

from load_data import CSV_DIR
from preprocess import load_split, FEATURES, TARGET, RANDOM_STATE
from decision_tree import (PLOT_DIR, MODEL_DIR, train_decision_tree,
                           plot_feature_importance, plot_tree_top)

BEST_MODEL_FILE = os.path.join(MODEL_DIR, "dt_best.pkl")

## ----- parameters to search : 2 * 8 * 3 * 4 = 192 models x 5 folds -----
PARAM_GRID = {
    "criterion": ["gini", "entropy"],
    "max_depth": [3, 4, 5, 6, 8, 10, 15, None],
    "min_samples_split": [2, 20, 50],
    "min_samples_leaf": [1, 20, 50, 100],
}


def grid_search(train, param_grid):
    dt = DecisionTreeClassifier(random_state=RANDOM_STATE)
    grid = GridSearchCV(dt, param_grid, cv=GroupKFold(n_splits=5), scoring="accuracy",
                        n_jobs=-1, return_train_score=True)
    grid.fit(train[FEATURES], train[TARGET], groups=train["LCLid"])
    return grid


def parameter_effect(cv_result):
    ## best CV accuracy that each value of each parameter can reach
    rows = []
    for p in PARAM_GRID:
        values = [str(params[p]) for params in cv_result["params"]]
        best = cv_result.groupby(values)["mean_test_score"].max()
        rows += [{"parameter": p, "value": v, "best_cv_accuracy": s} for v, s in best.items()]
    return pd.DataFrame(rows).round(4)


def plot_depth_curve(curve):
    plt.figure(figsize=(9, 5))
    plt.plot(curve["max_depth"], curve["train_accuracy"], marker="o", label="Train")
    plt.plot(curve["max_depth"], curve["val_accuracy"], marker="o", label="Validation (5-fold)")
    plt.title("Accuracy vs max_depth (other parameters = default)")
    plt.xlabel("max_depth")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "05_depth_curve.png"), dpi=120)
    plt.close()


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    train, _ = load_split()

    print("Start grid search ...")
    grid = grid_search(train, PARAM_GRID)
    print("Best parameters  :", grid.best_params_)
    print("Best CV accuracy : %.4f" % grid.best_score_)

    ## save all grid search results
    cv_result = pd.DataFrame(grid.cv_results_)
    keep = ["param_" + p for p in PARAM_GRID]
    keep += ["mean_train_score", "mean_test_score", "std_test_score", "rank_test_score"]
    cv_result[keep].sort_values("rank_test_score").round(4).to_csv(
        os.path.join(CSV_DIR, "05_grid_search_result.csv"), index=False)
    pd.DataFrame([{**grid.best_params_, "best_cv_accuracy": round(grid.best_score_, 4)}]).to_csv(
        os.path.join(CSV_DIR, "05_best_params.csv"), index=False)
    effect = parameter_effect(cv_result)
    effect.to_csv(os.path.join(CSV_DIR, "05_parameter_effect.csv"), index=False)
    print("\n--- Effect of each parameter ---")
    print(effect.to_string(index=False))

    ## change only max_depth to see underfitting / overfitting
    depth = pd.DataFrame(grid_search(train, {"max_depth": list(range(1, 21))}).cv_results_)
    curve = pd.DataFrame({"max_depth": depth["param_max_depth"].astype(int),
                          "train_accuracy": depth["mean_train_score"],
                          "val_accuracy": depth["mean_test_score"]}).round(4)
    curve.to_csv(os.path.join(CSV_DIR, "05_depth_curve.csv"), index=False)
    plot_depth_curve(curve)

    ## train the final model with the best parameters on all training data
    model = train_decision_tree(train[FEATURES], train[TARGET], grid.best_params_)
    imp = plot_feature_importance(model, "05_best_feature_importance.png",
                                  "Feature importance (tuned tree)")
    imp.sort_values(ascending=False).round(4).to_csv(
        os.path.join(CSV_DIR, "05_best_feature_importance.csv"), header=["importance"])
    plot_tree_top(model, "05_best_tree.png", "Tuned Decision Tree (top levels)")

    joblib.dump(model, BEST_MODEL_FILE)
    print("\nSaved model to model/dt_best.pkl")


if __name__ == "__main__":
    main()
