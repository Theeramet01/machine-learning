## =============================================================
## decision_tree.py
## Step 4 : Train a basic Decision Tree (default parameters)
##          This is the baseline model before fine tuning
## Can run alone : python decision_tree.py
## =============================================================

import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, f1_score

from load_data import BASE_DIR, CSV_DIR
from preprocess import load_split, FEATURES, TARGET, CLASS_NAMES, RANDOM_STATE

PLOT_DIR = os.path.join(BASE_DIR, "result_plot")
MODEL_DIR = os.path.join(BASE_DIR, "model")
BASE_MODEL_FILE = os.path.join(MODEL_DIR, "dt_base.pkl")


def train_decision_tree(X_train, y_train, params=None):
    ## params = dict of parameters (None = use default)
    ## a tree compares one feature with one number, so scaling is not needed
    model = DecisionTreeClassifier(random_state=RANDOM_STATE, **(params or {}))
    model.fit(X_train, y_train)
    return model


def evaluate(model, X, y):
    ## return accuracy and macro f1-score
    y_pred = model.predict(X)
    return accuracy_score(y, y_pred), f1_score(y, y_pred, average="macro")


def plot_feature_importance(model, file_name, title):
    imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
    plt.figure(figsize=(8, 5))
    plt.barh(imp.index, imp.values, color="teal")
    plt.title(title)
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, file_name), dpi=120)
    plt.close()
    return imp


def plot_tree_top(model, file_name, title, depth=2):
    ## the full tree is too big, so show only the top levels
    plt.figure(figsize=(18, 8))
    plot_tree(model, feature_names=FEATURES, class_names=CLASS_NAMES,
              filled=True, rounded=True, max_depth=depth, fontsize=10)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, file_name), dpi=120)
    plt.close()


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    train, test = load_split()
    model = train_decision_tree(train[FEATURES], train[TARGET])
    train_acc, train_f1 = evaluate(model, train[FEATURES], train[TARGET])
    test_acc, test_f1 = evaluate(model, test[FEATURES], test[TARGET])

    result = pd.DataFrame([{"model": "baseline",
                            "depth": model.get_depth(), "n_leaves": model.get_n_leaves(),
                            "train_accuracy": train_acc, "train_f1": train_f1,
                            "test_accuracy": test_acc, "test_f1": test_f1}]).round(4)
    print("--- Baseline Decision Tree ---")
    print(result.to_string(index=False))
    ## if train accuracy is much higher than test accuracy -> overfitting

    ## save the result
    result.to_csv(os.path.join(CSV_DIR, "04_baseline_result.csv"), index=False)
    imp = plot_feature_importance(model, "04_baseline_feature_importance.png",
                                  "Feature importance (baseline tree)")
    imp.sort_values(ascending=False).round(4).to_csv(
        os.path.join(CSV_DIR, "04_baseline_feature_importance.csv"), header=["importance"])

    joblib.dump(model, BASE_MODEL_FILE)
    print("\nSaved model to model/dt_base.pkl")


if __name__ == "__main__":
    main()
