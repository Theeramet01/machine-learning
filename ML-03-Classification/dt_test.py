## =============================================================
## dt_test.py
## Step 6 : Test the models on homes that the model never saw
##   6.1 "same as today" rule vs baseline tree vs tuned tree vs Random Forest
##   6.2 Is the tuned tree really better than the simple rule?
##       (bootstrap : pick the test homes again 1000 times)
##   6.3 Accuracy for days when the level changes, and for each ACORN group
##   6.4 Binary (High or not) vs 3 classes
## Can run alone : python dt_test.py
## =============================================================

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             classification_report, ConfusionMatrixDisplay)

from load_data import CSV_DIR
from preprocess import load_split, FEATURES, TARGET, CLASS_NAMES, RANDOM_STATE
from decision_tree import PLOT_DIR, BASE_MODEL_FILE, train_decision_tree
from fine_tune import BEST_MODEL_FILE


def load_model(path):
    ## if model file not found, run the script that makes it
    if not os.path.exists(path):
        print("Model not found -> train it first")
        import decision_tree
        import fine_tune
        (decision_tree if path == BASE_MODEL_FILE else fine_tune).main()
    return joblib.load(path)


def scores(y, pred, name, average="macro"):
    return {"model": name,
            "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, average=average),
            "recall": recall_score(y, pred, average=average),
            "f1": f1_score(y, pred, average=average)}


def bootstrap_gain(test, pred_a, pred_b, n=1000):
    ## accuracy(a) - accuracy(b), days of one home are not independent
    ## -> pick whole homes, not single rows
    gain = pd.Series((pred_a == test[TARGET]).astype(int) - (pred_b == test[TARGET]).astype(int))
    home = gain.groupby(test["LCLid"].values).agg(["sum", "size"]).values
    rng = np.random.default_rng(RANDOM_STATE)
    pick = home[rng.integers(0, len(home), (n, len(home)))].sum(axis=1)
    return gain.mean(), *np.percentile(pick[:, 0] / pick[:, 1], [2.5, 97.5])


def plot_confusion(y, preds):
    fig, axes = plt.subplots(1, len(preds), figsize=(6 * len(preds), 5))
    for ax, (name, pred) in zip(axes, preds.items()):
        ConfusionMatrixDisplay.from_predictions(y, pred, display_labels=CLASS_NAMES,
                                                cmap="Blues", colorbar=False, ax=ax)
        ax.set_title(name)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "06_confusion_matrix.png"), dpi=120)
    plt.close()


def plot_compare(compare):
    ax = compare.set_index("model")[["accuracy", "precision", "recall", "f1"]].T.plot(
        kind="bar", figsize=(11, 5), width=0.8, color=["lightgray", "gray", "seagreen", "steelblue"])
    for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", fontsize=8)
    plt.title("Compare models (test set = new homes)")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=0)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "06_compare_models.png"), dpi=120)
    plt.close()


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)
    train, test = load_split()
    X, y = test[FEATURES], test[TARGET]
    base, best = load_model(BASE_MODEL_FILE), load_model(BEST_MODEL_FILE)
    forest = RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=-1,
                                    random_state=RANDOM_STATE).fit(train[FEATURES], train[TARGET])

    ## ---------- 6.1 compare models ----------
    preds = {"Same as today": test["Level_today"].values,
             "Tree baseline": base.predict(X),
             "Tree tuned": best.predict(X),
             "Random Forest": forest.predict(X)}
    compare = pd.DataFrame([scores(y, p, n) for n, p in preds.items()]).round(4)
    compare["depth"] = [np.nan, base.get_depth(), best.get_depth(), np.nan]
    compare["n_leaves"] = [np.nan, base.get_n_leaves(), best.get_n_leaves(), np.nan]
    compare.to_csv(os.path.join(CSV_DIR, "06_compare_models.csv"), index=False)
    print("--- Compare models ---")
    print(compare.to_string(index=False))

    report = classification_report(y, preds["Tree tuned"], target_names=CLASS_NAMES, output_dict=True)
    report = pd.DataFrame(report).T.round(4)
    report.to_csv(os.path.join(CSV_DIR, "06_report_tuned.csv"))
    print("\n--- Tuned tree, each class ---")
    print(report)
    plot_compare(compare)
    plot_confusion(y, {n: preds[n] for n in ["Same as today", "Tree baseline", "Tree tuned"]})

    ## ---------- 6.2 is the difference real? ----------
    rows = []
    for a, b in [("Tree tuned", "Same as today"), ("Tree tuned", "Tree baseline"),
                 ("Random Forest", "Tree tuned")]:
        gain, low, high = bootstrap_gain(test, preds[a], preds[b])
        rows.append({"compare": a + " - " + b, "accuracy_gain": gain, "ci95_low": low, "ci95_high": high})
    boot = pd.DataFrame(rows).round(4)
    boot.to_csv(os.path.join(CSV_DIR, "06_bootstrap_gain.csv"), index=False)
    print("\n--- Accuracy gain (95% interval from 1000 bootstraps of homes) ---")
    print(boot.to_string(index=False))

    ## ---------- 6.3 where does the model make mistakes? ----------
    ok = pd.DataFrame({n: p == y for n, p in preds.items()})
    change = np.where(test["Level_today"] == y, "level stays the same", "level changes")
    detail = pd.concat([ok.groupby(change).mean().assign(rows=ok.groupby(change).size()),
                        ok.groupby(test["Acorn_grouped"]).mean().assign(
                            rows=ok.groupby(test["Acorn_grouped"]).size())]).round(4)
    detail.to_csv(os.path.join(CSV_DIR, "06_accuracy_by_group.csv"), index_label="group")
    print("\n--- Accuracy by group ---")
    print(detail)

    ## ---------- 6.4 binary vs 3 classes ----------
    y_bin = (y == 2).astype(int)
    params = {k: best.get_params()[k] for k in ["criterion", "max_depth", "min_samples_split", "min_samples_leaf"]}
    tree_bin = train_decision_tree(train[FEATURES], (train[TARGET] == 2).astype(int), params)
    binary = pd.DataFrame([
        {"model": "Binary: always 'not High'", "accuracy": (y_bin == 0).mean(), "precision": 0, "recall": 0, "f1": 0},
        scores(y_bin, (test["Level_today"] == 2).astype(int), "Binary: same as today", "binary"),
        scores(y_bin, tree_bin.predict(X), "Binary: tuned tree", "binary"),
        scores(y, preds["Tree tuned"], "3 classes: tuned tree")]).round(4)
    binary.to_csv(os.path.join(CSV_DIR, "06_binary_vs_multiclass.csv"), index=False)
    print("\n--- Binary (High or not) vs 3 classes ---")
    print(binary.to_string(index=False))


if __name__ == "__main__":
    main()
