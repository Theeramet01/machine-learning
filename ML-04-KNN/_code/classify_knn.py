import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from prepare_data import FEATURES, RANDOM_STATE, ROOT, USAGE_FEATURES


K_VALUES = [1, 5, 11, 21, 51, 101, 201]
FEATURE_SETS = {
    "all 12": FEATURES,
    "6 usage": USAGE_FEATURES,
    "4 usage": ["Mean_7d", "Usage_today", "Usage_yesterday", "Usage_same_weekday"],
}
CLASS_NAMES = {2: ["Low", "High"], 3: ["Low", "Medium", "High"],
               4: ["Very Low", "Low", "High", "Very High"]}
OUT = ROOT / "_evaluation"


def make_knn(k, scale, weights="uniform", metric="euclidean"):
    knn = KNeighborsClassifier(n_neighbors=k, weights=weights, metric=metric, n_jobs=-1)
    return make_pipeline(StandardScaler(), knn) if scale else make_pipeline(knn)


def cv_accuracy(model, X, y, homes):
    ## 5 folds, split by home like the test set.
    return cross_val_score(model, X, y, groups=homes, cv=GroupKFold(5)).mean()


def make_labels(train, values, classes):
    ## Equal-size groups. The cut points come from the training set only.
    cuts = train["kWh_tomorrow"].quantile(np.arange(1, classes) / classes).values
    return np.digitize(values, cuts), cuts


def tune(train, y):
    ## Step 1: features, scaling and K.
    rows = []
    for name, columns in FEATURE_SETS.items():
        for scale in [False, True]:
            for k in K_VALUES:
                score = cv_accuracy(make_knn(k, scale), train[columns], y, train["LCLid"])
                rows.append({"features": name, "scaled": scale, "k": k, "cv_accuracy": score})
    step1 = pd.DataFrame(rows).round(4)
    step1.to_csv(OUT / "k_comparison.csv", index=False)
    print(step1.pivot_table(index=["features", "scaled"], columns="k", values="cv_accuracy"))
    best = step1.loc[step1["cv_accuracy"].idxmax()]
    columns, scale = FEATURE_SETS[best["features"]], bool(best["scaled"])

    ## Step 2: how neighbors vote and how distance is measured.
    rows = []
    for weights in ["uniform", "distance"]:
        for metric in ["euclidean", "manhattan"]:
            for k in [21, 51, 101]:
                score = cv_accuracy(make_knn(k, scale, weights, metric), train[columns], y, train["LCLid"])
                rows.append({"weights": weights, "metric": metric, "k": k, "cv_accuracy": score})
    step2 = pd.DataFrame(rows).round(4)
    step2.to_csv(OUT / "weights_metric_comparison.csv", index=False)
    print(step2.to_string(index=False))
    top = step2.loc[step2["cv_accuracy"].idxmax()]
    params = {"k": int(top["k"]), "scale": scale, "weights": top["weights"], "metric": top["metric"]}
    pd.DataFrame([{"features": best["features"], **params, "cv_accuracy": top["cv_accuracy"]}]).to_csv(
        OUT / "best_params.csv", index=False)
    print("Best:", best["features"], params)
    return columns, params


def bootstrap_gain(test, right_a, right_b, n=1000):
    ## Days of one home are not independent, so whole homes are picked again.
    gain = pd.Series(right_a.astype(int) - right_b.astype(int))
    homes = gain.groupby(test["LCLid"].values).agg(["sum", "size"]).values
    rng = np.random.default_rng(RANDOM_STATE)
    pick = homes[rng.integers(0, len(homes), (n, len(homes)))].sum(axis=1)
    low, high = np.percentile(pick[:, 0] / pick[:, 1], [2.5, 97.5])
    return {"accuracy_gain": gain.mean(), "ci95_low": low, "ci95_high": high}


def run_classification(train, test):
    y, _ = make_labels(train, train["kWh_tomorrow"], 3)
    columns, params = tune(train, y)

    summary, thresholds, predictions = [], [], test[["LCLid", "day", "kWh_tomorrow"]].copy()
    for classes, names in CLASS_NAMES.items():
        y_train, cuts = make_labels(train, train["kWh_tomorrow"], classes)
        y_test, _ = make_labels(train, test["kWh_tomorrow"], classes)
        today, _ = make_labels(train, test["Usage_today"], classes)
        thresholds += [{"classes": classes, "boundary": i + 1, "kWh": c} for i, c in enumerate(cuts)]

        guess = {
            "Same as today": today,
            ## Best tree of ML-03, trained here again on the same rows.
            "Decision Tree (ML-03)": DecisionTreeClassifier(
                criterion="entropy", max_depth=6, min_samples_leaf=50, random_state=RANDOM_STATE
            ).fit(train[FEATURES], y_train).predict(test[FEATURES]),
            "KNN, K=1": make_knn(1, params["scale"]).fit(train[columns], y_train).predict(test[columns]),
            "KNN, tuned": make_knn(**params).fit(train[columns], y_train).predict(test[columns]),
        }
        for model, p in guess.items():
            summary.append({"classes": classes, "model": model, "accuracy": accuracy_score(y_test, p),
                            "macro_f1": f1_score(y_test, p, average="macro")})

        report = classification_report(y_test, guess["KNN, tuned"], target_names=names, output_dict=True)
        pd.DataFrame(report).T.round(4).to_csv(OUT / f"report_{classes}_classes.csv")
        pd.DataFrame(confusion_matrix(y_test, guess["KNN, tuned"]), index=names, columns=names).to_csv(
            OUT / f"confusion_matrix_{classes}_classes.csv", index_label="actual")
        predictions[f"actual_{classes}"], predictions[f"knn_{classes}"] = y_test, guess["KNN, tuned"]

        if classes == 3:
            right = {m: p == y_test for m, p in guess.items()}
            gain = [{"compare": "KNN tuned - " + m, **bootstrap_gain(test, right["KNN, tuned"], right[m])}
                    for m in ["Same as today", "Decision Tree (ML-03)", "KNN, K=1"]]
            pd.DataFrame(gain).round(4).to_csv(OUT / "bootstrap_gain.csv", index=False)
            changed = today != y_test
            pd.DataFrame([{"test_rows": label, "rows": int(m.sum()),
                           **{k: v[m].mean() for k, v in right.items()}}
                          for label, m in [("level stays the same", ~changed), ("level changes", changed)]]
                         ).round(4).to_csv(OUT / "accuracy_by_change.csv", index=False)

    summary = pd.DataFrame(summary).round(4)
    summary.to_csv(OUT / "classification_summary.csv", index=False)
    pd.DataFrame(thresholds).round(3).to_csv(OUT / "label_thresholds.csv", index=False)
    predictions.to_csv(ROOT / "_result" / "classification_predictions.csv", index=False,
                       float_format="%.3f")
    print(summary.to_string(index=False))
    for name in ["bootstrap_gain", "accuracy_by_change"]:
        print(pd.read_csv(OUT / f"{name}.csv").to_string(index=False))
