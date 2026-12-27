# ML-04-KNN

> 🇹🇭 **คำอธิบายภาษาไทย:** [README_TH.md](README_TH.md)

Smart Meter KNN is a Python project that uses K-Nearest Neighbors (KNN) for two jobs on the same data: **classification** (will this home use Low, Medium or High energy tomorrow?) and **forecasting** (how many kWh in each half hour of tomorrow?). It includes data download, preprocessing, parameter tuning, testing on homes that the model has never seen, and a comparison with the Decision Tree of [ML-03](../ML-03-Classification). Results are saved as `.csv` files and displayed using graphs.

### Dataset and Experiment Setup

| Setting | Value |
| --- | --- |
| Dataset | [Smart meters in London (Kaggle)](https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london) |
| Raw data used | 12 of 112 blocks: 367,640 home-days, 600 homes, 48 half-hourly values per day + daily weather |
| Cleaning | Keep the 488 homes with the standard tariff and real usage, remove 2,525 days with zero or missing usage, keep homes with at least 200 good days in 2013 → 450 homes |
| Sampling | 80 random days of 2013 per home → 36,000 rows |
| Train / Test | 80 / 20 **split by home**: 360 homes (28,800 rows) / 90 other homes (7,200 rows), the same rows as ML-03 |
| Tuning | 5-fold cross validation on the training homes, folds also split by home |
| Classification | KNeighborsClassifier; label = energy of tomorrow in 2, 3 or 4 equal-size groups (cut points from the train set) |
| Forecasting | KNeighborsRegressor with 48 outputs (one per half hour) |
| Metrics | Accuracy, macro F1, confusion matrix; RMSE and MAE; 95% bootstrap interval |

**What is different from a basic example?**

- KNN is used for **both** classification and forecasting.
- It predicts **tomorrow**, on **new homes**, not the current hour of a known home.
- Every score is compared with simple rules such as "same as today", and with the Decision Tree of ML-03.

## How KNN Works

KNN has almost no training: it stores all training rows. For a new row it (1) measures the distance to every stored row, (2) takes the K nearest ones, and (3) lets them **vote** (classification) or takes their **average** (forecasting).

Similar data can be useful in many fields:

| Data | Classification | Forecasting |
|---|---|---|
| EEG (brain) | Seizure or normal, from similar brain waves | – |
| ECG (heart) | Type of heartbeat, from similar beat shapes | – |
| Machine | Normal or faulty, from similar vibration | Remaining life, from similar machines |
| Electricity use | Usage level (this project) | Load curve of tomorrow (this project) |

## Workflow

```mermaid
flowchart TD
    A[download_data.py<br/>12 blocks + weather] --> B[prepare_data.py<br/>clean, features, daily curves]
    B --> C{Split by home}
    C -->|360 homes| D[classify_knn.py<br/>tune features, scaling, K,<br/>weights, distance]
    C -->|360 homes| E[forecast_knn.py<br/>tune input and K]
    D --> F[Vote of 51 neighbors<br/>= level of tomorrow]
    E --> G[Average next day of 51 neighbors<br/>= curve of tomorrow]
    C -->|90 new homes| F
    C -->|90 new homes| G
    F --> H[Accuracy, F1, confusion matrix]
    G --> I[RMSE, MAE]
    H --> J[plot_results.py]
    I --> J
```

## Project Structure

```text
ML-04-KNN/
|-- KNN_main.py                ## Runs the whole project
|-- _code/
|   |-- main.py                ## Coordinates all steps
|   |-- download_data.py       ## Kaggle -> _data (no account needed)
|   |-- prepare_data.py        ## Clean, features, split by home
|   |-- classify_knn.py        ## Tune and test the KNN classifier
|   |-- forecast_knn.py        ## Tune and test the KNN forecast
|   `-- plot_results.py        ## Graphs
|-- _data/                     ## Raw data (170 MB, downloaded, ignored by Git)
|-- _evaluation/               ## Scores, tuning tables, confusion matrices
|-- _plot_result/              ## PNG figures
|-- _result/                   ## Predictions
|-- requirements.txt
`-- README.md
```

## Part 1: Classification

### Performance on 90 New Homes (accuracy)

| Model | 2 classes | 3 classes | 4 classes |
|---|---:|---:|---:|
| Rule: same as today | 0.876 | 0.812 | 0.723 |
| KNN, K = 1 | 0.855 | 0.772 | 0.687 |
| Decision Tree (ML-03 settings) | 0.895 | 0.840 | 0.764 |
| **KNN, tuned (K = 51)** | **0.896** | **0.843** | **0.767** |

| Class (tuned KNN, 3 classes) | Range (kWh per day) | Precision | Recall | F1 |
|---|---|---:|---:|---:|
| Low | < 6.08 | 0.903 | 0.877 | 0.890 |
| Medium | 6.08 – 11.50 | 0.739 | 0.791 | 0.764 |
| High | > 11.50 | 0.886 | 0.855 | 0.870 |

| Accuracy gain of tuned KNN (3 classes) | Gain | 95% interval |
|---|---:|---:|
| vs same as today | +3.1% | +2.0% to +4.1% |
| vs KNN with K = 1 | +7.1% | +5.9% to +8.2% |
| vs Decision Tree | +0.2% | −0.3% to +0.8% |

**Summary:** Tuned KNN is clearly better than the simple rule. It is **as good as** the Decision Tree: the interval contains 0, so there is no proof that one is better. More classes means more borders between classes, so the accuracy goes down.

<table>
  <tr><td align="center"><img src="_plot_result/confusion_matrices.png" alt="Confusion matrices"></td></tr>
  <tr><td align="center"><b>Confusion matrices</b><br/>Almost all errors are between neighbor classes.</td></tr>
</table>

### Tuning: Scaling Can Make KNN Worse

| Features | Scaling | Best K | CV accuracy |
|---|---|---:|---:|
| All 12 | No | 51 | 0.811 |
| All 12 | **Yes** | 51 | **0.788** |
| 6 usage features | No | 101 | 0.814 |
| 6 usage features | Yes | 51 | 0.813 |
| 4 usage features | No | 51 | 0.814 |
| **4 usage features** | **Yes** | **51** | **0.815** |

<table>
  <tr><td align="center"><img src="_plot_result/k_comparison.png" alt="K comparison"></td></tr>
</table>

Scaling is normally recommended for KNN. Here, scaling **all 12** features makes the result worse at every K. After scaling, weak features (day of week, month, night share) have the same weight in the distance as the important ones. Without scaling, the usage features have a bigger effect because their numbers vary more. The better solution is to **remove the weak features**; then scaling makes almost no difference.

A Decision Tree does not have this problem, because it chooses the useful features by itself.

| Parameter | Values tested | Effect |
|---|---|---|
| `n_neighbors` | 1, 5, 11, 21, 51, 101, 201 | Biggest effect. K = 1 copies noise (0.74). It is best around 51–101. |
| `weights` | uniform, distance | Almost the same (0.8145 vs 0.8141). |
| `metric` | euclidean, manhattan | Almost the same (0.8145 vs 0.8135). |

### Where Does It Make Mistakes?

| Test rows | Rows | Same as today | Decision Tree | KNN tuned |
|---|---:|---:|---:|---:|
| Level stays the same | 5,846 | 1.000 | 0.956 | 0.949 |
| Level changes | 1,354 | 0.000 | 0.342 | **0.383** |

When the level changes, KNN is right only 38% of the time. This is the hardest part for both models.

## Part 2: Forecasting

The idea is **"find similar days, then look at what happened next"**. The input is the 7-day mean curve and the curve of today (96 values), divided by the mean usage of the home. In this way a small home and a big home with the same habit look alike. The forecast is the average next day of the 51 nearest neighbors, multiplied by the mean usage of the home.

### Performance on 90 New Homes (lower is better)

| Method | RMSE per day (kWh) | MAE per day (kWh) | RMSE per half hour (kWh) |
|---|---:|---:|---:|
| Same weekday last week | 5.04 | 2.78 | 0.280 |
| Same as today | 4.48 | 2.37 | 0.277 |
| 7-day mean | 4.04 | 2.17 | **0.217** |
| Half today, half 7-day mean | 3.88 | 2.09 | 0.230 |
| **KNN, K = 51** | **3.85** | **2.08** | **0.217** |

| RMSE per day, gain of KNN | Gain (kWh) | 95% interval |
|---|---:|---:|
| vs same as today | 0.63 | 0.40 to 0.88 |
| vs 7-day mean | 0.19 | 0.09 to 0.32 |
| vs half today, half 7-day mean | 0.03 | −0.02 to 0.09 |

**Summary:** KNN is the only method that is among the best for **both** the day total and the half-hour curve. But the gain is small, and for the day total it is not clearly better than the simple "half today, half 7-day mean".

<table>
  <tr><td align="center"><img src="_plot_result/forecast_curve.png" alt="Forecast curves"></td></tr>
  <tr><td align="center"><b>Forecast curves</b><br/>Left: one home. The average of 51 neighbors is smooth, so it cannot show the exact time of a short peak (e.g. an oven or a kettle). Right: the mean of all rows is very close to the real curve, only the evening peak is a little too low.</td></tr>
  <tr><td align="center"><img src="_plot_result/forecast_comparison.png" alt="Forecast scores"></td></tr>
  <tr><td align="center"><b>Choosing K and comparing methods</b><br/>Adding the curve of today helps a lot. Adding a weekend flag does not help.</td></tr>
</table>

This means the forecast is more useful for a **group of homes** (planning the supply of an area) than for the exact minute-by-minute behavior of one home.

### KNN vs Decision Tree

| | KNN | Decision Tree |
|---|---|---|
| Accuracy (3 classes) | 0.843 | 0.840 |
| Training | Only stores the data | Builds the rules |
| Prediction | Slower: must search all stored rows | Very fast: a few questions |
| Weak features | Must be removed by hand | Ignored automatically |
| Explanation | "These 51 similar days..." | "If the 7-day mean > 11.9..." |

### Limitations

- Only 2013, only London, and only 12 of 112 blocks. Tested on new homes, but not on a new year.
- Training and test homes have the same calendar days, so they share the same weather. In real use, the neighbors must come from the past.
- KNN keeps all training rows. With millions of rows, it needs more memory and time.
- The usage of one home is partly random, so no method here can forecast short peaks.

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)

## Installation on Windows

Run the following PowerShell commands from the `ML-04-KNN` folder. Use **64-bit Python 3.13**.

### 1. Set Up

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### 2. Install

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Run

```powershell
.\.venv\Scripts\python.exe KNN_main.py
```

The dataset (170 MB) is downloaded automatically the first time. No Kaggle account is needed. After the download, the project takes about 1–2 minutes.

## Summary

KNN with K = 51 predicts the usage level of tomorrow with 84.3% accuracy (3 classes) on new homes, the same quality as the Decision Tree of ML-03 (84.0%) and better than "same as today" (81.2%). The same idea also forecasts the load curve of tomorrow, with an error of 3.85 kWh per day (RMSE), 5% lower than the 7-day mean. The most important lesson is that KNN depends on the **distance**: the choice of features matters more than the voting method, and scaling weak features can hurt the result.

## References

[1] Jean-Michel D. *Smart meters in London*. Kaggle dataset, from the Low Carbon London project of UK Power Networks. https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london

[2] Cover, T., & Hart, P. (1967). Nearest neighbor pattern classification. *IEEE Transactions on Information Theory, 13*(1), pp. 21–27.
