# ML-03-Classification

> 🇹🇭 **คำอธิบายภาษาไทย:** [README_TH.md](README_TH.md)

Smart Meter Classification is a Python project that uses a Decision Tree to predict how much energy a home will use **tomorrow**: Low, Medium or High. It includes data loading, data visualization, preprocessing, model training, parameter tuning and testing on homes that the model has never seen. The results are saved as .csv files and displayed using graphs.

### Dataset and Experiment Setup

| Setting | Value |
| --- | --- |
| Dataset | [Smart meters in London (Kaggle)](https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london) |
| Raw data used | 12 of 112 blocks: 367,640 home-days, 600 homes, 48 half-hourly values per day (Nov 2011 – Feb 2014) + daily weather |
| Cleaning | Keep the 489 homes with the standard price tariff, remove 2,525 days with zero or missing usage, keep homes with at least 200 good days in 2013 → 450 homes |
| Sampling | 80 random days of 2013 per home → 36,000 rows |
| Features | 12 features: usage today, yesterday and on the same weekday last week, 7-day mean and std, peak half hour, night and evening share, temperature, day of week, month, weekend |
| Class label | Energy used tomorrow, 3 equal groups (tertiles of the train set): Low < 6.08 kWh · Medium 6.08–11.50 kWh · High > 11.50 kWh |
| Train / Test | 80 / 20 **split by home**: 360 homes (28,800 rows) / 90 other homes (7,200 rows) |
| Scaling | Not needed: a tree compares one feature with one number at a time |
| Algorithm | DecisionTreeClassifier, random_state=42 |
| Tuning | GridSearchCV, 192 parameter sets, 5-fold CV split by home |
| Metrics | Accuracy, Precision, Recall, F1-score (macro), confusion matrix, bootstrap interval |

**What is different from a basic example?**

- The model predicts the **future** (tomorrow), so it can be used for planning.
- It is tested on **new homes**. With a normal random split, days of the same home would be in both train and test, and the score could look better than it really is.
- It is compared with a very simple rule, **"tomorrow = same level as today"**. A model is only useful if it beats this rule.

## Why Classification?

Classification learns from data **with labels**, then predicts the label of new data. **Binary** classification has two classes (e.g. seizure / no seizure). **Multiclass** classification has three or more (e.g. Low / Medium / High).

| Data | Example of classes | Use |
|---|---|---|
| EEG (brain) | seizure / normal, relaxed / stressed | Help doctors read long recordings |
| ECG (heart) | normal beat / types of abnormal beat | Early warning of heart disease |
| Machine | normal / worn / broken | Repair before the machine stops |
| Electricity use | Low / Medium / High | Plan power supply and give energy-saving advice |

## Workflow

```mermaid
flowchart TD
    A[download_data.py<br/>12 blocks + weather from Kaggle] --> B[load_data.py<br/>join files, summary]
    B --> C[plot_data.py<br/>EDA graphs]
    B --> D[preprocess.py<br/>clean, 12 features of today,<br/>label = usage of tomorrow]
    D --> E{Split by home}
    E -->|360 homes| F[decision_tree.py<br/>baseline tree]
    E -->|360 homes| G[fine_tune.py<br/>GridSearchCV, 5-fold by home]
    F --> H[dt_test.py]
    G --> H
    E -->|90 new homes| H
    H --> I[Accuracy, Precision, Recall, F1,<br/>confusion matrix, bootstrap, error analysis]
```

A Decision Tree learns by asking yes/no questions. At each node it tries many questions such as `Mean_7d <= 7.3`, and keeps the one that makes the two new groups as pure as possible (lowest gini or entropy). It repeats this until a stop rule such as `max_depth` is reached.

## Project Structure

```text
ML-03-Classification/
├── run_proj.py           # Runs the whole project.
├── download_data.py      # Step 0: Kaggle -> data_/ (no account needed)
├── load_data.py          # Step 1: read files -> result_csv/01_*.csv
├── plot_data.py          # Step 2: EDA graphs -> result_plot/02_*.png
├── preprocess.py         # Step 3: clean + features + label -> result_csv/train_data.csv, test_data.csv
├── decision_tree.py      # Step 4: baseline tree -> result_csv/04_*.csv, model/dt_base.pkl
├── fine_tune.py          # Step 5: GridSearchCV -> result_csv/05_*.csv, model/dt_best.pkl
├── dt_test.py            # Step 6: test + compare -> result_csv/06_*.csv, result_plot/06_*.png
├── requirements.txt      # Python packages
├── data_/                # Raw data (170 MB, downloaded by step 0)
├── result_csv/           # All output .csv files
├── result_plot/          # All output .png figures
└── model/                # Saved models (.pkl)
```

### Classification Performance (90 new homes)

| Model | Accuracy | Precision | Recall | F1 (macro) | Depth | Leaves |
|---|---:|---:|---:|---:|---:|---:|
| Rule: same as today | 0.812 | 0.809 | 0.809 | 0.809 | – | – |
| Decision Tree, baseline | 0.775 | 0.772 | 0.771 | 0.772 | 32 | 3,933 |
| **Decision Tree, tuned** | **0.840** | **0.838** | **0.838** | **0.838** | **6** | **55** |
| Random Forest (300 trees) | 0.848 | 0.847 | 0.846 | 0.847 | – | – |

| Class (tuned) | Precision | Recall | F1 |
|---|---:|---:|---:|
| Low | 0.889 | 0.895 | 0.892 |
| Medium | 0.751 | 0.756 | 0.754 |
| High | 0.873 | 0.862 | 0.867 |

| Accuracy gain | Gain | 95% interval |
|---|---:|---:|
| Tuned tree − same as today | +2.8% | +1.9% to +3.8% |
| Tuned tree − baseline tree | +6.5% | +5.4% to +7.7% |
| Random Forest − tuned tree | +0.8% | +0.3% to +1.2% |

**Summary:** The tuned tree reaches 84.0% accuracy with only 55 leaves. The baseline tree overfits (train = 1.000, test = 0.775) and is even **worse than the simple rule**. The interval of the gain does not include 0, so the improvement of the tuned tree is real, but it is small.

<table>
  <tr>
    <td align="center"><img src="result_plot/06_confusion_matrix.png" alt="Confusion matrices"></td>
  </tr>
  <tr>
    <td align="center"><b>Confusion matrix</b><br/>Most errors are between neighbor classes. The tuned tree mixes up Low and High in only 32 of 7,200 rows.</td>
  </tr>
  <tr>
    <td align="center"><img src="result_plot/05_best_tree.png" alt="Top of the tuned tree"></td>
  </tr>
  <tr>
    <td align="center"><b>Top levels of the tuned tree</b><br/>The first questions are about the 7-day mean, then about the usage of today.</td>
  </tr>
</table>

### Where Does the Model Make Mistakes?

| Test rows | Rows | Same as today | Tuned tree |
|---|---:|---:|---:|
| Level tomorrow = level today | 5,846 | 1.000 | 0.956 |
| Level tomorrow ≠ level today | 1,354 | 0.000 | **0.342** |

The 84% accuracy is mostly from days when nothing changes. When the level changes (19% of the days), the tree finds the new level only 34% of the time. This is still the reason why it beats the simple rule, which can never find a change.

The accuracy is almost the same for each social group (ACORN): 0.838 Affluent, 0.841 Comfortable, 0.839 Adversity, so the model does not work worse for one of these groups.

### Binary vs Multiclass

| Task | Model | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| Binary: High or not | Always "not High" | 0.668 | 0 | 0 | 0 |
| Binary: High or not | Same as today | 0.899 | 0.851 | 0.844 | 0.848 |
| Binary: High or not | Tuned tree | **0.913** | 0.890 | 0.842 | 0.865 |
| 3 classes | Tuned tree | 0.840 | 0.838 | 0.838 | 0.838 |

The binary task is easier because it has one border between classes, not two. The "always not High" row shows why accuracy alone is not enough: it is 66.8% accurate but never finds a High day (recall = 0). Binary scores are for the class High, 3-class scores are macro averages.

---
### Fine-Tuning Decision Tree Parameters

| Parameter | Values tested | Effect on result |
|---|---|---|
| `max_depth` | 3, 4, 5, 6, 8, 10, 15, None | Biggest effect. With other parameters at default, CV accuracy is best at depth 5 (0.810) and falls to 0.745 at depth 20. |
| `min_samples_leaf` | 1, 20, 50, 100 | Almost no effect when the depth is already limited, but it protects deep trees: with no depth limit the best CV accuracy is still 0.809. |
| `min_samples_split` | 2, 20, 50 | No effect on the best result. |
| `criterion` | gini, entropy | Almost the same (0.8107 vs 0.8115). |

**Best parameters:** `criterion=entropy`, `max_depth=6`, `min_samples_leaf=50`, `min_samples_split=2` (CV accuracy = 0.812)

<table>
  <tr>
    <td align="center" width="50%"><img src="result_plot/05_depth_curve.png" alt="Accuracy vs max_depth"></td>
    <td align="center" width="50%"><img src="result_plot/05_best_feature_importance.png" alt="Feature importance"></td>
  </tr>
  <tr>
    <td align="center"><b>Accuracy vs max_depth</b><br/>After depth 5 the train accuracy goes up but the validation accuracy goes down (overfitting).</td>
    <td align="center"><b>Feature importance (tuned)</b><br/>The 7-day mean is the most important (0.88), then the usage today (0.09).</td>
  </tr>
</table>

### Temperature: Important for the City, Not for One Home

<table>
  <tr>
    <td align="center"><img src="result_plot/02_temperature.png" alt="Usage and temperature"></td>
  </tr>
</table>

The mean usage of all homes follows the temperature very closely (correlation = −0.91). But for one home on one day the correlation is only −0.19, and the tree almost does not use it (importance < 0.001). Homes are very different from each other, and the 7-day mean already contains the effect of the season.

### Limitations

- The classes depend mostly on the size of the home. The model says "this is a high-usage home" better than "tomorrow will be unusual".
- `Temp_tomorrow` is the measured temperature. In real use it must come from a weather forecast. The tree almost does not use it, so this should have little effect.
- Only 2013, only London, and only 12 of 112 blocks. The model was tested on new homes but not on a new year.
- The thresholds (6.08 and 11.50 kWh) are for these homes and must be calculated again for another country.

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)
![seaborn](https://img.shields.io/badge/seaborn-4C72B0?style=for-the-badge&logo=python&logoColor=white)

## Installation on Windows

Run the following PowerShell commands from the `ML-03-Classification` folder. Use **64-bit Python 3.13**.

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
.\.venv\Scripts\python.exe run_proj.py
```

The dataset (170 MB) is downloaded automatically the first time. No Kaggle account is needed. After the download, the whole project takes about 1–2 minutes.

Each step can also run alone, for example:

```powershell
.\.venv\Scripts\python.exe dt_test.py
```

## Summary

A small Decision Tree (depth 6, 55 leaves) predicts the energy level of a home for tomorrow with 84.0% accuracy on homes it has never seen. It is better than the simple rule "same as today" (81.2%) and close to a Random Forest (84.8%), and its rules are easy to read. Limiting the size of the tree is the key step: without it, the tree is worse than the simple rule. The hardest part is to predict the days when the level changes. More information about each home (number of people, holidays, electric heating) may help. Possible uses are supply planning, energy-saving messages for homes that will have a High day, and choosing homes for a flexible price tariff.

## References

[1] Jean-Michel D. *Smart meters in London*. Kaggle dataset, from the Low Carbon London project of UK Power Networks. https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london

[2] Quinlan, J. R. (1986). Induction of decision trees. *Machine Learning, 1*, pp. 81–106.

[3] Breiman, L. (2001). Random forests. *Machine Learning, 45*, pp. 5–32.
