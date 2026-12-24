
# ML-02-Clustering

> 🇹🇭 **คู่มือภาษาไทยทีละขั้นสำหรับมือใหม่:** [README_TH.md](README_TH.md)

EEG Clustering is a Python project that uses K-Means to group short windows of a 32-channel EEG recording by brain state. It includes data loading, signal filtering, feature extraction, clustering, evaluation, validation tests and parameter tuning. The results are saved as .csv files and displayed using graphs.

### Dataset and Experiment Setup

| Setting | Value |
| --- | --- |
| Dataset | [EEG Emotion and Stress Recognition Dataset (Kaggle)](https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset) — `features_raw.csv` |
| Recording | 1 recording, 32 channels (10–20 system), 128 Hz, 8,064 samples = 63 s, no label |
| Preprocessing | Remove empty column, Butterworth band-pass filter 1–45 Hz, bad-channel check (robust z-score of std, limit 3.5) |
| Windows | 2 s windows, 0.5 s step (75% overlap) → 123 windows |
| Features | 160 features: log band power (Welch PSD) of delta, theta, alpha, beta, gamma × 32 channels |
| Scaling | StandardScaler (mean 0, std 1) |
| Dimension reduction | PCA, 90% variance → 17 components (also used for the 2D plot) |
| Algorithm | K-Means, n_init=10, random_state=42; compared with Gaussian Mixture and Agglomerative (Ward) |
| Choosing k | Elbow (inertia) + silhouette + Davies-Bouldin + Calinski-Harabasz, k = 2–10 |
| Evaluation | Internal metrics (no label), ARI between algorithms, stability over seeds, no-cluster baseline, time-order test |

> The other dataset in the worksheet ([samnikolas/eeg-dataset](https://www.kaggle.com/datasets/samnikolas/eeg-dataset)) was tested but not used. Its features (eeg_mean/std/max/min) have no relation to its labels: correlation ≈ 0, K-Means ARI ≈ 0, and even a supervised Random Forest reaches only 34% accuracy (= random guess for 3 classes).

## Why Clustering?

Clustering groups data that look alike **without labels**, so it can find hidden behaviour patterns in large signal data where labels are expensive or missing.

| Data | What clustering finds |
|---|---|
| EEG (brain) | Brain states: relaxed / alert / drowsy / stressed, from band power |
| ECG (heart) | Heartbeats with similar shape → abnormal beats stand out from the normal group |
| Machine | Groups of normal operation → data that fits no group is an early fault warning |
| Electricity use | Daily load-profile groups (morning, night, weekend) → planning and time-of-use pricing |

## Workflow

```mermaid
flowchart TD
    A[EEG-Dataset/features_raw.csv<br/>8064 samples x 32 channels, 128 Hz] --> B[load_data.py<br/>remove empty column, check missing]
    B --> C[preprocess.py<br/>band-pass 1-45 Hz, bad-channel check]
    C --> D[2 s windows, 0.5 s step<br/>log band power x 32 channels = 160 features]
    D --> E[k_mean.py<br/>StandardScaler + PCA 90%]
    E --> F[Choose k: elbow, silhouette,<br/>Davies-Bouldin, Calinski-Harabasz]
    F --> G[Train K-Means k = 2]
    G --> H[evaluation.py<br/>compare GMM + Agglomerative,<br/>stability, baseline, time test]
    H --> I[Interpret: band profile,<br/>beta/alpha, theta/beta]
    G --> J[tune_kmean.py<br/>grid search + stability]
    I --> K[plot_result.py<br/>figures/*.png]
    J --> K
```

## Project Structure

```text
ML-02-Clustering/
├── k_cluster_run.py      # Runs the whole project.
├── load_data.py          # Step 1: features_raw.csv -> results/eeg_raw.csv
├── preprocess.py         # Step 2: filter + windows + features -> results/eeg_features.csv
├── k_mean.py             # Step 3: PCA + elbow + K-Means -> results/cluster_result.csv
├── evaluation.py         # Step 4: metrics + validation tests -> results/evaluation.csv
├── tune_kmean.py         # Step 5: fine-tune K-Means parameters -> results/tuning_*.csv
├── plot_result.py        # Step 6: read csv -> figures/*.png
├── requirements.txt      # Python packages
├── Overview_data.txt     # Dataset description
├── EEG-Dataset/          # Raw data: features_raw.csv (download from Kaggle)
├── results/              # All output .csv files
└── figures/              # All output .png figures
```

### Choosing k

| k | Silhouette ↑ | Davies-Bouldin ↓ | Calinski-Harabasz ↑ |
|---|---:|---:|---:|
| **2** | **0.278** | **1.363** | **62.0** |
| 3 | 0.227 | 1.533 | 49.0 |
| 4 | 0.232 | 1.481 | 44.1 |
| 5 | 0.224 | 1.404 | 42.0 |
| 6 | 0.220 | 1.561 | 38.1 |

All three metrics choose **k = 2**.

<table>
  <tr>
    <td align="center"><img src="figures/3_elbow.png" alt="Elbow and metrics for k = 2-10"></td>
  </tr>
</table>

### Clustering Performance (k = 2)

The data has no label, so Accuracy / Precision / Recall / F1 cannot be calculated. Internal metrics and validation tests are used instead.

| Model | Silhouette | Davies-Bouldin | Calinski-Harabasz | Cluster sizes |
|---|---:|---:|---:|---:|
| **K-Means** | **0.278** | **1.363** | **62.0** | 61 / 62 |
| Agglomerative (Ward) | 0.268 | 1.411 | 57.7 | 57 / 66 |
| Gaussian Mixture | 0.241 | 1.469 | 51.9 | 55 / 68 |

| Validation test | Real data | No-cluster baseline | p-value |
|---|---:|---:|---:|
| ARI between algorithms | K-Means–Agglo 0.78, K-Means–GMM 0.70, GMM–Agglo 0.52 | – | – |
| Stability: ARI over 20 seeds (n_init = 1) | 0.98 ± 0.02 | – | – |
| Silhouette vs one Gaussian (same mean/cov) | 0.278 | 0.245 ± 0.019 | 0.06 |
| Cluster changes over time (31 non-overlapping windows) | 14 | 15.5 ± 2.7 (random order) | 0.36 |

**Summary:** K-Means is the best of the three algorithms and is very stable. However, the silhouette is only slightly higher than data with no clusters, and the clusters do not stay longer in time than random. The data looks like a **continuum between two states**, not two clearly separate groups.

<table>
  <tr>
    <td align="center"><img src="figures/4_cluster_pca.png" alt="PCA plot of the three algorithms"></td>
  </tr>
  <tr>
    <td align="center"><b>PCA: K-Means vs GMM vs Agglomerative (k = 2)</b><br/>The three methods cut the same cloud of points along PC1. There is no clear gap between the groups.</td>
  </tr>
  <tr>
    <td align="center"><img src="figures/8_evaluation.png" alt="Evaluation and validation tests"></td>
  </tr>
  <tr>
    <td align="center"><b>Evaluation and validation tests</b></td>
  </tr>
</table>

### Interpretation of the Clusters

| Cluster | delta | theta | alpha | beta | gamma | beta/alpha | theta/beta | Meaning |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 0.04 | 0.56 | 0.21 | 0.10 | 0.09 | 0.50 | 5.3 | Lower amplitude, more fast activity → **alert / active thinking** |
| 1 | 0.03 | 0.81 | 0.13 | 0.02 | 0.01 | 0.19 | 33.8 | Bursts of high-amplitude slow (theta) activity → **drowsy / relaxed**, or slow artifacts (eye or head movement) |

Cluster 1 has much more absolute delta–theta–alpha power on almost every channel, while beta and gamma power are about the same in both clusters (see heatmap). So the main difference is the **amount of slow-wave activity**.

<table>
  <tr>
    <td align="center"><img src="figures/6_cluster_profile.png" alt="Band profile"></td>
  </tr>
  <tr>
    <td align="center"><img src="figures/5_timeline.png" alt="Timeline"></td>
  </tr>
  <tr>
    <td align="center"><img src="figures/7_channel_heatmap.png" alt="Channel heatmap"></td>
  </tr>
</table>

---
### Fine-Tuning K-Means Parameters

| Parameter | Values tested | Effect on result |
|---|---|---|
| `scaler` | standard, minmax, robust | MinMax + PCA gives the highest silhouette (0.319) with almost the same clusters (ARI 0.94 vs base). Robust changes the clusters more (ARI 0.81). |
| `use_pca` | True (90%), False (160 features) | PCA raises the silhouette for every scaler and keeps the same clusters. |
| `n_clusters` | 2, 3, 4, 5, 6 | k = 2 is best for every scaler. |
| `n_init` | 1, 10, 20 | n_init = 1 sometimes finds a worse solution (ARI 0.98 ± 0.02); 10 and 20 are always the same. |
| `init` | k-means++, random | Same result. |
| `max_iter` | 10, 100, 300 | Same result (converges in a few iterations). |
| `algorithm` | lloyd, elkan | Same result. |

**Conclusion:** Tuning K-Means does not change the result. The two-state split is the same for every setting, so better features or more data will help more than more tuning. (Silhouette values from different scalers are measured in different spaces, so they should be compared with care.)

<table>
  <tr>
    <td align="center"><img src="figures/9_tuning_scaler_k.png" alt="Effect of scaler, PCA and k"></td>
  </tr>
  <tr>
    <td align="center"><b>Scaler, PCA and k</b></td>
  </tr>
</table>

### Limitations

- Only **one recording of 63 s** → 123 windows, but only ~31 of them do not overlap.
- **No label**: the meaning of each cluster is based on EEG knowledge (theta/alpha/beta), not checked with real emotion or stress labels.
- Channel FC2 has very high power (robust z = 2.97, below the 3.5 limit, so it was kept).
- Delta power is very low (~3–4%), so the data was probably high-pass filtered before.

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)

## Installation on Windows

Run the following PowerShell commands from the `ML-02-Clustering` folder. Use **64-bit Python 3.13**.

### 1. Set Up

```powershell
py -3.13 --version
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### 2. Install

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Dataset

Download the dataset from [Kaggle](https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset), unzip it and put the file here:

```text
EEG-Dataset/features_raw.csv
```

### 4. Run

```powershell
.\.venv\Scripts\python.exe k_cluster_run.py
```

## Summary

K-Means (k = 2) splits the EEG recording into two brain states: a **slow-wave (theta) state** that looks like drowsiness or relaxation, and a **faster, lower-amplitude state** that looks like alertness. The result is stable and the same for three algorithms and all tuning settings. However, the clusters are weak (silhouette 0.28, p ≈ 0.06 against data with no clusters), so the two states are better seen as two ends of a continuum. More recordings with emotion/stress labels are needed to check the meaning of each cluster with ARI, NMI or purity. Possible uses include driver drowsiness detection, stress monitoring and neurofeedback.

## References

[1] Koelstra, S., Mühl, C., Soleymani, M., Lee, J.-S., Yazdani, A., Ebrahimi, T., Pun, T., Nijholt, A., & Patras, I. (2012). DEAP: A database for emotion analysis using physiological signals. *IEEE Transactions on Affective Computing, 3*(1), pp. 18–31.

[2] Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics, 20*, pp. 53–65.

[3] Welch, P. (1967). The use of fast Fourier transform for the estimation of power spectra. *IEEE Transactions on Audio and Electroacoustics, 15*(2), pp. 70–73.
