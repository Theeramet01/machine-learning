# preprocess.py
# Step 2: Prepare data for clustering
#   2.1 Band-pass filter 1-45 Hz (remove baseline drift and high frequency noise)
#   2.2 Check bad channels with a robust z-score of the channel std
#   2.3 Cut the signal into windows: 2 s long, move 0.5 s each time (75% overlap)
#   2.4 Extract features from each window:
#       log band power (Welch PSD) of delta, theta, alpha, beta, gamma for every channel
# Input : results/eeg_raw.csv
# Output: results/channel_quality.csv
#         results/eeg_features.csv  (1 row = 1 window)

import os
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, welch

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, "results")
FS = 128            # sampling rate (Hz)
LOW, HIGH = 1, 45   # band-pass (Hz)
WIN_SEC = 2         # window length (s)
STEP_SEC = 0.5      # window step (s)
BAD_Z = 3.5         # robust z-score limit for a bad channel

# EEG frequency bands (Hz)
BANDS = {
    "delta": [1, 4],
    "theta": [4, 8],
    "alpha": [8, 13],
    "beta": [13, 30],
    "gamma": [30, 45],
}


def bandpass_filter(x, low=LOW, high=HIGH, fs=FS, order=4):
    # butterworth band-pass filter, filtfilt = no phase shift
    b, a = butter(order, [low, high], btype="band", fs=fs)
    return filtfilt(b, a, x, axis=0)


def channel_quality(x, channels):
    # a channel with very large (or very small) std is usually a loose electrode
    sd = x.std(axis=0)
    log_sd = np.log(sd)
    med = np.median(log_sd)
    mad = np.median(np.abs(log_sd - med))
    z = (log_sd - med) / (1.4826 * mad)
    return pd.DataFrame({"channel": channels, "std": sd, "robust_z": z, "bad": np.abs(z) > BAD_Z})


def window_features(x, channels):
    win = int(WIN_SEC * FS)
    step = int(STEP_SEC * FS)
    rows = []
    for i, start in enumerate(range(0, len(x) - win + 1, step)):
        seg = x[start:start + win]
        freqs, psd = welch(seg, fs=FS, nperseg=FS, axis=0)   # 1 Hz resolution
        row = {"window": i, "t_start": start / FS, "t_center": (start + win / 2) / FS}
        for name in BANDS:
            low, high = BANDS[name]
            idx = (freqs >= low) & (freqs < high)
            power = psd[idx].mean(axis=0)
            for ch, p in zip(channels, power):
                # log scale because power values are very different between bands
                row[ch + "_" + name] = np.log(p)
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    raw = pd.read_csv(os.path.join(OUT_DIR, "eeg_raw.csv"))
    channels = [c for c in raw.columns if c != "time_s"]
    print("Raw data:", raw.shape)

    x = bandpass_filter(raw[channels].values)

    quality = channel_quality(x, channels)
    quality.to_csv(os.path.join(OUT_DIR, "channel_quality.csv"), index=False)
    bad = quality.loc[quality["bad"], "channel"].tolist()
    print("Bad channels:", bad if bad else "none")

    good = [c for c in channels if c not in bad]
    x = x[:, [channels.index(c) for c in good]]

    features = window_features(x, good)
    features.to_csv(os.path.join(OUT_DIR, "eeg_features.csv"), index=False)
    print("Feature table:", features.shape, "(", len(good), "channels x", len(BANDS), "bands )")
    print("Saved -> results/channel_quality.csv, results/eeg_features.csv")
