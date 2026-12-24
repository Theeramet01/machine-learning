# load_data.py
# Step 1: Load raw EEG signals
# features_raw.csv = 1 recording, 32 channels (10-20 system), 128 Hz, 8064 samples (63 s)
#   1 row = 1 sample (time point), 1 column = 1 electrode
# Output: results/eeg_raw.csv  (empty columns removed + time column)

import os
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE, "EEG-Dataset", "features_raw.csv")
OUT_DIR = os.path.join(BASE, "results")
FS = 128  # sampling rate (Hz)


def load_raw():
    df = pd.read_csv(DATA_FILE)

    # the file ends each line with "," -> pandas creates an empty column "Unnamed: 32"
    empty_cols = [c for c in df.columns if df[c].isna().all()]
    print("Empty columns removed:", empty_cols)
    df = df.drop(columns=empty_cols)

    print("Missing values:", int(df.isna().sum().sum()))
    df.insert(0, "time_s", df.index / FS)
    return df


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    df = load_raw()
    n_ch = df.shape[1] - 1
    print("Data shape:", df.shape, "->", n_ch, "channels,", round(len(df) / FS, 1), "seconds")

    df.to_csv(os.path.join(OUT_DIR, "eeg_raw.csv"), index=False)
    print("Saved ->", os.path.join("results", "eeg_raw.csv"))
