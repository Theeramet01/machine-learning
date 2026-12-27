## =============================================================
## download_data.py
## Step 0 : Download a part of the "Smart meters in London" dataset
##          (no Kaggle account needed, files already here are skipped)
## The full dataset has 112 blocks of about 50 homes, sorted by ACORN
## group (rich -> poor). We take every 10th block, so all groups are included.
## Can run alone : python download_data.py
## =============================================================

import io
import os
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data_")
URL = "https://www.kaggle.com/api/v1/datasets/download/jeanmidev/smart-meters-in-london/"

BLOCKS = range(0, 112, 10)
FILES = ["informations_households.csv", "weather_daily_darksky.csv"]
FILES += ["hhblock_dataset/hhblock_dataset/block_%d.csv" % b for b in BLOCKS]


def download(kaggle_path):
    name = kaggle_path.split("/")[-1]
    out = os.path.join(DATA_DIR, name)
    if os.path.exists(out):
        return name + " (already here)"

    with urllib.request.urlopen(URL + urllib.parse.quote(kaggle_path, safe=""), timeout=120) as r:
        data = r.read()
    if data[:2] == b"PK":   ## Kaggle sends large files as .zip
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            data = z.read(z.namelist()[0])

    ## write to a temporary name first, so a broken download is never used
    with open(out + ".part", "wb") as f:
        f.write(data)
    os.replace(out + ".part", out)
    return "%s %.1f MB" % (name, len(data) / 1e6)


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        for message in pool.map(download, FILES):
            print(message)


if __name__ == "__main__":
    main()
