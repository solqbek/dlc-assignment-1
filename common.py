# Shared settings and data loading for the CIC-IDS2017 notebooks
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
DATA_DIR = Path("data/MachineLearningCVE")
PREPARED_DIR = Path("data/prepared")  # cleaned splits
SPLITS_DIR = Path("splits")  # split manifest
MODELS_DIR = Path("data/models")  # trained models (not in Git)
RESULTS_DIR = Path("results")  # tables of results (in Git)

FILES = {
    "Mon": "Monday-WorkingHours.pcap_ISCX.csv",
    "Tue": "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wed": "Wednesday-workingHours.pcap_ISCX.csv",
    "Thu AM": "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thu PM": "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Fri AM": "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Fri PM PortScan": "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Fri PM DDoS": "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
}


def load_raw():
    # Load all eight files as float32, with stripped column names.
    # Adds `day` (source file) and `row_id` (position in the raw data, used by the split manifest).
    parts = []
    for day, name in FILES.items():
        path = DATA_DIR / name
        header = pd.read_csv(path, nrows=0).columns
        dtypes = {c: "float32" for c in header if c.strip() != "Label"}
        part = pd.read_csv(path, dtype=dtypes, encoding="utf-8")
        part.columns = part.columns.str.strip()
        part["day"] = day
        parts.append(part)
    df = pd.concat(parts, ignore_index=True)
    df["day"] = pd.Categorical(df["day"], categories=list(FILES), ordered=True)
    df["Label"] = df["Label"].astype("category")
    df["row_id"] = range(len(df))
    return df


def load_prepared(split):
    # Load one split prepared in Task 2: "train", "val" or "test".
    # Returns X (scaled features, float32), y (0 = BENIGN, 1 = attack) and the meta table (row_id, Label, day).
    X = np.load(PREPARED_DIR / f"X_{split}.npy")
    meta = pd.read_csv(PREPARED_DIR / f"meta_{split}.csv")
    return X, meta["attack"].to_numpy(), meta
