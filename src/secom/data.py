"""Validated workbook loading and timestamp-grouped forward splits."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd


def load_workbook(path):
    """Return sorted records, ordered sensor features and binary failure labels."""
    path = Path(path)
    d = pd.read_excel(path, sheet_name="SECOM")
    required = {"Label", "Timestamp"}
    if not required.issubset(d):
        raise ValueError("SECOM sheet requires Label and Timestamp columns.")
    if d.Label.isna().any() or not set(d.Label.unique()).issubset({-1, 1}):
        raise ValueError("Label must be complete: -1=pass, +1=fail.")
    d["Timestamp"] = pd.to_datetime(d.Timestamp, errors="raise")
    if d.Timestamp.isna().any():
        raise ValueError("Missing timestamps are not permitted.")
    d = d.sort_values("Timestamp", kind="stable").reset_index(drop=True)
    X = d.filter(regex=r"^Sensor_\d+$").apply(pd.to_numeric, errors="raise")
    expected = [f"Sensor_{i}" for i in range(1, 591)]
    if set(X) != set(expected):
        raise ValueError("Expected Sensor_1 through Sensor_590 exactly.")
    X = X[expected]
    if np.isinf(X.to_numpy()).any():
        raise ValueError("Infinite sensor values must be resolved.")
    y = (d.Label == 1).astype(int)
    if y.nunique() != 2:
        raise ValueError("Both outcome classes are required.")
    return d, X, y


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def chronological_splits(d, fraction=.70):
    """Keep equal timestamps together at holdout and expanding-window boundaries."""
    if not 0 < fraction < 1:
        raise ValueError("Development fraction must lie between zero and one.")
    cut = int(fraction * len(d))
    while cut < len(d) and d.Timestamp.iloc[cut] == d.Timestamp.iloc[cut - 1]:
        cut += 1
    if cut == 0 or cut == len(d):
        raise ValueError("Need nonempty development and later sets.")
    dev, later = np.arange(cut), np.arange(cut, len(d))
    blocks = np.array_split(d.Timestamp.iloc[dev].drop_duplicates().to_numpy(), 4)
    if any(len(b) == 0 for b in blocks):
        raise ValueError("Need at least four distinct development timestamps.")
    splits = []
    for j in range(1, 4):
        tr = dev[d.Timestamp.iloc[dev].isin(np.concatenate(blocks[:j])).to_numpy()]
        va = dev[d.Timestamp.iloc[dev].isin(blocks[j]).to_numpy()]
        if d.Timestamp.iloc[tr].max() >= d.Timestamp.iloc[va].min():
            raise ValueError("Chronological boundary overlap.")
        splits.append((tr, va))
    return dev, later, splits
