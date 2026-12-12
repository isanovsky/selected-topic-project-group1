"""Saving tables and locating the project root from a notebook."""
import json

import numpy as np
import pandas as pd

from .config import RES_DIR


def save_table(df, name, index=True):
    """Save a DataFrame as results/<name>.csv and return it (so a notebook cell can display it)."""
    RES_DIR.mkdir(exist_ok=True)
    df.to_csv(RES_DIR / f"{name}.csv", index=index)
    return df


def save_json(obj, name):
    RES_DIR.mkdir(exist_ok=True)

    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    with open(RES_DIR / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=conv)


def save_array(arr, name, columns=None):
    """Save an out-of-fold prediction vector or matrix as CSV (row = sample)."""
    RES_DIR.mkdir(exist_ok=True)
    pd.DataFrame(np.asarray(arr), columns=columns).to_csv(RES_DIR / f"{name}.csv", index_label="sample")
