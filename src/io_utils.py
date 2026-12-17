"""Saving tables, and passing numbers and the random stream from one notebook to the next."""
import json

import numpy as np

from .config import RES_DIR


def save_table(df, name, index=True):
    """Save a DataFrame as results/<name>.csv and return it (so a notebook cell can display it)."""
    RES_DIR.mkdir(exist_ok=True)
    df.to_csv(RES_DIR / f"{name}.csv", index=index)
    return df


def _plain(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def save_carry(name, rng, **values):
    """Store values plus the generator state, so the next notebook continues the same random stream."""
    RES_DIR.mkdir(exist_ok=True)
    with open(RES_DIR / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump({"rng": rng.bit_generator.state, **values}, f, default=_plain)


def load_carry(name):
    """Return (generator, values) written by ``save_carry``."""
    path = RES_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"results/{name}.json is missing; run the earlier notebook first")
    values = json.loads(path.read_text(encoding="utf-8"))
    rng = np.random.default_rng()
    rng.bit_generator.state = values.pop("rng")
    return rng, values
