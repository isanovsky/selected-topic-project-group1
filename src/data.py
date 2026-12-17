"""Loading, validation and glitch repair of the EEG Eye State recording (Roesler, 2013).

One person, one continuous 117-s recording, 14-channel Emotiv EPOC at 128 Hz. The Kaggle copy calls the
P7 channel ``P`` and codes the eye state 1/2 instead of 0/1 (2 = closed).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import BLINK_MAX, DATA_FILE, EDGE, FS, GLITCH_Z, SENSORS


def robust_sd(v, axis=0):
    """1.4826 x the median absolute deviation."""
    return 1.4826 * np.median(np.abs(v - np.median(v, axis=axis)), axis=axis)


def load_raw(path=DATA_FILE):
    """Read the CSV, harmonise the column names and check the layout."""
    raw = pd.read_csv(path).rename(columns={"P": "P7", "eyeDetection": "eye_state"})
    if list(raw.columns[:14]) != SENSORS or raw.columns[14] != "eye_state":
        raise ValueError(f"unexpected columns {raw.columns.tolist()}")
    return raw


def repair(Xraw, limit=GLITCH_Z):
    """Replace isolated rows with any robust |z| > limit by the mean of their two neighbours."""
    Z = np.abs(Xraw - np.median(Xraw, 0)) / robust_sd(Xraw)
    bad = np.flatnonzero(Z.max(1) > limit)
    assert np.all(np.diff(bad) > 1), "glitches must be isolated rows"
    X = Xraw.copy()
    X[bad] = (Xraw[bad - 1] + Xraw[bad + 1]) / 2
    return X, bad, Z


@dataclass
class Recording:
    raw: pd.DataFrame
    Xraw: np.ndarray           # as recorded
    X: np.ndarray              # glitch rows repaired
    Z: np.ndarray              # robust |z| of the raw data
    glitch: np.ndarray         # repaired rows
    y: np.ndarray              # 0 = open, 1 = closed
    codes: dict

    def __post_init__(self):
        y = self.y
        self.N = N = len(y)
        self.TT = np.flatnonzero(np.diff(y)) + 1                    # first sample of each new eye state
        self.TC = y[self.TT]                                        # 1 = closure, 0 = opening
        self.ep_start, self.ep_end = np.r_[0, self.TT], np.r_[self.TT, N]
        use = (self.TT >= EDGE) & (self.TT < N - EDGE)
        self.EV_T, self.EV_C = self.TT[use], self.TC[use]           # label changes usable for averaging
        self.far = np.ones(N, bool)                                 # samples far from any label change
        for t in self.TT:
            self.far[max(0, t - EDGE):t + EDGE] = False
        self.scorable = (np.arange(N) >= FS) & (np.arange(N) < N - FS)

    def episodes(self):
        t = pd.DataFrame({"start (s)": self.ep_start / FS, "duration (s)": (self.ep_end - self.ep_start) / FS,
                          "state": np.where(self.y[self.ep_start] == 1, "closed", "open")})
        t["note"] = ""
        t.loc[(t.state == "closed") & (t["duration (s)"] < BLINK_MAX), "note"] = "short closure (blink-like)"
        t.loc[t.index[-1], "note"] = "cut off by the end of the recording"
        t.index = np.arange(1, len(t) + 1)
        t.index.name = "episode"
        return t


def load_recording(path=DATA_FILE):
    raw = load_raw(path)
    codes = sorted(raw["eye_state"].unique().tolist())
    if codes not in ([1, 2], [0, 1]):
        raise ValueError(f"unexpected label coding {codes}")
    y = (raw["eye_state"].to_numpy() == codes[1]).astype(int)
    Xraw = raw[SENSORS].to_numpy(float)
    X, bad, Z = repair(Xraw)
    return Recording(raw, Xraw, X, Z, bad, y, raw["eye_state"].value_counts().sort_index().to_dict())
