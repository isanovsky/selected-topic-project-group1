"""Loading, validation and cleaning of the EEG Eye State recording.

The corpus is one subject's continuous 117-s recording (14-channel Emotiv EPOC, 128 Hz), published as
UCI "EEG Eye State" (Roesler, 2013; DOI 10.24432/C57G7J) and mirrored on Kaggle as
``ppb00x/eeg-neuroheadset``. On Kaggle the P7 column is named ``P`` and the labels may be coded 1/2.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import BAD_ROW_Z, BLINK_MAX_S, DATA_FILE, FS, SENSORS, W_POST, W_PRE

# Table I of Roesler & Suendermann (2013): the eyes-open extreme of every sensor.
PAPER_OPEN_EXTREME = {"AF3": 1030, "F7": 7804, "F3": 5762, "FC5": 2453, "T7": 2089, "P7": 2768, "O1": 3581,
                      "O2": 7264, "P8": 4586, "T8": 6674, "FC6": 5170, "F4": 7002, "F8": 86, "AF4": 1366}


def load_raw(path=DATA_FILE):
    """Read the CSV, harmonise column names and check the layout."""
    raw = pd.read_csv(path).rename(columns={"P": "P7", "eyeDetection": "eye_state"})
    missing = [c for c in SENSORS + ["eye_state"] if c not in raw.columns]
    if missing:
        raise ValueError(f"{path} does not look like the EEG Eye State corpus; missing columns {missing}")
    if raw[SENSORS].isna().any().any():
        raise ValueError("the sensor columns contain missing values")
    if raw["eye_state"].nunique() != 2:
        raise ValueError("eye_state must have exactly two codes")
    return raw[SENSORS + ["eye_state"]]


def episodes(lab):
    """Start and end (exclusive) index of every run of constant label."""
    b = np.flatnonzero(np.diff(lab) != 0) + 1
    return np.r_[0, b], np.r_[b, len(lab)]


@dataclass
class Recording:
    """The cleaned recording plus every derived quantity the analyses share."""
    raw: pd.DataFrame
    X_raw: np.ndarray          # raw amplitudes, all 14,980 rows
    X: np.ndarray              # transmission errors replaced by linear interpolation
    y: np.ndarray              # 0 = open, 1 = closed
    label_codes: dict
    bad_rows: np.ndarray
    max_z: np.ndarray
    N: int = field(init=False)
    ep_s: np.ndarray = field(init=False)
    ep_e: np.ndarray = field(init=False)
    ep_lab: np.ndarray = field(init=False)
    ep_id: np.ndarray = field(init=False)
    TT: np.ndarray = field(init=False)      # transition times (first sample of the new state)
    TC: np.ndarray = field(init=False)      # transition type: 1 closure, 0 opening
    score_lo: int = field(init=False)
    score_hi: int = field(init=False)
    scored: np.ndarray = field(init=False)  # transitions inside the scoreable region
    minutes: float = field(init=False)
    category: np.ndarray = field(init=False)

    def __post_init__(self):
        self.N = len(self.y)
        self.ep_s, self.ep_e = episodes(self.y)
        self.ep_lab = self.y[self.ep_s]
        self.ep_id = np.repeat(np.arange(len(self.ep_s)), self.ep_e - self.ep_s)
        self.TT = self.ep_s[1:].copy()
        self.TC = self.y[self.TT].copy()
        # the template detector needs 1 s of history and looks 0.5 s ahead
        self.score_lo, self.score_hi = W_PRE, self.N - W_POST
        self.scored = (self.TT >= self.score_lo) & (self.TT < self.score_hi)
        self.minutes = (self.score_hi - self.score_lo) / FS / 60
        ep_len = dict(zip(self.ep_s, self.ep_e - self.ep_s))
        cats = []
        for i, t in enumerate(self.TT):
            if self.TC[i] == 1:
                cats.append("closure, blink" if ep_len[t] < BLINK_MAX_S * FS else "closure, sustained")
            else:
                prev = self.ep_s[np.searchsorted(self.ep_s, t) - 1]
                cats.append("opening after blink" if ep_len[prev] < BLINK_MAX_S * FS else "opening after sustained")
        self.category = np.array(cats)

    def channels(self, names):
        return [SENSORS.index(c) for c in names]

    def events_table(self):
        ep_len = dict(zip(self.ep_s, self.ep_e - self.ep_s))
        t = pd.DataFrame({"time_s": self.TT / FS, "type": np.where(self.TC == 1, "closure", "opening"),
                          "category": self.category, "next_episode_s": [ep_len[t] / FS for t in self.TT],
                          "scored": self.scored})
        t.index = np.arange(1, len(self.TT) + 1)
        t.index.name = "transition"
        return t

    def episodes_table(self):
        t = pd.DataFrame({"start_s": self.ep_s / FS, "end_s": self.ep_e / FS,
                          "duration_s": (self.ep_e - self.ep_s) / FS,
                          "state": np.where(self.ep_lab == 1, "closed", "open")})
        t.index = np.arange(1, len(self.ep_s) + 1)
        t.index.name = "episode"
        return t


def load_recording(path=DATA_FILE, bad_z=BAD_ROW_Z):
    """Load, map labels (majority code = open, as in the paper: 55.12% open) and clean.

    Transmission errors are rows whose largest robust z-score over the 14 channels exceeds
    ``bad_z`` (default ``BAD_ROW_Z``); they are replaced by linear interpolation, which keeps the 128-Hz time grid.
    The rule does not look at the labels.
    """
    raw = load_raw(path)
    codes, counts = np.unique(raw["eye_state"], return_counts=True)
    open_code = codes[np.argmax(counts)]
    y = (raw["eye_state"].to_numpy() != open_code).astype(int)
    X_raw = raw[SENSORS].to_numpy(float)
    med = np.median(X_raw, axis=0)
    mad = 1.4826 * np.median(np.abs(X_raw - med), axis=0)
    max_z = np.max(np.abs(X_raw - med) / mad, axis=1)
    bad = np.flatnonzero(max_z > bad_z)
    X = X_raw.copy()
    X[bad] = np.nan
    X = pd.DataFrame(X).interpolate(limit_direction="both").to_numpy()
    return Recording(raw=raw, X_raw=X_raw, X=X, y=y,
                     label_codes={int(c): int(n) for c, n in zip(codes, counts)}, bad_rows=bad, max_z=max_z)


def paper_corpus(rec):
    """Rebuild the 14,977-instance corpus of the 2013 paper.

    The paper removed three of the four transmission-error rows. The one it kept is the row whose
    integer parts equal the eyes-open extremes of its Table I.
    """
    vals = np.array(list(PAPER_OPEN_EXTREME.values()))
    culprit = int(max(rec.bad_rows, key=lambda r: np.sum(np.floor(rec.X_raw[r]) == vals)))
    removed = [int(r) for r in rec.bad_rows if r != culprit]
    keep = np.setdiff1d(np.arange(rec.N), removed)
    XP, YP = rec.X_raw[keep], rec.y[keep]
    assert len(YP) == 14977 and (YP == 0).sum() == 8255 and (YP == 1).sum() == 6722, "paper corpus mismatch"
    return XP, YP, culprit, removed
