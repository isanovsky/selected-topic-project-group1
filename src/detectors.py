"""Blink detectors: our re-implementation of Kim et al. (2009) and the improved pipeline (FORTE).

Where the 2009 paper leaves a detail open, the choice made here is listed in notebook 02, section 4, and
varied in notebook 03, section 5.
"""
import numpy as np
import pandas as pd

from .config import FS, IX, PAPER_FRAC, SENSORS, WIN_S
from .data import repair
from .signals import edge_at, hp_causal, lowpass


# ----------------------------------------------------------------------------- published detector
def paper_chain(sig, smooth_s=0.1, hp=0.5, lp=4.0, lp_order=2):
    """0.5-Hz high-pass, 0.1-s moving average, 4-Hz low-pass; returns the signal and its slope (per s)."""
    s = hp_causal(sig, hp)
    k = max(1, int(round(smooth_s * FS)))
    s = lowpass(np.convolve(s, np.ones(k) / k, mode="same"), lp, lp_order)
    return s, np.gradient(s) * FS


def paper_rule(d, frac=PAPER_FRAC):
    """Thresholds from the steepest rise and fall of the whole recording."""
    return frac * d.max(), frac * d.min()


# ----------------------------------------------------------------------------- running threshold
def robust_thresholds(d, k, win_s=WIN_S):
    """Causal running median +- k robust SDs of the slope (only past samples are used)."""
    s = pd.Series(d)
    w, mp = int(win_s * FS), int(5 * FS)
    m = s.rolling(w, min_periods=mp).median()
    m = m.fillna(s.expanding(min_periods=FS // 2).median()).bfill()
    dev = (s - m).abs()
    sd = 1.4826 * dev.rolling(w, min_periods=mp).median()
    sd = sd.fillna(1.4826 * dev.expanding(min_periods=FS // 2).median()).bfill()
    return (m + k * sd).to_numpy(), (m - k * sd).to_numpy()


def _runs(mask):
    m = np.diff(np.r_[0, mask.astype(int), 0])
    return zip(np.flatnonzero(m == 1), np.flatnonzero(m == -1))


def detect(d, upper, lower):
    """One event per run above ``upper`` (1, closing) or below ``lower`` (0, reopening), at the slope extreme."""
    ev = [(a + np.argmax(d[a:b]), 1) for a, b in _runs(d > upper)]
    ev += [(a + np.argmin(d[a:b]), 0) for a, b in _runs(d < lower)]
    ev.sort()
    return np.array([t for t, _ in ev], int), np.array([p for _, p in ev], int)


# ----------------------------------------------------------------------------- electrode sites
def montages(X):
    """Every site and pair a helmet can reach on the upper head. Subtracting channels cancels the reference."""
    def m(*cs):
        return X[:, [IX[c] for c in cs]].mean(1)
    return {"F7, left temple": m("F7"), "F8, right temple": m("F8"), "T7, above left ear": m("T7"),
            "F7 - F8": m("F7") - m("F8"), "AF3 - AF4": m("AF3") - m("AF4"), "AF3, above left eye": m("AF3"),
            "AF4, above right eye": m("AF4"), "AF3/AF4 mean": m("AF3", "AF4"),
            "AF3/AF4 - T7/T8": m("AF3", "AF4") - m("T7", "T8"), "AF3/AF4 - O1/O2": m("AF3", "AF4") - m("O1", "O2")}


# ----------------------------------------------------------------------------- improved pipeline, end to end
def improved_eye_events(df, k=10, win_s=WIN_S):
    """FORTE on an EPOC-format frame: one row per detected eye event, plus the repaired rows.

    ``k = 10`` is the value the nested evaluation picks for this montage; other montages need their own.
    """
    X, bad, _ = repair(df[SENSORS].to_numpy(float))                           # 1. glitch repair
    sig = montages(X)["AF3/AF4 - T7/T8"]                                      # 2. forehead vs side pads
    _, d = paper_chain(sig)
    t, pol = detect(d, *robust_thresholds(d, k, win_s))                       # 3. running threshold
    fine = lowpass(sig, 10)
    slope, rows = np.gradient(fine) * FS, []
    for ti, pi in zip(t, pol):                                                # 4. edge timing
        lo, hi = max(ti - int(0.25 * FS), 1), min(ti + int(0.25 * FS), len(fine) - 2)
        ed = edge_at(fine, slope, lo, hi, 1 if pi == 1 else -1)
        rows.append({"time (s)": ti / FS, "event": "closing" if pi == 1 else "reopening",
                     "edge 10-90% (ms)": 1000 * (ed["times"][2] - ed["times"][0]), "edge size (µV)": ed["amp"]})
    return pd.DataFrame(rows), bad
