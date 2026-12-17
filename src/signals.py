"""Signal measures: filters, event steps, edge timing, blink phases and distance from the eyes."""
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, lfilter

from .config import BLINK_MAX, EYES, FS, IX, POS, POST, PRE
from .data import robust_sd


# ----------------------------------------------------------------------------- filters
def lowpass(x, fc, order=4):
    """Zero-phase Butterworth low-pass."""
    b, a = butter(order, fc / (FS / 2))
    return filtfilt(b, a, x, axis=0)


def hp_causal(x, fc):
    """First-order causal high-pass, like an analogue RC stage."""
    b, a = butter(1, fc / (FS / 2), "high")
    return lfilter(b, a, x - x[0])


def forehead(X):
    """Mean of the two electrodes above the eyes."""
    return X[:, [IX["AF3"], IX["AF4"]]].mean(1)


# ----------------------------------------------------------------------------- size of an eye event
def steps(sig, times, pre=PRE, post=POST):
    """Mean level around each time minus the mean level about one second earlier (1-D or 2-D signals)."""
    a = np.array([sig[t + pre[0]:t + pre[1]].mean(0) for t in times])
    b = np.array([sig[t + post[0]:t + post[1]].mean(0) for t in times])
    return b - a


def eye_distance(c):
    """Angular distance (degrees) between a sensor and the nearest eye on a spherical head."""
    def xyz(polar, az):
        p, a = np.radians(polar), np.radians(az)
        return np.array([np.sin(p) * np.cos(a), np.sin(p) * np.sin(a), np.cos(p)])
    return min(np.degrees(np.arccos(np.clip(xyz(*POS[c]) @ xyz(*e), -1, 1))) for e in EYES)


# ----------------------------------------------------------------------------- edge timing
def edge_at(sig, dsig, lo, hi, sign, fracs=(0.1, 0.5, 0.9)):
    """Steepest edge of the given sign between samples lo and hi.

    The edge runs to where the slope falls below 10% of its peak on either side. Crossing times use the
    edge's own start and end levels, so slow tails and baseline offsets do not distort them.
    """
    k = lo + np.argmax(sign * dsig[lo:hi])
    peak = sign * dsig[k]
    s, e = k, k
    while s > 0 and sign * dsig[s] > 0.1 * peak:
        s -= 1
    while e < len(sig) - 1 and sign * dsig[e] > 0.1 * peak:
        e += 1
    amp = sig[e] - sig[s]
    seg = sig[s:e + 1]
    times = [(s + np.flatnonzero(sign * (seg - (sig[s] + f * amp)) >= 0)[0]) / FS for f in fracs]
    return {"amp": amp, "times": times, "start": s, "end": e}


def label_edges(rec, AF):
    """Forehead edge of every usable label change, its 10-90% time and the delay of the label behind it."""
    d, rows = np.gradient(AF) * FS, []
    for t, c in zip(rec.EV_T, rec.EV_C):
        ed = edge_at(AF, d, t - int(0.8 * FS), t + int(0.3 * FS), 1 if c == 1 else -1)
        t10, t50, t90 = ed["times"]
        rows.append({"label (s)": t / FS, "type": "closure" if c == 1 else "opening", "edge size (µV)": ed["amp"],
                     "label minus 50% point (s)": t / FS - t50, "10-90% time (ms)": 1000 * (t90 - t10)})
    E = pd.DataFrame(rows)
    lag = E["label minus 50% point (s)"]
    E["off the common delay"] = (lag - lag.median()).abs() > 0.3
    return E


def find_blinks(rec, AF, edges):
    """Labelled short closures, and blink-sized transients at least 0.8 s from any label change.

    Returns (labelled blinks, candidates, unlabelled blinks, blink-size limit, eligible samples).
    """
    N, TT, y = rec.N, rec.TT, rec.y
    DT = AF - pd.Series(AF).rolling(FS, center=True, min_periods=1).median().to_numpy()
    noise = robust_sd(DT[rec.far])
    dist = np.abs(np.arange(N)[:, None] - TT[None, :]).min(1) / FS
    pk, pr = find_peaks(DT, prominence=0, width=(0.04 * FS, 0.6 * FS))
    lab = []
    for s, e in zip(rec.ep_start, rec.ep_end):
        if y[s] == 1 and (e - s) < BLINK_MAX * FS and e < N - FS:
            near = (pk >= s - int(0.6 * FS)) & (pk <= e + int(0.5 * FS))
            j = np.argmax(np.where(near, pr["prominences"], -1))
            aligned = not edges.loc[np.isclose(edges["label (s)"], s / FS), "off the common delay"].any()
            lab.append({"label start (s)": s / FS, "peak (s)": pk[j] / FS, "prominence (µV)": pr["prominences"][j],
                        "on common delay": aligned})
    lab = pd.DataFrame(lab)
    size = 0.5 * lab.loc[lab["on common delay"], "prominence (µV)"].min()
    eligible = (dist >= 0.8) & (np.arange(N) > FS) & (np.arange(N) < N - FS)
    sel = eligible[pk] & (pr["widths"] <= 0.4 * FS) & (pr["prominences"] >= 4 * noise)
    cand = pd.DataFrame({"time (s)": pk[sel] / FS, "state": np.where(y[pk[sel]] == 1, "closed", "open"),
                         "prominence (µV)": pr["prominences"][sel], "width (ms)": pr["widths"][sel] / FS * 1000})
    cand["blink-sized"] = cand["prominence (µV)"] >= size
    return lab, cand, cand[cand["blink-sized"]], size, eligible


# ----------------------------------------------------------------------------- phases of one blink
def edge_phases(sig, t_peak, fracs=(0.1, 0.9)):
    """Closing edge (10->90% of its rise), closed plateau (rise at 90% -> fall at 90%), reopening edge."""
    i = int(round(t_peak * FS))
    d = np.gradient(sig) * FS
    w = np.arange(i - int(0.15 * FS), i + int(0.15 * FS))
    p = w[np.argmax(sig[w])]
    rise = edge_at(sig, d, p - int(0.5 * FS), p + 1, +1, fracs)
    fall = edge_at(sig, d, p, p + int(0.5 * FS), -1, fracs)
    r_lo, r_hi = rise["times"]
    f_hi, f_lo = fall["times"]
    return {"size (µV)": rise["amp"], "closing (ms)": 1000 * (r_hi - r_lo), "closed plateau (ms)": 1000 * (f_hi - r_hi),
            "reopening (ms)": 1000 * (f_lo - f_hi), "whole blink (ms)": 1000 * (f_lo - r_lo)}


def paper_phases(sig_p, t_peak):
    """Kim et al. (2009), Table 3, on the paper-filtered signal: start -> positive peak -> negative peak."""
    i = int(round(t_peak * FS))
    w = np.arange(i - int(0.25 * FS), i + int(0.25 * FS))
    p = w[np.argmax(sig_p[w])]
    dd = np.gradient(sig_p) * FS
    k = p - int(0.3 * FS) + np.argmax(dd[p - int(0.3 * FS):p + 1])
    s = k
    while dd[s] > 0.2 * dd[k]:
        s -= 1
    n = p + np.argmin(sig_p[p:p + int(0.6 * FS)])
    return {"published closing (ms)": 1000 * (p - s) / FS, "published reopening (ms)": 1000 * (n - p) / FS,
            "published duration (ms)": 1000 * (n - s) / FS}
