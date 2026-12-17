"""Time-respecting validation: blocked folds, features for the steady signal, event matching and nested k."""
import numpy as np
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import FS, K_GRID, MATCH, N_BLOCKS, PURGE, WIN_S
from .detectors import detect, robust_thresholds


# ----------------------------------------------------------------------------- blocked folds
def block_edges(n):
    return np.linspace(0, n, N_BLOCKS + 1).astype(int)


def blocked_folds(times, n):
    """(test, train) masks for contiguous time blocks; training skips PURGE samples on both sides."""
    ed = block_edges(n)
    for a, b in zip(ed[:-1], ed[1:]):
        yield (times >= a) & (times < b), (times < a - PURGE) | (times >= b + PURGE)


def logreg(C=0.1):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))


def blocked_ba(F, labels, times, n, with_train=False):
    """Balanced accuracy on held-out blocks (and, optionally, the mean score on the training blocks)."""
    pred, tr_ba = np.full(len(labels), -1), []
    for te, tr in blocked_folds(times, n):
        m = logreg().fit(F[tr], labels[tr])
        pred[te] = m.predict(F[te])
        if with_train:
            tr_ba.append(balanced_accuracy_score(labels[tr], m.predict(F[tr])))
    ba = balanced_accuracy_score(labels, pred)
    return (ba, float(np.mean(tr_ba))) if with_train else ba


def window_features(X, times, win=FS):
    """Level change, SD and four band powers per channel for the window that ends at each time."""
    bands, F = [(1, 4), (4, 8), (8, 13), (13, 30)], []
    for t in times:
        seg, prev = X[t - win:t], X[t - 3 * FS:t - win]
        f, P = welch(seg - seg.mean(0), fs=FS, nperseg=win, axis=0)
        bp = [np.log10(P[(f >= lo) & (f < hi)].mean(0)) for lo, hi in bands]
        F.append(np.concatenate([seg.mean(0) - prev.mean(0), seg.std(0), *bp]))
    return np.array(F)


# ----------------------------------------------------------------------------- event scoring
def _f1(P, R):
    return 2 * P * R / (P + R) if P + R else 0.0


def _summary(hits, n, D):
    H, T = hits[0] + hits[1], n[0] + n[1]
    P, R = (H / D if D else 0.0), (H / T if T else np.nan)
    return {"closures": f"{hits[1]}/{n[1]}", "openings": f"{hits[0]}/{n[0]}", "hits": H, "events": T,
            "detections": D, "false alarms": D - H, "precision": P, "recall": R, "F1": _f1(P, R)}


def _count(det_t, det_p, lab_t, lab_c, window):
    """One-to-one matching of detections to label changes of the same direction."""
    used, hits, n = np.zeros(len(det_t), bool), {0: 0, 1: 0}, {0: 0, 1: 0}
    for t, c in zip(lab_t, lab_c):
        n[c] += 1
        lag = (t - det_t) / FS
        ok = (~used) & (det_p == c) & (lag >= window[0]) & (lag <= window[1])
        if ok.any():
            used[np.flatnonzero(ok)[np.argmin(np.abs(lag[ok] - 0.3))]] = True
            hits[c] += 1
    return hits, n


def score(rec, det_t, det_p, region=None, window=MATCH):
    """Event counts, precision, recall and F1 inside ``region`` (default: all but the first and last second)."""
    region = rec.scorable if region is None else (region & rec.scorable)
    keep, lab = region[det_t], region[rec.TT]
    hits, n = _count(det_t[keep], det_p[keep], rec.TT[lab], rec.TC[lab], window)
    return _summary(hits, n, int(keep.sum()))


def score_against(det_t, det_p, lab_t, lab_c, window=MATCH):
    """F1 against any set of labels (used with time-shifted labels)."""
    H = sum(_count(det_t, det_p, lab_t, lab_c, window)[0].values())
    return _f1(H / len(det_t), H / len(lab_t)) if H else 0.0


def nested_robust(rec, d, k_grid=K_GRID, win_s=WIN_S, window=MATCH, details=False):
    """Choose k on five time blocks, score on the sixth; repeat for every block and pool the counts."""
    dets = {k: detect(d, *robust_thresholds(d, k, win_s)) for k in k_grid}
    ed, hits, n, D, chosen, log = block_edges(rec.N), {0: 0, 1: 0}, {0: 0, 1: 0}, 0, [], []
    for b, (lo, hi) in enumerate(zip(ed[:-1], ed[1:]), 1):
        test = np.zeros(rec.N, bool)
        test[lo:hi] = True
        train = np.ones(rec.N, bool)
        train[max(0, lo - PURGE):hi + PURGE] = False
        tr = {k: score(rec, *dets[k], region=train, window=window) for k in k_grid}
        best = max(k_grid, key=lambda k: tr[k]["F1"])
        chosen.append(best)
        s = score(rec, *dets[best], region=test, window=window)
        for c, key in ((1, "closures"), (0, "openings")):
            h, m = map(int, s[key].split("/"))
            hits[c] += h
            n[c] += m
        D += s["detections"]
        log.append({"block": b, "k": best, "training F1": tr[best]["F1"], "events": s["events"], "found": s["hits"],
                    "false alarms": s["false alarms"], "held-out F1": s["F1"]})
    out = {**_summary(hits, n, D), "k chosen per block": chosen}
    return (out, log) if details else out
