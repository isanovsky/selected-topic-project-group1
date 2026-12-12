"""Time-respecting validation schemes, uncertainty estimates and per-sample prediction helpers.

Validation follows blocked cross-validation for dependent data (Roberts et al., 2017):
- *episode-pair folds*: the 24 eye-state episodes form 12 consecutive (open, closed) pairs; each fold
  tests one pair and trains on the rest after deleting ``PAIR_GAP`` samples on each side;
- *leave-one-transition-out folds*: the recording is cut at the midpoints between scored transitions,
  so each test segment holds exactly one transition; training excludes the segment +- ``GAP``.
Uncertainty comes from bootstraps over the units of replication (episodes or test segments),
never over the 14,980 auto-correlated samples.
"""
import numpy as np
from sklearn.metrics import balanced_accuracy_score

from .config import GAP, N_BOOT, PAIR_GAP, SEED, W_POST, W_PRE
from .data import episodes


# ----------------------------------------------------------------------------- folds
def purge_split(n, a, b, gap=PAIR_GAP):
    """Train/test indices for test block [a, b) with ``gap`` samples deleted on each side."""
    return np.r_[np.arange(0, max(0, a - gap)), np.arange(min(n, b + gap), n)], np.arange(a, b)


def pair_folds(lab, gap=PAIR_GAP):
    """Episode-pair folds: one consecutive (open, closed) pair of episodes per test fold."""
    s, e = episodes(lab)
    groups = [list(range(i, min(i + 2, len(s)))) for i in range(0, len(s), 2)]
    if len(groups) > 1 and len(groups[-1]) == 1:
        last = groups.pop()
        groups[-1].extend(last)
    return [purge_split(len(lab), s[g[0]], e[g[-1]], gap) for g in groups]


def segments(times, n):
    """Cut [0, n) at the midpoints between consecutive event times."""
    b = np.r_[0, (times[:-1] + times[1:]) // 2, n]
    return np.c_[b[:-1], b[1:]]


def make_folds(regions, n, gap=GAP, past_only=False):
    """(a, b, train_mask) per held-out region; ``past_only`` gives forward chaining."""
    folds = []
    for a, b in regions:
        train = np.ones(n, bool)
        train[max(0, a - gap):(n if past_only else min(n, b + gap))] = False
        folds.append((int(a), int(b), train))
    return folds


def forward_folds(rec, segs, min_each=3, gap=GAP):
    """Forward chaining: a test segment is predicted from the past only, when at least ``min_each``
    earlier transitions of each type are fully available for training."""
    folds, keep = [], np.zeros(len(segs), bool)
    for i, (a, b) in enumerate(segs):
        train = np.ones(rec.N, bool)
        train[max(0, a - gap):] = False
        lo, hi = W_PRE + 8, W_POST + 8
        ok = np.array([t >= lo and t + hi <= rec.N and train[t - lo:t + hi].all() for t in rec.TT])
        if min((ok & (rec.TC == 1)).sum(), (ok & (rec.TC == 0)).sum()) >= min_each:
            folds.append((int(a), int(b), train))
            keep[i] = True
    return folds, keep


def predict_folds(make, F, y, folds, proba=False):
    """Pooled out-of-fold predictions (labels, or closed-class probabilities) for (train, test) folds."""
    out = np.full(len(y), np.nan) if proba else np.zeros(len(y), int)
    for tr, te in folds:
        m = make().fit(F[tr], y[tr])
        out[te] = m.predict_proba(F[te])[:, 1] if proba else m.predict(F[te])
    return out


# ----------------------------------------------------------------------------- uncertainty
def ci(values, level=0.95):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    a = (1 - level) / 2
    return float(np.quantile(values, a)), float(np.quantile(values, 1 - a))


def wilson(k, n, z=1.96):
    """Wilson score interval for a binomial proportion k / n."""
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


class EpisodeBootstrap:
    """Stratified bootstrap over episodes (the 24 units of replication) for balanced accuracy."""

    def __init__(self, rec, n_boot=N_BOOT, seed=SEED):
        self.rec = rec
        rng = np.random.default_rng(seed)
        self.W = np.zeros((n_boot, len(rec.ep_s)))
        for lab in (0, 1):
            idx = np.flatnonzero(rec.ep_lab == lab)
            draws = idx[rng.integers(0, len(idx), (n_boot, len(idx)))]
            np.add.at(self.W, (np.arange(n_boot)[:, None], draws), 1)
        self.ep_n = np.bincount(rec.ep_id).astype(float)

    def ba(self, pred):
        """Bootstrap distribution of balanced accuracy of a full-length prediction vector."""
        r = self.rec
        correct = np.bincount(r.ep_id, weights=(pred == r.y).astype(float), minlength=len(r.ep_s))
        closed = r.ep_lab == 1
        W = self.W
        return 0.5 * (W @ (correct * closed) / (W @ (self.ep_n * closed))
                      + W @ (correct * ~closed) / (W @ (self.ep_n * ~closed)))


def ba_with_ci(rec, pred, boot):
    lo, hi = ci(boot.ba(pred))
    return balanced_accuracy_score(rec.y, pred), lo, hi
