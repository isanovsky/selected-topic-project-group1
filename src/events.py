"""Event-level evaluation of eye-state transition detectors.

A detection is a (time, type) pair; type 1 is a closure (open -> closed), 0 an opening. A detection
counts when it has the right type and lies within +-``TOL`` of a not-yet-matched annotation;
matching is one-to-one, closest pairs first, as in sound-event detection (Mesaros et al., 2016).
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import FS, GAP, MIN_SEP, N_BOOT, SEED, TOL
from .evaluation import make_folds, segments


def match(ev_t, ev_c, ev_w, det_t, det_c, tol=TOL):
    """Greedy one-to-one matching of detections to annotations of the same type.

    Returns ``hit`` (per annotation), ``status`` (per detection: 1 true positive, 0 false alarm,
    -1 matched to an unscored annotation and therefore ignored) and the timing ``offset`` (samples).
    """
    hit = np.zeros(len(ev_t), bool)
    status = np.zeros(len(det_t), int)
    offset = np.full(len(ev_t), np.nan)
    if len(ev_t) and len(det_t):
        D = np.abs(det_t[None, :] - ev_t[:, None])
        ii, jj = np.nonzero((D <= tol) & (det_c[None, :] == ev_c[:, None]))
        used_e, used_d = np.zeros(len(ev_t), bool), np.zeros(len(det_t), bool)
        for i, j in sorted(zip(ii, jj), key=lambda p: (D[p], p[0], p[1])):
            if not (used_e[i] or used_d[j]):
                used_e[i] = used_d[j] = True
                if ev_w[i]:
                    hit[i], status[j], offset[i] = True, 1, det_t[j] - ev_t[i]
                else:
                    status[j] = -1
    return hit, status, offset


def metrics(hit, status, n_events, minutes):
    TP, FP = int(hit.sum()), int((status == 0).sum())
    FN = n_events - TP
    return {"TP": TP, "FP": FP, "FN": FN, "precision": TP / (TP + FP) if TP + FP else np.nan,
            "recall": TP / n_events, "F1": 2 * TP / (2 * TP + FP + FN), "FA_per_min": FP / minutes}


def optimal_counts(rec, det_t, det_c, tol=TOL):
    """TP and FP of an optimal (Hungarian) one-to-one assignment, to audit the greedy matcher."""
    tp = dropped = 0
    for c in (0, 1):
        e, d = np.flatnonzero(rec.TC == c), np.flatnonzero(det_c == c)
        if len(e) and len(d):
            D = np.abs(det_t[d][None, :] - rec.TT[e][:, None]).astype(float)
            cost = np.where(D <= tol, D, 1e6)
            r, k = linear_sum_assignment(cost)
            ok = cost[r, k] < 1e6
            tp += int((ok & rec.scored[e[r]]).sum())
            dropped += int((ok & ~rec.scored[e[r]]).sum())
    return tp, len(det_t) - tp - dropped


def state_changes(rec, pred):
    """Samples where a per-sample prediction changes state, restricted to the scored region."""
    t = np.flatnonzero(np.diff(pred) != 0) + 1
    t = t[(t >= rec.score_lo) & (t < rec.score_hi)]
    return t, pred[t]


def latch(det_t, det_c, n, init=0):
    """Turn typed detections into states: start in ``init`` (open), accept a closure only while open
    and an opening only while closed, and hold the state in between. No parameters."""
    state, acc = init, []
    for i in np.argsort(det_t, kind="stable"):
        if det_c[i] != state:
            state = det_c[i]
            acc.append(i)
    seq = np.full(n, init)
    for i in acc:
        seq[det_t[i]:] = det_c[i]
    return np.array(acc, int), seq


class EventProtocol:
    """Leave-one-transition-out folds, the scored region and the segment bootstrap."""

    def __init__(self, rec, gap=GAP, n_boot=N_BOOT, seed=SEED):
        self.rec = rec
        self.segs = segments(rec.TT[rec.scored], rec.N)
        self.folds = make_folds(self.segs, rec.N, gap)
        self.seg_of_ev = np.searchsorted(self.segs[:, 1], rec.TT, side="right")
        self.seg_min = (np.minimum(self.segs[:, 1], rec.score_hi)
                        - np.maximum(self.segs[:, 0], rec.score_lo)) / FS / 60
        rng = np.random.default_rng(seed)
        self.seg_w = np.stack([np.bincount(rng.integers(0, len(self.segs), len(self.segs)),
                                           minlength=len(self.segs)) for _ in range(n_boot)]).astype(float)
        self.region = np.zeros(rec.N, bool)
        self.region[rec.score_lo:rec.score_hi] = True
        self.n_ev = int(rec.scored.sum())

    def check(self):
        """Assert the fold design: purges respected, every sample tested once, one transition per segment."""
        rec = self.rec
        for a, b, train in self.folds:
            assert not train[a:b].any()
        cover = np.zeros(rec.N, int)
        for a, b, _ in self.folds:
            cover[a:b] += 1
        assert (cover == 1).all()
        assert all(((self.segs[:, 0] <= t) & (t < self.segs[:, 1])).sum() == 1 for t in rec.TT)
        assert (np.bincount(self.seg_of_ev[rec.scored], minlength=len(self.segs)) == 1).all()
        return True

    def boot(self, hit, status, det_t, ev_w=None, seg_w=None):
        """Segment-bootstrap distributions of F1, precision, recall and false alarms per minute."""
        ev_w = self.rec.scored if ev_w is None else ev_w
        seg_w = self.seg_w if seg_w is None else seg_w
        S = len(self.segs)
        tp = np.bincount(self.seg_of_ev[ev_w & hit], minlength=S)
        fn = np.bincount(self.seg_of_ev[ev_w & ~hit], minlength=S)
        fp = np.bincount(np.searchsorted(self.segs[:, 1], det_t[status == 0], side="right"), minlength=S)
        TP, FP, FN, M = seg_w @ tp, seg_w @ fp, seg_w @ fn, seg_w @ self.seg_min
        with np.errstate(invalid="ignore", divide="ignore"):
            return {"F1": 2 * TP / (2 * TP + FP + FN), "precision": TP / (TP + FP),
                    "recall": TP / (TP + FN), "FA_per_min": FP / M}

    def decision_delay_s(self, offset, look):
        """Median timing error + look-ahead + peak-confirmation time, in seconds."""
        return np.nanmedian(offset) / FS + (look + MIN_SEP) / FS
