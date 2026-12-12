"""Eye-state transition detectors and their nested, time-respecting evaluation.

Each detector produces one score trace per transition type (closure, opening). Local maxima (one per
+-``MIN_SEP``) above a threshold are detections. Scores are standardised per fold by the median and
MAD of the training background (samples more than ``BG_EXCL`` from any transition).

- **Step, frontal step detector** (hand-crafted, causal): a two-window moving-average difference on
  the AF3+AF4 average, i.e. the mean of the last *a* samples minus the mean of the *b* samples before
  them; closures are peaks of the step, openings of its negative.
- **sLDA, shrinkage-LDA spatio-temporal template** (learned): Fisher's discriminant with analytic
  covariance shrinkage (Blankertz et al., 2011) on 14 channels x 24 bins of 62.5 ms
  (t - 1 s .. t + 0.5 s), used as a sliding matched filter in coloured noise:
  w = (Sigma_gamma)^-1 (mu_transition - mu_background).

The fixed design constants ``MIN_SEP`` and ``BG_EXCL`` can be changed temporarily with ``design()``
(used by the sensitivity analysis in notebook 03).
"""
from contextlib import contextmanager

import numpy as np
from scipy.linalg import solve
from scipy.ndimage import maximum_filter1d

from .config import (AB, BG_EXCL, BIN, GAMMAS, GAP, JIT, MIN_SEP, MIN_SHIFT, N_SURR, SEED, SENSORS, THR,
                     TOL, W_POST, W_PRE)
from .evaluation import make_folds, segments
from .events import match

THR = np.asarray(THR)


@contextmanager
def design(min_sep=None, bg_excl=None):
    """Temporarily change the minimum peak separation and the background exclusion (in samples)."""
    global MIN_SEP, BG_EXCL
    old = MIN_SEP, BG_EXCL
    MIN_SEP = old[0] if min_sep is None else int(min_sep)
    BG_EXCL = old[1] if bg_excl is None else int(bg_excl)
    try:
        yield
    finally:
        MIN_SEP, BG_EXCL = old


def window_features(Z, w_pre=W_PRE, w_post=W_POST, bin_=BIN):
    """Binned spatio-temporal window around every sample, each channel minus its window mean."""
    n = len(Z)
    c = np.vstack([np.zeros((1, Z.shape[1])), np.cumsum(Z, 0)])
    i = np.arange(n)
    j = np.clip(i + bin_, 0, n)
    m = (c[j] - c[i]) / (j - i)[:, None]
    offs = np.arange(-w_pre, w_post, bin_)
    F = m[np.clip(i[:, None] + offs[None, :], 0, n - 1)]
    F -= F.mean(1, keepdims=True)
    return F.reshape(n, -1)


def background(n, train, ev_t):
    near = np.zeros(n, bool)
    for t in ev_t:
        near[max(0, t - BG_EXCL):t + BG_EXCL] = True
    return train & ~near


def _masked_sum(C, mask):
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return (C[e] - C[s]).sum(0)


class TemplateDetector:
    """sLDA: per transition type, a shrinkage-LDA (whitened matched-filter) detector."""

    def __init__(self, rec, chans=SENSORS, gammas=GAMMAS, whiten=True, w_pre=W_PRE, w_post=W_POST, bin_=BIN,
                 jit=JIT):
        self.n = rec.N
        self.F = window_features(rec.X[:, rec.channels(chans)], w_pre, w_post, bin_)
        self.gammas, self.whiten, self.w_pre, self.w_post = tuple(gammas), whiten, w_pre, w_post
        self.jit = tuple(jit)
        self.C = np.vstack([np.zeros((1, self.F.shape[1])), np.cumsum(self.F, 0)])
        self.S2 = self.F.T @ self.F

    def __call__(self, train, ev_t, ev_c, bg_t=None):
        F, N = self.F, self.n
        if self.whiten:
            if (~train).sum() <= train.sum():
                Fe = F[~train]
                n_tr = N - len(Fe)
                mu = (self.C[-1] - Fe.sum(0)) / n_tr
                S2 = self.S2 - Fe.T @ Fe
            else:
                Ft = F[train]
                n_tr, mu, S2 = len(Ft), Ft.mean(0), Ft.T @ Ft
            S = (S2 - n_tr * np.outer(mu, mu)) / (n_tr - 1)
            nu = np.trace(S) / len(S)
        bg = background(N, train, ev_t if bg_t is None else bg_t)
        mu_bg = _masked_sum(self.C, bg) / bg.sum()
        lo, hi = self.w_pre + max(abs(j) for j in self.jit), self.w_post + max(abs(j) for j in self.jit)
        W, meta = [], []
        for c in (1, 0):
            ts = [t for t, cc in zip(ev_t, ev_c) if cc == c and t >= lo and t + hi <= N and train[t - lo:t + hi].all()]
            d = F[[t + j for t in ts for j in self.jit]].mean(0) - mu_bg
            for g in self.gammas:
                W.append(solve((1 - g) * S + g * nu * np.eye(len(d)), d, assume_a="pos") if self.whiten else d)
                meta.append((c, g if self.whiten else None))
        return F @ np.array(W).T, meta


def trailing_mean(v, w):
    c = np.r_[0.0, np.cumsum(v)]
    i = np.arange(1, len(v) + 1)
    j = np.maximum(0, i - w)
    return (c[i] - c[j]) / (i - j)


class StepDetector:
    """Step: two-window moving-average difference on the AF3+AF4 average. Uses past samples only (causal)."""

    def __init__(self, rec, chans=("AF3", "AF4"), ab=AB):
        z = rec.X[:, rec.channels(chans)].mean(1)
        D = []
        for a, b in ab:
            m_b = trailing_mean(z, b)
            D.append(trailing_mean(z, a) - np.r_[np.full(a, m_b[0]), m_b[:-a]])
        D = np.array(D).T
        self.S = np.hstack([D, -D])
        self.meta = [(1, p) for p in ab] + [(0, p) for p in ab]

    def __call__(self, train, ev_t, ev_c, bg_t=None):
        return self.S, self.meta


def standardize(S, bg):
    m = np.median(S[bg], 0)
    return (S - m) / (1.4826 * np.median(np.abs(S[bg] - m), 0))


def peaks(s):
    p = np.flatnonzero(s == maximum_filter1d(s, size=2 * MIN_SEP + 1, mode="nearest"))
    return p[np.r_[True, np.diff(p) > MIN_SEP]] if len(p) > 1 else p


def col_peaks(U, region):
    out = []
    for j in range(U.shape[1]):
        p = peaks(U[:, j])
        p = p[region[p]]
        out.append((p, U[p, j]))
    return out


def threshold_curve(t, u, ev_t, ev_w, tol):
    TP, FP = np.zeros(len(THR), int), np.zeros(len(THR), int)
    zeros_e = np.zeros(len(ev_t), int)
    for i, h in enumerate(THR):
        k = u >= h
        hit, status, _ = match(ev_t, zeros_e, ev_w, t[k], np.zeros(k.sum(), int), tol)
        TP[i], FP[i] = hit.sum(), (status == 0).sum()
    return TP, FP


def nested_run(rec, det, folds, inner_regions, region, ev_t=None, ev_c=None, ev_w=None, tol=TOL, gap=GAP,
               fixed=None):
    """Nested evaluation of a detector.

    Outer loop: one fold per held-out test region. Inner loop (when ``fixed`` is None): leave-one-
    transition-out inside the outer training data only; per transition type, the (parameter,
    threshold) pair with the best inner F1 is applied to the outer test region. ``fixed`` maps each
    type to (parameter, threshold) and skips the inner loop.
    """
    N = rec.N
    ev_t = rec.TT if ev_t is None else ev_t
    ev_c = rec.TC if ev_c is None else ev_c
    ev_w = rec.scored if ev_w is None else ev_w
    det_t, det_c, det_u, chosen, cands_all, oof = [], [], [], [], None, None
    for a, b, train in folds:
        S, meta = det(train, ev_t, ev_c)
        U = standardize(S, background(N, train, ev_t))
        test = region.copy()
        test[:a], test[b:] = False, False
        cands = col_peaks(U, test)
        if cands_all is None:
            cands_all = [([], []) for _ in meta]
            oof = np.full((N, 2), np.nan)
        for j, (p, u) in enumerate(cands):
            cands_all[j][0].append(p)
            cands_all[j][1].append(u)
        if fixed is None:
            pooled = [([], []) for _ in meta]
            for a2, b2 in inner_regions:
                reg2 = region & train
                reg2[:a2], reg2[b2:] = False, False
                if not reg2.any():
                    continue
                train2 = train.copy()
                train2[max(0, a2 - gap):min(N, b2 + gap)] = False
                S2, _ = det(train2, ev_t, ev_c)
                U2 = standardize(S2, background(N, train2, ev_t))
                for j, (p, u) in enumerate(col_peaks(U2, reg2)):
                    pooled[j][0].append(p)
                    pooled[j][1].append(u)
            w_in = ev_w & train[ev_t]
            best = {}
            for j, (c, prm) in enumerate(meta):
                t, u = np.concatenate(pooled[j][0]), np.concatenate(pooled[j][1])
                sel = ev_c == c
                TP, FP = threshold_curve(t, u, ev_t[sel], w_in[sel], tol)
                F1 = 2 * TP / np.maximum(2 * TP + FP + (w_in[sel].sum() - TP), 1)
                top = np.flatnonzero(F1 == F1.max())
                i = int(top[len(top) // 2])
                if c not in best or F1[i] > best[c][0]:
                    best[c] = (F1[i], j, THR[i])
            pick = {c: (j, h) for c, (_, j, h) in best.items()}
        else:
            pick = {c: (meta.index((c, fixed[c][0])), fixed[c][1]) for c in fixed}
        chosen.append({c: (meta[j][1], h) for c, (j, h) in pick.items()})
        for c, (j, h) in pick.items():
            p, u = cands[j]
            keep = u >= h
            det_t += p[keep].tolist()
            det_c += [c] * int(keep.sum())
            det_u += u[keep].tolist()
            oof[a:b, c] = U[a:b, j] / h
    o = np.argsort(det_t, kind="stable")
    res = {"t": np.array(det_t, int)[o], "c": np.array(det_c, int)[o], "u": np.array(det_u)[o],
           "chosen": chosen, "meta": meta, "oof": oof,
           "cands": [(np.concatenate(t), np.concatenate(u)) for t, u in cands_all]}
    res["hit"], res["status"], res["offset"] = match(ev_t, ev_c, ev_w, res["t"], res["c"], tol)
    return res


# ----------------------------------------------------------------------------- threshold-free summaries
def _pooled(res, cols):
    t = np.concatenate([res["cands"][j][0] for j in cols])
    u = np.concatenate([res["cands"][j][1] for j in cols])
    c = np.concatenate([np.full(len(res["cands"][j][0]), res["meta"][j][0]) for j in cols])
    return t, c, u


def froc(rec, res, cols, minutes):
    """Recall and false alarms per minute over the common threshold grid."""
    t, c, u = _pooled(res, cols)
    R, FA = [], []
    for h in THR:
        k = u >= h
        hit, st, _ = match(rec.TT, rec.TC, rec.scored, t[k], c[k])
        R.append(hit.sum() / rec.scored.sum())
        FA.append((st == 0).sum() / minutes)
    return np.array(R), np.array(FA)


def average_precision(res, cols, ev_t, ev_c, ev_w):
    """Average precision of the pooled candidate detections, ranked by score."""
    t, c, u = _pooled(res, cols)
    keep = u >= THR[0]
    t, c, u = t[keep], c[keep], u[keep]
    order = np.argsort(-u, kind="stable")
    ap, prev = 0.0, 0.0
    for k in range(1, len(order) + 1):
        hit, st, _ = match(ev_t, ev_c, ev_w, t[order[:k]], c[order[:k]])
        r = hit.sum() / ev_w.sum()
        if r > prev:
            ap += (r - prev) * hit.sum() / max((st >= 0).sum(), 1)
            prev = r
    return ap


def default_setups(rec):
    """Detectors with a single default parameter and the lowest threshold (threshold-free analyses)."""
    return {"Step": (StepDetector(rec, ab=(AB[0],)), {1: (AB[0], THR[0]), 0: (AB[0], THR[0])}),
            "sLDA": (TemplateDetector(rec, gammas=(GAMMAS[0],)), {1: (GAMMAS[0], THR[0]), 0: (GAMMAS[0], THR[0])})}


def null_ap(rec, det, fixed, region, n_surr=N_SURR, seed=SEED):
    """Average precision under circular shifts of the label sequence (>= ``MIN_SHIFT``).

    Signal and labels keep their own temporal structure; only their alignment is broken. The whole
    pipeline, including the template's training, is re-run on every surrogate.
    """
    N = rec.N
    shifts = np.random.default_rng(seed).integers(MIN_SHIFT, N - MIN_SHIFT + 1, n_surr)
    out = np.empty(n_surr)
    for i, s in enumerate(shifts):
        ys = np.roll(rec.y, s)
        tt = np.flatnonzero(np.diff(ys) != 0) + 1
        tc, w = ys[tt], (tt >= rec.score_lo) & (tt < rec.score_hi)
        segs = segments(tt[w], N)
        r = nested_run(rec, det, make_folds(segs, N), segs, region, tt, tc, w, fixed=fixed)
        out[i] = average_precision(r, [0, 1], tt, tc, w)
    return out
