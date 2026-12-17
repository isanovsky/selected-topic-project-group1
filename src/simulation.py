"""Controlled tests on real background noise: injected artifacts and blinks with known phases."""
import numpy as np

from .config import FS
from .detectors import detect, paper_chain, paper_rule, robust_thresholds
from .evaluation import score
from .signals import edge_phases, hp_causal, lowpass, paper_phases

LEVELS = [0.5, 1, 2, 5, 10, 30, 100, 1000]               # artifact size in multiples of a typical eye event
KINDS = ["one-sample glitch", "0.2-s movement bump"]


def bump(width_s=0.2):
    n = int(width_s * FS)
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / (n - 1))


def stress_test(rec, clean, event_size, k, rng, draws=30):
    """Add one artifact at a random quiet time and score three threshold rules on the same signal."""
    quiet, out = np.flatnonzero(rec.far & rec.scorable), []
    for kind in KINDS:
        for lev in LEVELS:
            for _ in range(draws):
                sig = clean.copy()
                t0 = rng.choice(quiet)
                amp = lev * event_size * rng.choice([-1, 1])
                if kind == KINDS[0]:
                    sig[t0] += amp
                else:
                    b = bump()
                    sig[t0:t0 + len(b)] += amp * b
                _, d = paper_chain(sig)
                for rule, th in (("0.8 x max", paper_rule(d)), ("0.5 x max", paper_rule(d, 0.5)),
                                 ("running", robust_thresholds(d, k))):
                    s = score(rec, *detect(d, *th))
                    out.append({"artifact": kind, "size": lev, "rule": rule, "recall": s["recall"],
                                "false alarms": s["false alarms"]})
    return out


def lid_signal(close_ms, plateau_ms, reopen_ms, amp, fs_hi=1024):
    """Idealised lid waveform: raised-cosine closing, flat plateau, raised-cosine reopening."""
    c, p, r = (int(v / 1000 * fs_hi) for v in (close_ms, plateau_ms, reopen_ms))
    up = 0.5 - 0.5 * np.cos(np.pi * np.arange(c) / c)
    down = 0.5 + 0.5 * np.cos(np.pi * np.arange(r) / r)
    w = amp * np.r_[up, np.ones(p), down]
    t = np.arange(len(w)) / fs_hi
    return np.interp(np.arange(0, t[-1], 1 / FS), t, w)


def simulate_blinks(rec, clean, close_ms, plateau_ms, reopen_ms, amp, rng, draws=60):
    """Blinks with known phases on real quiet stretches, measured with edge timing and the published way.

    ``close_ms`` and ``reopen_ms`` are 10-90% times; a raised-cosine ramp of length D has a 10-90% time of 0.59 D.
    """
    q, out = np.flatnonzero(rec.far & rec.scorable), []
    q = q[(q > 2 * FS) & (q < rec.N - 3 * FS)]
    close_full, reopen_full = close_ms / 0.59, reopen_ms / 0.59
    for _ in range(draws):
        t0, seg = rng.choice(q), clean.copy()
        b = hp_causal(lid_signal(close_full, plateau_ms, reopen_full, amp), 0.2)           # EPOC front end
        seg[t0:t0 + len(b)] += b
        peak = (t0 + int((close_full + plateau_ms / 2) / 1000 * FS)) / FS                  # middle of the plateau
        ours, pub = edge_phases(lowpass(seg, 10), peak), paper_phases(paper_chain(seg)[0], peak)
        out.append({"plateau set (ms)": plateau_ms, "reopening set (ms)": round(reopen_ms, 1),
                    "edge reopening (ms)": ours["reopening (ms)"], "edge plateau (ms)": ours["closed plateau (ms)"],
                    "published reopening (ms)": pub["published reopening (ms)"]})
    return out
