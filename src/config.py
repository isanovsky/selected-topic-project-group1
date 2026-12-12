"""Project-wide constants: paths, seed, sampling rate, sensor layout, protocol settings and colours.

Every notebook imports from here, so a value changed in this file changes it everywhere.
"""
from pathlib import Path

# ----------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset"
DATA_FILE = DATA_DIR / "eeg-headset.csv"
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"

# ----------------------------------------------------------------------------- recording
SEED = 42
FS = 128                                    # sampling rate (Hz)
SENSORS = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]
FRONTAL_PAIR = ("AF3", "AF4")               # directly above the eyes
FRONTAL = ("AF3", "F7", "F8", "AF4")
POSTERIOR = ("P7", "O1", "O2", "P8")
CLASS_NAMES = {0: "open", 1: "closed"}
TRANSITION_NAMES = {1: "closure", 0: "opening"}
BAD_ROW_Z = 50                              # robust |z| above which a row is a transmission error

# ----------------------------------------------------------------------------- statistics
N_BOOT = 2000                               # bootstrap resamples
N_SURR = 199                                # circular-shift surrogates for the null
MIN_SHIFT = 10 * FS                         # minimum circular shift of the labels (10 s)

# ----------------------------------------------------------------------------- replication of the 2013 paper
BLENDS = [5, 10, 20, 30, 40, 60, 100]       # KStar global blend values
PAIR_GAP = 4 * FS                           # purge around a held-out episode pair (4 s)

# ----------------------------------------------------------------------------- transition detection
W_PRE, W_POST, BIN = FS, FS // 2, 8         # template window: 1 s back, 0.5 s ahead, 62.5-ms bins
TOL = FS // 2                               # matching tolerance (+-0.5 s)
GAP = 2 * FS                                # purge around a held-out transition segment (2 s)
MIN_SEP = FS // 4                           # minimum separation between peaks of one type
JIT = (-8, -4, 0, 4, 8)                     # template jitter (samples)
BG_EXCL = 3 * FS // 4                       # background = samples > 0.75 s from any transition
GAMMAS = (0.5, 0.1, 0.9)                    # shrinkage grid for the template detector
AB = ((16, 64), (16, 128), (32, 64), (32, 128))   # (a, b) grid for the frontal step detector
THR = [round(1.0 + 0.25 * i, 2) for i in range(77)]   # robust-z thresholds 1.00 .. 20.00
SMOOTH_S = (0, 0.25, 0.5, 1, 2, 4)          # median-filter lengths for the per-sample baseline
BLINK_MAX_S = 0.6                           # closures shorter than this are blinks

# ----------------------------------------------------------------------------- colours (one palette for every figure)
BLUE, ORANGE = "#257de0", "#f47230"
GREEN, PURPLE = "#2a9d6f", "#8a5cc2"
INK, INK2, GRID, AXIS, NEUTRAL = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9c9c9c"
