"""Project-wide constants: paths, seed, sensor layout, analysis windows, detector settings and colours.

Every notebook imports from here, so a value changed in this file changes it everywhere.
"""
from pathlib import Path

# ----------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "dataset" / "eeg-headset.csv"
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"

# ----------------------------------------------------------------------------- recording
SEED = 42
FS = 128                                    # Emotiv EPOC output rate (Hz)
SENSORS = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]
IX = {c: i for i, c in enumerate(SENSORS)}
GLITCH_Z = 20                               # robust |z| above which a row is a glitch
CLASS_NAMES = {0: "open", 1: "closed"}

# approximate positions on a unit-sphere head (polar angle from the vertex, azimuth from the nose, + = left)
POS = {"AF3": (60.5, 28), "AF4": (60.5, -28), "F3": (50, 40), "F4": (50, -40), "F7": (72, 54), "F8": (72, -54),
       "FC5": (63, 70), "FC6": (63, -70), "T7": (72, 90), "T8": (72, -90), "P7": (72, 126), "P8": (72, -126),
       "O1": (72, 162), "O2": (72, -162)}
EYES = [(95, 20), (95, -20)]

# ----------------------------------------------------------------------------- event windows (samples)
EDGE = int(1.5 * FS)                        # usable events and quiet times stay this far from edges / labels
PRE = (int(-1.1 * FS), int(-0.8 * FS))      # about one second before the label
POST = (int(-0.1 * FS), int(0.2 * FS))      # around the label
BLINK_MAX = 0.7                             # closures shorter than this (s) are blink-like

# ----------------------------------------------------------------------------- evaluation
N_BLOCKS = 6                                # contiguous time blocks
PURGE = 2 * FS                              # gap between training and test blocks (2 s)
MATCH = (-0.3, 0.7)                         # allowed (label time - detection time) in seconds

# ----------------------------------------------------------------------------- detectors
PAPER_FRAC = 0.8                            # Kim et al. (2009): 0.8 x max and 0.8 x min of the slope
K_GRID = [3, 4, 5, 6, 7, 8, 10, 12]         # sensitivity of the running threshold
WIN_S = 20.0                                # background window of the running threshold (s)

# ----------------------------------------------------------------------------- colours (colour-blind safe)
CLOSE, OPEN = "#D55E00", "#0072B2"          # closures / closed, openings / open
FORE, PAPER, TUNED = "#009E73", "#B0578D", "#B87D00"   # ours, published rule, re-tuned published rule
INK, INK2, GRID, AXIS, NEUTRAL = "#191919", "#555555", "#e7e7e7", "#b5b5b5", "#8c8c8c"
