"""Small helpers shared by the notebook specifications in this folder."""
import nbformat as nbf


def md(text):
    return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(text):
    return nbf.v4.new_code_cell(text.strip("\n"))


SETUP = '''
import sys
import time
import warnings
from pathlib import Path

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src").is_dir())
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from scipy import stats
from scipy.signal import welch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from src.config import *
from src.data import load_recording, robust_sd
from src.detectors import detect, improved_eye_events, montages, paper_chain, paper_rule, robust_thresholds
from src.evaluation import blocked_ba, blocked_folds, logreg, nested_robust, score, score_against, window_features
from src.io_utils import load_carry, save_carry, save_table
from src.plotting import hbars, label, label_points, matrix_values, save_fig, set_style, shade_closed
from src.signals import edge_phases, eye_distance, find_blinks, forehead, label_edges, lowpass, paper_phases, steps
from src.simulation import KINDS, LEVELS, simulate_blinks, stress_test

warnings.filterwarnings("ignore")
pd.set_option("display.precision", 3)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
set_style()
T0 = time.time()
rec = load_recording()
X, y, N = rec.X, rec.y, rec.N
print(f"{N} samples, {N / FS:.1f} s at {FS} Hz; eyes closed in {y.mean():.1%}; repaired rows {rec.glitch.tolist()}")
'''


def notebook(cells):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"cell-{i:03d}"                      # stable ids keep git diffs small
    nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                      "language_info": {"name": "python"}}
    return nb
