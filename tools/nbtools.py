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

from src.config import *
from src.plotting import set_style, save_fig, label_points, label_hpoints, label_bars, label_hbars, annotate_matrix
from src.io_utils import save_table, save_json, save_array
from src.data import load_recording

warnings.filterwarnings("ignore")
pd.set_option("display.precision", 3)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
set_style()
T0 = time.time()
rec = load_recording()
X, y, N = rec.X, rec.y, rec.N
print(f"project root: {ROOT}")
print(f"{N} samples, {N / FS:.1f} s at {FS} Hz; eyes closed in {y.mean():.1%} of samples")
'''


def notebook(cells):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                      "language_info": {"name": "python"}}
    return nb
