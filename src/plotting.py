"""Figure style and helpers.

House rules for every figure in this project:
- panels are stacked vertically (one per row), never side by side;
- plotted points and bars carry their exact values as labels;
- every figure is saved as PNG in ``figures/`` by ``save_fig``.
"""
import matplotlib.pyplot as plt
import numpy as np

from .config import AXIS, FIG_DIR, GRID, INK, INK2

STYLE = {
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 9, "axes.titlesize": 10,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False, "lines.linewidth": 2,
}


def set_style():
    plt.rcParams.update(STYLE)


def save_fig(fig, name):
    """Save ``fig`` as figures/<name>.png and return the path."""
    FIG_DIR.mkdir(exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    return path


def label_points(ax, x, y, fmt="{:.3f}", dy=6, color=INK, fontsize=7, every=1, ha="center"):
    """Write the exact y value next to each plotted point."""
    for k, (a, b) in enumerate(zip(x, y)):
        if k % every == 0 and np.isfinite(b):
            ax.annotate(fmt.format(b), (a, b), xytext=(0, dy), textcoords="offset points",
                        ha=ha, fontsize=fontsize, color=color)


def label_hpoints(ax, x, y, fmt="{:.3f}", dx=5, color=INK, fontsize=7, va="center"):
    """Write the exact x value to the right of each point of a horizontal dot plot."""
    for a, b in zip(x, y):
        if np.isfinite(a):
            ax.annotate(fmt.format(a), (a, b), xytext=(dx, 0), textcoords="offset points",
                        ha="left", va=va, fontsize=fontsize, color=color)


def label_bars(ax, bars, fmt="{:.3f}", fontsize=7, padding=2):
    ax.bar_label(bars, labels=[fmt.format(b.get_height() if b.get_height() == b.get_height() else 0)
                               for b in bars], fontsize=fontsize, padding=padding)


def label_hbars(ax, bars, fmt="{:.3f}", fontsize=7, padding=2):
    ax.bar_label(bars, labels=[fmt.format(b.get_width()) for b in bars], fontsize=fontsize, padding=padding)


def annotate_matrix(ax, M, fmt="{:d}", threshold=None, fontsize=9):
    """Print every cell value of a matrix drawn with imshow."""
    threshold = np.nanmax(M) / 2 if threshold is None else threshold
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=fontsize,
                    color="white" if M[i, j] > threshold else INK)
