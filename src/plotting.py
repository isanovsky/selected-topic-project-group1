"""Figure style and helpers.

House rules for every figure in this project:
- panels are stacked vertically (one per row), never side by side;
- plotted points and bars carry their exact values; continuous traces carry the values of their key points;
- every figure is saved as PNG in ``figures/`` by ``save_fig``.
"""
import matplotlib.pyplot as plt
import numpy as np

from .config import AXIS, CLOSE, FIG_DIR, FS, GRID, INK, INK2

STYLE = {
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 10, "axes.titlesize": 11.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
    "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 2,
}


def set_style():
    plt.rcParams.update(STYLE)


def save_fig(fig, name):
    """Tighten the layout and save ``fig`` as figures/<name>.png."""
    FIG_DIR.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight")


def label(ax, x, y, text, dx=0, dy=5, ha="center", va="bottom", color=INK, fs=9, **kw):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, color=color, fontsize=fs, **kw)


def label_points(ax, x, y, fmt="{:.2f}", below=False, **kw):
    """Write the exact y value above (or below) each point."""
    for a, b in zip(x, y):
        if np.isfinite(b):
            label(ax, a, b, fmt.format(b), dy=-6 if below else 5, va="top" if below else "bottom", **kw)


def hbars(ax, names, values, fmt="{:.2f}", color=INK2, texts=None, height=.65, offset=0, fs=9, **kw):
    """Horizontal bars, first name on top, each with its exact value (or the given text)."""
    v, pos = np.asarray(values, float), np.arange(len(names)) + offset
    ax.barh(pos, np.nan_to_num(v), height, color=color, **kw)
    for i, q in enumerate(v):
        if np.isfinite(q):
            t = texts[i] if texts is not None else fmt.format(q)
            label(ax, q, pos[i], t, dx=4 if q >= 0 else -4, dy=0, ha="left" if q >= 0 else "right", va="center", fs=fs)
    ax.set_yticks(np.arange(len(names)), names)
    ax.set_ylim(len(names) - .4, -.6)
    ax.grid(axis="y", visible=False)


def matrix_values(ax, M, fmt="{:.2f}", limit=.6, fs=8):
    """Print every cell value of a matrix drawn with imshow."""
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=fs,
                    color="white" if abs(M[i, j]) > limit else INK)


def shade_closed(ax, rec, alpha=.18):
    for s, e in zip(rec.ep_start, rec.ep_end):
        if rec.y[s] == 1:
            ax.axvspan(s / FS, e / FS, color=CLOSE, alpha=alpha, lw=0)
