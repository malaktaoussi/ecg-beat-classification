"""Common matplotlib style for all the figures of the report."""
import matplotlib as mpl
import matplotlib.pyplot as plt

from . import config as C

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
NORMAL_C, ABNORMAL_C = PALETTE[0], PALETTE[1]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def set_style():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.prop_cycle": mpl.cycler(color=PALETTE),
        "lines.linewidth": 1.6, "legend.frameon": False,
        "image.cmap": "Blues",
    })


def save(fig, name):
    fig.savefig(C.FIG_DIR / f"{name}.png")
    plt.show()
