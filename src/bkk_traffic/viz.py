"""Shared matplotlib style: recessive axes, thin marks, validated reference palette."""

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

# Categorical slots in fixed order (reference palette, light mode). Never cycle past 8.
SERIES = [
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#6250d6",
    "#e34948",
]
SEQ_BLUE = [
    "#cde2fb",
    "#b7d3f6",
    "#9ec5f4",
    "#86b6ef",
    "#6da7ec",
    "#5598e7",
    "#3987e5",
    "#2a78d6",
    "#256abf",
    "#1c5cab",
    "#184f95",
    "#104281",
    "#0d366b",
]
SURFACE, TEXT, TEXT2, MUTED, GRID = (
    "#fcfcfb",
    "#0b0b0b",
    "#52514e",
    "#8a8984",
    "#e4e3df",
)

blues = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)


def setup() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "figure.dpi": 110,
            "font.size": 10,
            "font.family": ["Tahoma", "DejaVu Sans"],
            "text.color": TEXT,
            "axes.labelcolor": TEXT2,
            "axes.titlecolor": TEXT,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.edgecolor": GRID,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "xtick.color": TEXT2,
            "ytick.color": TEXT2,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "lines.linewidth": 2,
            "lines.markersize": 6,
            "legend.frameon": False,
            "axes.prop_cycle": mpl.cycler(color=SERIES),
            "patch.edgecolor": SURFACE,
            "patch.linewidth": 1,
        }
    )
