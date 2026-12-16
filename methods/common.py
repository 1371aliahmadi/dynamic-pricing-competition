"""Shared helpers for the method demos: data loading and a consistent plot style."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "sample_competitions.csv"
FIG_DIR = ROOT / "docs" / "figures"
CAPACITY, HORIZON = 80, 100


def load(market=None):
    """Load the sample data (two real competitions from the platform, rival anonymised)."""
    df = pd.read_csv(DATA)
    return df if market is None else df[df.market == market].copy()


def plot_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.3, "font.size": 10, "text.parse_math": False})
    return plt


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, bbox_inches="tight")
    print(f"saved {path.relative_to(ROOT)}")
