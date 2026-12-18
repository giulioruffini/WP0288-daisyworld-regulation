"""Plot individual shades and the chance to reproduce through a return of the cycles."""
from pathlib import Path
import argparse
import os
import sys
import tempfile

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "wp0288-mpl"))
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from course import BINS, DATES
from returns import HERE, LAST, SEEDS, WAIT, sw

NAVY, SEA, RUST, GRAY = "#102E43", "#006E69", "#A63B15", "#435F72"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.6, "axes.labelsize": 9.6,
    "xtick.labelsize": 9.3, "ytick.labelsize": 9.3, "legend.fontsize": 9.6,
    "axes.edgecolor": GRAY, "axes.labelcolor": NAVY, "text.color": NAVY,
    "xtick.color": GRAY, "ytick.color": GRAY, "axes.linewidth": .65,
    "axes.spines.right": False, "axes.spines.top": False, "axes.axisbelow": True,
    "legend.frameon": False, "lines.solid_capstyle": "round", "pdf.fonttype": 42,
    "savefig.facecolor": "white"})


def draw(data, out, check):
    c = pd.read_csv(data / "course.csv")
    c = c[c.seed.isin(SEEDS)].copy()
    assert len(c) == 2 * len(SEEDS) * len(DATES)
    c["complete"] = c.recorded_steps == LAST
    edges = np.linspace(0, 1, BINS + 1)
    fig = plt.figure(figsize=(6.45, 2.67))
    left = fig.add_axes([.09, .318, .335, .51])
    right = fig.add_axes([.567, .318, .409, .51])
    for ax, title in ((left, "A   After 120 lifetimes"), (right, "B   Return of the cycles")):
        ax.set_title(title, fontsize=10.6, color=NAVY, loc="left", weight="bold", pad=10)
        ax.tick_params(pad=2.5, length=2.8)
        ax.grid(axis="y", color="#E2E9EC", lw=.65)
    left.set(xlabel="Individual albedo", ylabel="Daisies per bin (%)",
             xlim=(0, 1), ylim=(0, 20), xticks=[0, .25, .5, .75, 1],
             xticklabels=["0", "0.25", "0.50", "0.75", "1"], yticks=range(0, 21, 5))
    right.set(xlabel="Lifetimes at steady irradiance", ylabel="Completed 18 cycles (%)",
              xlim=(-4, 364), ylim=(-2, 103), xticks=range(0, 361, 60), yticks=range(0, 101, 25))
    lifetime = sw.N / sw.D
    right.axvline(WAIT / lifetime, lw=.9, color="#8199A7", ls=(0, (3, 2)))
    handles = []
    for arm, color, label, style, marker in (
            ("cycles", SEA, "Previous cycles", "-", "o"),
            ("control", RUST, "No previous cycles", (0, (3.3, 1.65)), "s")):
        g = c[c.history == arm]
        matched = g[g.wait == WAIT]
        assert len(matched) == len(SEEDS) and matched.split.eq(0).all()
        counts = matched[[f"bin{i:02}" for i in range(BINS)]].to_numpy()
        assert np.all(counts.sum(axis=1) == sw.N)
        hist = counts.mean(axis=0) * (100 / sw.N)
        assert hist.max() < 20
        left.stairs(hist, edges, color=color, fill=True, lw=0, alpha=.10)
        left.stairs(hist, edges, color=color, lw=1.6, ls=style, baseline=None)
        pct = g.groupby("wait").complete.mean().mul(100)
        np.testing.assert_array_equal(pct.index, list(DATES))
        assert np.isclose(pct[WAIT], 56 if arm == "cycles" else 13)
        right.plot(pct.index / lifetime, pct, color=color, ls=style, lw=1.55,
                   marker=marker, markersize=3.45, markeredgewidth=.95, markerfacecolor="white")
        right.plot([WAIT / lifetime], [pct[WAIT]], marker=marker, markersize=5,
                   markeredgewidth=.95, color=color, zorder=3)
        handles.append(Line2D([], [], color=color, label=label, lw=1.6, ls=style,
                              marker=marker, markerfacecolor="white", markersize=4))
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(.5, .005),
               columnspacing=2.2, handlelength=2.4, handletextpad=.7, borderaxespad=0)
    fig.canvas.draw()
    out.mkdir(exist_ok=True, parents=True)
    fig.savefig(out / "recovery.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--out", type=Path, required=True)
    parser.set_defaults(check=None)
    args = parser.parse_args()
    draw(args.data, args.out, args.check)
