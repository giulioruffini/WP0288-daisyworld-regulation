"""Plot matched populations and their predicted change in albedo for one update."""

from argparse import ArgumentParser
import os
from pathlib import Path
import tempfile

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "wp0288-mpl"))
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from analysis import (
    ARMS,
    EDGES,
    ERRORS,
    HERE,
    SEEDS,
    STEPS,
    irradiance,
    load,
    moments,
    response,
    sw,
)

INK, SLATE, LIGHT = "#102E43", "#435F72", "#BBCCD4"
BLUE, TEAL, SIENNA = "#245487", "#006E69", "#A63B15"
NAMES = (
    "Steady light",
    "Random fluctuations",
    "Slow cycle",
    "Smooth cycle",
    "Same levels reordered",
    "Two periods together",
    "Three levels",
    "Five levels",
)
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "axes.edgecolor": SLATE,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "axes.linewidth": 0.6,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    }
)


def chart(folder, seed=SEEDS[0], matched=True):
    data = load(folder)
    fig = plt.figure(figsize=(6.55, 7.30))
    columns = ((0.063, 0.258), (0.386, 0.266), (0.722, 0.252))
    for (x, w), label, unit in zip(
        columns,
        ("Irradiance history", "Shade distribution", "Albedo change"),
        (r"Deviation from $L_0$ (%)", "Daisies per bin (%)", "Percentage points"),
    ):
        fig.text(x + w / 2, 0.981, label, fontsize=11, ha="center", va="center", weight="bold")
        fig.text(x + w / 2, 0.954, unit, fontsize=9.0, ha="center", va="center", color=SLATE)
    for i, (name, title) in enumerate(zip(ARMS, NAMES)):
        base = 0.841 - 0.110 * i
        rule = Line2D(
            [0.007, 0.991], [base + 0.092] * 2, transform=fig.transFigure, color=LIGHT, lw=0.5
        )
        fig.add_artist(rule)
        light, hist, act = (fig.add_axes([x, base, w, 0.054]) for x, w in columns)
        for ax in (light, hist, act):
            ax.tick_params(pad=1.5, length=1.9, bottom=i == 7, labelbottom=i == 7)
        # Keep the same physical time axis in every row.
        n = 180
        pct = 100 * (irradiance(name, seed)[STEPS - n : STEPS] / sw.L0 - 1)
        assert np.max(np.abs(pct)) < 36
        light.axhline(0, color=LIGHT, lw=0.52)
        light.plot(np.arange(-n, 0) / 10, pct, lw=0.79 if i in (4, 6, 7) else 1.08, color=BLUE)
        light.set(xlim=(-18, 0), ylim=(-36, 36), xticks=[-18, -9, 0], yticks=[-30, 30])
        light.text(
            -0.18,
            1.38,
            chr(65 + i),
            transform=light.transAxes,
            ha="left",
            va="center",
            weight="bold",
            fontsize=10,
        )
        light.text(
            0,
            1.38,
            title,
            transform=light.transAxes,
            ha="left",
            va="center",
            weight="bold",
            fontsize=9.2,
        )
        a = data[name, seed][int(matched)]
        counts = 100 * np.histogram(a, bins=EDGES)[0] / sw.N
        assert counts.max() <= 36
        hist.stairs(counts, EDGES, fill=True, lw=0.0, color=TEAL)
        hist.axvline(sw.OPT, lw=0.74, ls=(0, (3, 2)), color=SLATE)
        hist.set(
            xlim=(0, 1),
            ylim=(0, 36),
            xticks=[0, 0.5, 1],
            xticklabels=["0", "0.5", "1"],
            yticks=[0, 30],
        )
        h = moments(a)
        hist.text(
            0.5,
            1.38,
            f"SD {h['sd']:.3f}",
            va="center",
            ha="center",
            color=TEAL,
            transform=hist.transAxes,
        )
        yy = response(a) * 100
        assert np.max(np.abs(yy)) < 5
        act.axhline(0, color=LIGHT, lw=0.7)
        act.axvline(0, color=LIGHT, lw=0.7)
        act.plot(ERRORS, yy, color=SIENNA, lw=1.42)
        act.set(xlim=(-12, 12), ylim=(-5, 5), xticks=[-12, 0, 12], yticks=[-4, 4])
        act.text(
            0.5,
            1.38,
            f"Slope {100 * h['chi']:.3f} per K",
            va="center",
            ha="center",
            color=SIENNA,
            transform=act.transAxes,
        )
    for (x, w), label in zip(columns, ("Time (lifetimes)", "Individual albedo", r"$T-T_*$ (K)")):
        fig.text(x + w / 2, 0.017, label, ha="center", va="center", fontsize=9.3)
    fig.canvas.draw()
    return fig


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=HERE / "data")
    p.add_argument("--out", type=Path, required=True)
    opt = p.parse_args()
    opt.out.mkdir(exist_ok=True, parents=True)
    fig = chart(opt.data)
    fig.savefig(opt.out / "training.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
